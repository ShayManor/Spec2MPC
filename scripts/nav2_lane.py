"""One Nav2 lane for the nav_stack baseline: launches Nav2 (Jazzy, nav2_bringup navigation_launch.py, default params
plus the robot-description overrides it is sent) in this process's ROS_DOMAIN_ID, and bridges one sim episode to it
in lockstep with sim time.

Runs under the ROS 2 Python (/usr/bin/python3.12 with /opt/ros/jazzy sourced), without torch. Protocol: one JSON
object per line on stdin, one reply per line on stdout.
  init  {"params": {node: {param: value}}, "scale": {...}, "map": {...}, "goal": {"legs": [[[x, y, yaw], ...], ...]},
         "scan": {...}}
        -> {"ready": true}  once Nav2 accepted the goal
  step  {"t": s, "pose": [x, y, yaw], "twist": [vx, vy, wz], "scan": [ranges] | null, "tick": bool}
        -> {"v": m/s, "w": rad/s, "vy": m/s, "status": str, "retries": goals re-sent, "n_cmd": cmd_vel count}
The orchestrator re-sends the goal when Nav2 aborts it, at most max_retries times.
"""
import base64
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time

import rclpy
import yaml
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped, TransformStamped, Twist, TwistStamped
from nav2_msgs.action import NavigateThroughPoses, NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from tf2_msgs.msg import TFMessage

DEFAULT_PARAMS = "/opt/ros/jazzy/share/nav2_bringup/params/nav2_params.yaml"
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
DEFAULT_VX_MAX, DEFAULT_WZ_MAX = 0.5, 1.9  # MPPI defaults the sampling noise was tuned for
STATUS = {1: "accepted", 2: "executing", 3: "canceling", 4: "succeeded", 5: "canceled", 6: "aborted"}


def stamp(t: float) -> Time:
    s = int(t)
    return Time(sec=s, nanosec=int(round((t - s) * 1e9)))


def quat(yaw: float):
    return 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)


def tf(parent: str, child: str, t: float, x: float = 0.0, y: float = 0.0, yaw: float = 0.0) -> TransformStamped:
    m = TransformStamped()
    m.header.stamp, m.header.frame_id, m.child_frame_id = stamp(t), parent, child
    m.transform.translation.x, m.transform.translation.y = x, y
    q = quat(yaw)
    m.transform.rotation.x, m.transform.rotation.y, m.transform.rotation.z, m.transform.rotation.w = q
    return m


def pose_msg(p, t: float) -> PoseStamped:
    m = PoseStamped()
    m.header.frame_id, m.header.stamp = "map", stamp(t)
    m.pose.position.x, m.pose.position.y = float(p[0]), float(p[1])
    q = quat(float(p[2]))
    m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = q
    return m


def scale_to_robot(params: dict, scale: dict) -> dict:
    # Nav2's documented consistency rules applied to a robot faster and larger than the defaults assume: MPPI prunes
    # the path no shorter than vx_max x its horizon; the rolling local costmap holds that horizon (at the static map's
    # resolution); inflation covers the robot radius; the scan marks and clears out to the sensor range
    fp = params["controller_server"]["ros__parameters"]["FollowPath"]
    horizon_m = fp["vx_max"] * fp["time_steps"] * fp["model_dt"]
    fp["prune_distance"] = max(fp["prune_distance"], horizon_m)
    if scale.get("sampling"):  # optional: MPPI sampling noise keeps the defaults' ratio to the velocity limits
        fp["vx_std"] = fp["vx_std"] * fp["vx_max"] / DEFAULT_VX_MAX
        fp["wz_std"] = fp["wz_std"] * fp["wz_max"] / DEFAULT_WZ_MAX
    for name in ("local_costmap", "global_costmap"):
        c = params[name][name]["ros__parameters"]
        inf = c["inflation_layer"]
        inf["inflation_radius"] = max(inf["inflation_radius"], c["robot_radius"])
        for layer in ("voxel_layer", "obstacle_layer"):
            if layer in c:
                c[layer]["scan"]["obstacle_max_range"] = scale["range_m"]
                c[layer]["scan"]["raytrace_max_range"] = scale["range_m"] + 1.0
    lc = params["local_costmap"]["local_costmap"]["ros__parameters"]
    side = int(math.ceil(2 * max(fp["prune_distance"], scale["range_m"])))
    lc["width"], lc["height"] = max(lc["width"], side), max(lc["height"], side)
    lc["resolution"] = max(lc["resolution"], scale["res_m"])
    return params


def merge(base: dict, over: dict) -> dict:
    for k, v in over.items():
        base[k] = merge(base.get(k, {}), v) if isinstance(v, dict) else v
    return base


class Lane(Node):
    def __init__(self, init: dict):
        super().__init__("spec2mpc_lane", parameter_overrides=[])
        self.init = init
        self.clock = self.create_publisher(Clock, "/clock", 10)
        self.tf = self.create_publisher(TFMessage, "/tf", 100)
        self.tf_static = self.create_publisher(TFMessage, "/tf_static", LATCHED)
        self.odom = self.create_publisher(Odometry, "/odom", 10)
        self.scan_pub = self.create_publisher(LaserScan, "/scan", 10)
        self.map_pub = self.create_publisher(OccupancyGrid, "/map", LATCHED)
        self.cmd = (0.0, 0.0, 0.0)
        self.n_cmd = 0
        self.lock = threading.Condition()
        if init["cmd_vel_stamped"]:
            self.create_subscription(TwistStamped, "/cmd_vel", self.on_twist_stamped, 10)
        else:
            self.create_subscription(Twist, "/cmd_vel", self.on_twist, 10)
        self.legs = init["goal"]["legs"]  # each leg one goal; the next leg is sent when one succeeds
        self.leg = 0
        self.through = any(len(g) > 1 for g in self.legs)
        self.client = ActionClient(self, NavigateThroughPoses if self.through else NavigateToPose,
                                   "navigate_through_poses" if self.through else "navigate_to_pose")
        self.goal_status = "none"
        self.retries = 0
        self.max_retries = int(init["max_retries"])
        self.t = 0.0

    def on_twist(self, m: Twist):
        with self.lock:
            self.cmd, self.n_cmd = (m.linear.x, m.angular.z, m.linear.y), self.n_cmd + 1
            self.lock.notify_all()

    def on_twist_stamped(self, m: TwistStamped):
        self.on_twist(m.twist)

    def publish_static(self):
        self.tf_static.publish(TFMessage(transforms=[tf("map", "odom", 0.0), tf("base_link", "base_footprint", 0.0),
                                                     tf("base_link", "base_scan", 0.0)]))
        mp = self.init["map"]
        g = OccupancyGrid()
        g.header.frame_id = "map"
        g.info.resolution = float(mp["res"])
        g.info.width, g.info.height = int(mp["w"]), int(mp["h"])
        g.info.origin.position.x, g.info.origin.position.y = float(mp["x0"]), float(mp["y0"])
        g.info.origin.orientation.w = 1.0
        g.data = [100 if b else 0 for b in base64.b64decode(mp["occ"])]
        self.map_pub.publish(g)

    def publish_state(self, t: float, pose, twist, scan):
        self.t = t
        self.clock.publish(Clock(clock=stamp(t)))
        self.tf.publish(TFMessage(transforms=[tf("odom", "base_link", t, *pose)]))
        o = Odometry()
        o.header.stamp, o.header.frame_id, o.child_frame_id = stamp(t), "odom", "base_link"
        o.pose.pose = pose_msg(pose, t).pose
        o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.angular.z = twist
        self.odom.publish(o)
        if scan is not None:
            sc = self.init["scan"]
            m = LaserScan()
            m.header.stamp, m.header.frame_id = stamp(t), "base_scan"
            m.angle_min, m.angle_max = float(sc["angle_min"]), float(sc["angle_max"])
            m.angle_increment = (m.angle_max - m.angle_min) / (len(scan) - 1)
            m.range_min, m.range_max = 0.0, float(sc["range_max"])
            m.ranges = [float(r) for r in scan]
            self.scan_pub.publish(m)

    def send_goal(self):
        poses = [pose_msg(p, self.t) for p in self.legs[self.leg]]
        goal = NavigateThroughPoses.Goal() if self.through else NavigateToPose.Goal()
        if self.through:
            goal.poses = poses
        else:
            goal.pose = poses[0]
        self.goal_status = "sent"
        fut = self.client.send_goal_async(goal)
        fut.add_done_callback(self.on_goal)

    def on_goal(self, fut):
        h = fut.result()
        if not h.accepted:
            self.goal_status = "rejected"
            return
        self.goal_status = "accepted"
        h.get_result_async().add_done_callback(self.on_result)

    def on_result(self, fut):
        status = STATUS.get(fut.result().status, "unknown")
        if status == "succeeded" and self.leg + 1 < len(self.legs):
            self.leg += 1
            self.send_goal()
            return
        self.goal_status = status


def main() -> None:
    init = json.loads(sys.stdin.readline())
    params = scale_to_robot(merge(yaml.safe_load(open(DEFAULT_PARAMS)), init["params"]), init["scale"])
    pfile = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    yaml.safe_dump(params, pfile)
    pfile.close()
    log = open(os.path.join(tempfile.gettempdir(), f"nav2_lane_{os.environ.get('ROS_DOMAIN_ID', '0')}.log"), "w")
    out = os.fdopen(os.dup(1), "w")  # protocol channel; anything else printed to fd 1 goes to the log
    os.dup2(log.fileno(), 1)
    launch = subprocess.Popen([sys.executable, "/opt/ros/jazzy/bin/ros2", "launch", "nav2_bringup", "navigation_launch.py", "use_sim_time:=True",
                               f"params_file:={pfile.name}", "autostart:=True"], stdout=log, stderr=log,
                              start_new_session=True)
    rclpy.init()
    lane = Lane(init)
    ex = MultiThreadedExecutor(num_threads=2)
    ex.add_node(lane)
    threading.Thread(target=ex.spin, daemon=True).start()
    try:
        lane.publish_static()
        p0 = init["start"]
        deadline = time.time() + float(init["startup_timeout_s"])
        while not lane.client.wait_for_server(timeout_sec=0.5):
            lane.publish_state(0.0, p0, (0.0, 0.0, 0.0), init["scan0"])
            if time.time() > deadline or launch.poll() is not None:
                raise RuntimeError("Nav2 action server did not come up")
        lane.send_goal()
        while lane.goal_status in ("sent", "none", "rejected"):
            lane.publish_state(0.0, p0, (0.0, 0.0, 0.0), init["scan0"])
            time.sleep(0.05)
            if lane.goal_status == "rejected":  # bt_navigator not active yet: its lifecycle activation follows the server
                time.sleep(0.5)
                lane.send_goal()
            if time.time() > deadline:
                raise RuntimeError("goal not accepted")
        out.write(json.dumps({"ready": True, "status": lane.goal_status}) + "\n")
        out.flush()
        wait_s = float(init["cmd_wait_s"])
        for line in sys.stdin:
            m = json.loads(line)
            if m.get("quit"):
                break
            if lane.goal_status in ("aborted", "rejected") and lane.retries < lane.max_retries:
                lane.retries += 1
                lane.send_goal()
            with lane.lock:
                n0 = lane.n_cmd
            lane.publish_state(m["t"], m["pose"], m["twist"], m["scan"])
            active = lane.goal_status in ("accepted", "executing", "sent")
            if m["tick"] and active:
                with lane.lock:
                    lane.lock.wait_for(lambda: lane.n_cmd > n0, timeout=wait_s)
            if not active:
                lane.cmd = (0.0, 0.0, 0.0)
            out.write(json.dumps({"v": lane.cmd[0], "w": lane.cmd[1], "vy": lane.cmd[2], "status": lane.goal_status,
                                  "retries": lane.retries, "n_cmd": lane.n_cmd}) + "\n")
            out.flush()
    finally:
        os.killpg(launch.pid, 15)
        try:
            launch.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(launch.pid, 9)
        ex.shutdown()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
