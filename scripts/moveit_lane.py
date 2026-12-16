"""One MoveIt 2 lane for the moveit_stack baseline: launches a stock move_group (ROS 2 Jazzy, OMPL pipeline from
moveit_configs_utils' default_configs, KDL kinematics, the robot-description overrides it is sent) in this process's
ROS_DOMAIN_ID, and answers planning requests for one episode. MoveIt only plans: the trajectory comes back to the sim,
which executes it with a joint trajectory controller (spec2mpc/baselines/moveit_v2.py).

Runs under the ROS 2 Python (/usr/bin/python3.12 with /opt/ros/jazzy sourced), without torch. Protocol: one JSON
object per line on stdin, one reply per line on stdout.
  init   {"urdf": str, "srdf": str, "meshes": {name: base64 STL}, "params": {param: value}, "group": str,
          "startup_timeout_s": s}                                   -> {"ready": true}
  scene  {"scene": {"boxes": [{"id", "pos" [3], "quat" [x, y, z, w], "size" [3]}], "remove": [id, ...]}}
                                                                    -> {"ok": bool}
  plan   {"plan": {"start": {joint: q}, "link": str, "pose": [x, y, z, qx, qy, qz, qw], "planner_id": str,
          "planning_time_s": s, "attempts": n, "vel_scale": f, "acc_scale": f, "pos_tol": m, "rot_tol": rad or null}}
  cart   {"cart": {"start": {joint: q}, "link": str, "waypoints": [[x, y, z, qx, qy, qz, qw], ...], "max_step": m,
          "jump_threshold": f, "avoid_collisions": bool, "vel_scale": f, "acc_scale": f}}
         -> {"ok": bool, "code": MoveItErrorCodes value, "fraction": f (cart), "traj": {"names": [...],
             "t": [...], "q": [[...]], "qd": [[...]], "qdd": [[...]]}}
"""
import base64
import json
import os
import subprocess
import sys
import tempfile
import time

import rclpy
import yaml
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.msg import (BoundingVolume, CollisionObject, Constraints, MotionPlanRequest, OrientationConstraint,
                             PlanningScene, PositionConstraint, RobotState)
from moveit_msgs.srv import ApplyPlanningScene, GetCartesianPath, GetMotionPlan
from rclpy.node import Node
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive

DEFAULTS = "/opt/ros/jazzy/share/moveit_configs_utils/default_configs"
FRAME = "world"


def pose(p) -> Pose:
    m = Pose()
    m.position.x, m.position.y, m.position.z = (float(v) for v in p[:3])
    m.orientation.x, m.orientation.y, m.orientation.z, m.orientation.w = (float(v) for v in p[3:7])
    return m


def robot_state(q: dict) -> RobotState:
    s = RobotState()
    s.joint_state = JointState(name=list(q), position=[float(v) for v in q.values()])
    return s


def pose_goal(link: str, p, pos_tol: float, rot_tol: float | None) -> Constraints:
    # kinematic_constraints::constructGoalConstraints(link, pose, tolerance_pos, tolerance_angle), as
    # MoveGroupInterface::setPoseTarget builds it: a sphere of radius pos_tol and an orientation tolerance per axis
    c = Constraints()
    pc = PositionConstraint()
    pc.header.frame_id, pc.link_name, pc.weight = FRAME, link, 1.0
    bv = BoundingVolume()
    bv.primitives.append(SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[float(pos_tol)]))
    bv.primitive_poses.append(pose([*p[:3], 0.0, 0.0, 0.0, 1.0]))
    pc.constraint_region = bv
    c.position_constraints.append(pc)
    if rot_tol is None:  # MoveGroupInterface::setPositionTarget: position only
        return c
    oc = OrientationConstraint()
    oc.header.frame_id, oc.link_name, oc.weight = FRAME, link, 1.0
    oc.orientation = pose(p).orientation
    oc.absolute_x_axis_tolerance = oc.absolute_y_axis_tolerance = oc.absolute_z_axis_tolerance = float(rot_tol)
    c.orientation_constraints.append(oc)
    return c


def traj_json(rt) -> dict:
    jt = rt.joint_trajectory
    t = [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in jt.points]
    return {"names": list(jt.joint_names), "t": t, "q": [list(p.positions) for p in jt.points],
            "qd": [list(p.velocities) for p in jt.points], "qdd": [list(p.accelerations) for p in jt.points]}


def move_group_params(init: dict) -> dict:
    # stock pipeline: moveit_configs_utils' default ompl_planning.yaml (+ ompl_defaults.yaml planner_configs, the
    # MoveItConfigsBuilder rule), KDL with the Setup Assistant's kinematics.yaml values; init["params"] adds the
    # robot-description parts (joint limits) and nothing else
    ompl = yaml.safe_load(open(f"{DEFAULTS}/ompl_planning.yaml"))
    ompl.update(yaml.safe_load(open(f"{DEFAULTS}/ompl_defaults.yaml")))
    ompl[init["group"]] = {"planner_configs": sorted(ompl["planner_configs"])}  # the Setup Assistant's group entry
    p = {"robot_description": init["urdf"], "robot_description_semantic": init["srdf"],
         "planning_pipelines": ["ompl"], "default_planning_pipeline": "ompl", "ompl": ompl,
         "moveit_manage_controllers": False, "publish_robot_description_semantic": True}
    for k, v in init["params"].items():
        p[k] = v
    return {"move_group": {"ros__parameters": p}}


class Client(Node):
    def __init__(self):
        super().__init__("spec2mpc_moveit_lane")
        self.plan_cli = self.create_client(GetMotionPlan, "/plan_kinematic_path")
        self.cart_cli = self.create_client(GetCartesianPath, "/compute_cartesian_path")
        self.scene_cli = self.create_client(ApplyPlanningScene, "/apply_planning_scene")

    def call(self, cli, req, timeout_s: float = 120.0):
        fut = cli.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=timeout_s)
        if not fut.done():
            raise RuntimeError(f"{cli.srv_name} did not answer in {timeout_s} s")
        return fut.result()

    def scene(self, m: dict) -> dict:
        ps = PlanningScene(is_diff=True)
        ps.world.collision_objects = []
        for b in m.get("boxes", []):
            co = CollisionObject(id=b["id"], operation=CollisionObject.ADD)
            co.header.frame_id = FRAME
            co.pose = pose([0, 0, 0, 0, 0, 0, 1])
            co.primitives.append(SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[float(v) for v in b["size"]]))
            co.primitive_poses.append(pose([*b["pos"], *b["quat"]]))
            ps.world.collision_objects.append(co)
        for i in m.get("remove", []):
            co = CollisionObject(id=i, operation=CollisionObject.REMOVE)
            co.header.frame_id = FRAME
            ps.world.collision_objects.append(co)
        r = self.call(self.scene_cli, ApplyPlanningScene.Request(scene=ps))
        return {"ok": bool(r.success)}

    def plan(self, m: dict, group: str) -> dict:
        req = MotionPlanRequest()
        req.group_name, req.planner_id, req.pipeline_id = group, m["planner_id"], "ompl"
        req.start_state = robot_state(m["start"])
        req.goal_constraints.append(pose_goal(m["link"], m["pose"], m["pos_tol"], m.get("rot_tol")))
        req.num_planning_attempts, req.allowed_planning_time = int(m["attempts"]), float(m["planning_time_s"])
        req.max_velocity_scaling_factor, req.max_acceleration_scaling_factor = float(m["vel_scale"]), float(m["acc_scale"])
        req.workspace_parameters.header.frame_id = FRAME
        r = self.call(self.plan_cli, GetMotionPlan.Request(motion_plan_request=req),
                      timeout_s=float(m["planning_time_s"]) * int(m["attempts"]) + 60.0).motion_plan_response
        code = int(r.error_code.val)
        out = {"ok": code == 1, "code": code, "planning_time_s": float(r.planning_time)}
        if code == 1:
            out["traj"] = traj_json(r.trajectory)
        return out

    def cart(self, m: dict, group: str) -> dict:
        req = GetCartesianPath.Request()
        req.header.frame_id = FRAME
        req.start_state = robot_state(m["start"])
        req.group_name, req.link_name = group, m["link"]
        req.waypoints = [pose(w) for w in m["waypoints"]]
        req.max_step, req.jump_threshold = float(m["max_step"]), float(m["jump_threshold"])
        req.avoid_collisions = bool(m["avoid_collisions"])
        req.max_velocity_scaling_factor, req.max_acceleration_scaling_factor = float(m["vel_scale"]), float(m["acc_scale"])
        r = self.call(self.cart_cli, req)
        code = int(r.error_code.val)
        out = {"ok": code == 1 and r.fraction > 0.0, "code": code, "fraction": float(r.fraction)}
        if out["ok"]:
            out["traj"] = traj_json(r.solution)
        return out


def main() -> None:
    init = json.loads(sys.stdin.readline())
    tmp = tempfile.mkdtemp(prefix="moveit_lane_")
    urdf = init["urdf"]
    for name, b64 in init["meshes"].items():  # mesh files the URDF names as file://MESHDIR/<name>
        with open(os.path.join(tmp, name), "wb") as f:
            f.write(base64.b64decode(b64))
    init["urdf"] = urdf.replace("file://MESHDIR/", f"file://{tmp}/")
    pfile = os.path.join(tmp, "move_group.yaml")
    with open(pfile, "w") as f:
        yaml.safe_dump(move_group_params(init), f)
    log = open(os.path.join(tempfile.gettempdir(), f"moveit_lane_{os.environ.get('ROS_DOMAIN_ID', '0')}.log"), "w")
    out = os.fdopen(os.dup(1), "w")  # protocol channel; anything else printed to fd 1 goes to the log
    os.dup2(log.fileno(), 1)
    mg = subprocess.Popen(["/opt/ros/jazzy/lib/moveit_ros_move_group/move_group", "--ros-args", "--params-file", pfile],
                          stdout=log, stderr=log, start_new_session=True)
    rclpy.init()
    node = Client()
    try:
        deadline = time.time() + float(init["startup_timeout_s"])
        for cli in (node.plan_cli, node.cart_cli, node.scene_cli):
            while not cli.wait_for_service(timeout_sec=0.5):
                if time.time() > deadline or mg.poll() is not None:
                    raise RuntimeError(f"move_group did not come up ({cli.srv_name})")
        out.write(json.dumps({"ready": True, "status": "idle"}) + "\n")
        out.flush()
        for line in sys.stdin:
            m = json.loads(line)
            if m.get("quit"):
                break
            if "scene" in m:
                r = node.scene(m["scene"])
            elif "plan" in m:
                r = node.plan(m["plan"], init["group"])
            elif "cart" in m:
                r = node.cart(m["cart"], init["group"])
            else:
                r = {"ok": False, "error": f"unknown request {sorted(m)}"}
            out.write(json.dumps(r) + "\n")
            out.flush()
    finally:
        os.killpg(mg.pid, 15)
        try:
            mg.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(mg.pid, 9)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
