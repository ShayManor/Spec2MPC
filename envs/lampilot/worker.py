"""LaMPilot-Bench worker: one DbLv1 item in LaMPilot's own highway-env fork and evaluator, driven over stdin/stdout.

Runs in LaMPilot's venv with its repo as cwd (no spec2mpc import), e.g.
  cd LaMPilot && ../venv_lampilot/bin/python -I /path/to/envs/lampilot/worker.py
One JSON request per line, one JSON reply per line:
  {"cmd": "reset", "iid": "left_lc_s2_c1"} -> state plus the command, LaMPilot's own context string, action ranges
  {"cmd": "step", "action": [a, steer]}   -> state; action in LaMPilot's normalised [-1, 1] ContinuousAction units
  {"cmd": "render"}                       -> {"png": base64}, LaMPilot's top-down view
  {"cmd": "result"}                       -> LaMPilot's create_result_dict (success, collision, TTC/SV/TE scores)
Coordinates are highway-env's (y grows to the right of travel); the adapter flips them.
"""
import base64
import io
import json
import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, os.getcwd())

import numpy as np  # noqa: E402

import projects.lampilot.utils as U  # noqa: E402
from highway_env.road.lane import LineType  # noqa: E402
from projects.lampilot.dt.dbl import DbLv1Dataset  # noqa: E402
from projects.lampilot.evaluator import get_evaluator_class  # noqa: E402

LOOK_BACK_M, LOOK_AHEAD_M, STEP_M = 10.0, 1500.0, 5.0
VEH_RANGE_M = 150.0
EXITS = {"route_left": "o1", "route_straight": "o2", "route_right": "o3"}  # CtrlVDT turn_*_at_next_intersection


class Act:
    """The evaluator's agent: returns the action the adapter sent."""

    def __init__(self, ego):
        self.ego, self.action = ego, np.zeros(2)

    def act(self):
        return self.action

    @property
    def speed(self):
        return self.ego.speed


def lane_pts(lane, s0, s1, clip=True):
    # highway lanes are straight: past their segment end they continue on the same line (clip=False)
    s0, s1 = (max(0.0, s0), min(lane.length, s1)) if clip else (s0, s1)
    s = np.r_[np.arange(s0, s1, STEP_M), s1]
    return [list(map(float, lane.position(float(x), 0.0))) for x in s]


def lanes(ev):
    ego = ev.ego_vehicle
    net = ego.road.network
    out = {}
    if ev.config["env"]["type"] == "dt-intersection-v0":
        for name, dest in EXITS.items():
            try:
                path = net.shortest_path(ego.lane_index[1], dest)
            except KeyError:
                continue
            route = [ego.lane_index] + [(path[i], path[i + 1], 0) for i in range(len(path) - 1)]
            pts = []
            for j, li in enumerate(route):
                ln = net.get_lane(li)
                s0 = ln.local_coordinates(ego.position)[0] - LOOK_BACK_M if j == 0 else 0.0
                pts += lane_pts(ln, s0, ln.length)
            out[name] = pts
        return out
    _from, _to, _id = ego.lane_index
    n = len(net.graph[_from][_to])
    names = {_id: "current_lane"}
    if _id - 1 >= 0:
        names[_id - 1] = "left_lane"
    if _id + 1 < n:
        names[_id + 1] = "right_lane"
    last = net.get_lane((_from, _to, n - 1))
    if last.line_types == (LineType.CONTINUOUS_LINE, LineType.CONTINUOUS_LINE):
        names[n - 1] = "emergency_lane" if n - 1 != _id else names[_id]
    for i, name in names.items():
        ln = net.get_lane((_from, _to, i))
        s = ln.local_coordinates(ego.position)[0]
        out[name] = lane_pts(ln, s - LOOK_BACK_M, s + LOOK_AHEAD_M, clip=False)
    return out


def state(ev, ids):
    ego = ev.ego_vehicle
    vs = []
    for v in ego.road.vehicles:
        if v is ego or np.linalg.norm(v.position - ego.position) > VEH_RANGE_M:
            continue
        k = ids.setdefault(id(v), len(ids))
        vs.append({"id": k, "xy": list(map(float, v.position)), "heading": float(v.heading),
                   "speed": float(v.speed), "length": float(v.LENGTH), "width": float(v.WIDTH)})
    return {"ego": {"xy": list(map(float, ego.position)), "heading": float(ego.heading), "speed": float(ego.speed),
                    "steering": float(ego.action.get("steering", 0.0)), "length": float(ego.LENGTH),
                    "width": float(ego.WIDTH), "lane": list(map(str, ego.lane_index))},
            "vehicles": vs, "lanes": lanes(ev), "t_s": ev.overall_time, "frame": ev.frame,
            "done": bool(ev.ended), "success": bool(ev.success), "collision": bool(ev.collision)}


def main():
    items = {d["id"]: d for d in DbLv1Dataset("projects/lampilot/configs/DbLv1")}
    ev = agent = item = None
    ids = {}
    for line in sys.stdin:
        req = json.loads(line)
        cmd = req["cmd"]
        if cmd == "reset":
            if ev is not None:
                ev.close()
            item = items[req["iid"]]
            s = item["sample"]
            ev = get_evaluator_class(s["eval"]["type"])(config=s, show_window=False)
            agent, ids = Act(ev.env.unwrapped.vehicle), {}
            at = ev.env.unwrapped.action_type
            rep = {"command": item["command"], "context": ev.get_context_info(), "env": s["env"]["type"],
                   "eval": s["eval"], "accel_range": list(at.acceleration_range),
                   "steering_range": list(at.steering_range), "dt_s": 1.0 / ev.env.unwrapped.config["policy_frequency"],
                   "speed_limit": float(ev.ego_vehicle.lane.speed_limit or 0.0), **state(ev, ids)}
        elif cmd == "step":
            agent.action = np.asarray(req["action"], np.float64)
            if not ev.ended:
                ev.step(agent)
            rep = state(ev, ids)
        elif cmd == "render":
            from PIL import Image
            img = ev.env.render()
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="PNG")
            rep = {"png": base64.b64encode(buf.getvalue()).decode()}
        elif cmd == "result":
            rep = U.create_result_dict(req.get("iid", ""), ev, show=False, command=item["command"],
                                       context_info=req.get("context", ""))
            rep = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v) if isinstance(v, (float, np.floating))
                       else v) for k, v in rep.items()}
            rep["frames"], rep["t_s"] = ev.frame, ev.overall_time
        else:
            rep = {"error": f"unknown cmd {cmd}"}
        sys.stdout.write(json.dumps(rep) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
