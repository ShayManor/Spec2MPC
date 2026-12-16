"""Seed programs: generic stage skeletons per goal family, bound to one card's entities.

The oracle may read the hidden test (CLAUDE.md Section 11; only rubric/, eval/, oracle/, tasks/ may), so the
bindings come from the test predicates: what moves (subject), where to (target entity + world offset), and
whether it must stay held. Skeletons are search seeds only and never reach executors at test time.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from spec2mpc.core import Program, RobotSpec, Scene, Stage, TaskCard, Term

ARM_LIKE = ("arm", "mobile_manipulator")
# ee frame to grasp point, m (the ee frame of each registry arm sits this far above the fingertip centre);
# the search tunes it per card, these are only starting points. xarm7's link_tcp sits 0.03 below its pad centres
GRASP_Z = {"panda": 0.0, "xarm7": -0.03, "kinova_gen3": 0.0, "iiwa14": 0.0, "ur5e": 0.0, "ur10e": 0.0,
           "sawyer": 0.0, "vx300s": 0.02, "stretch": 0.02, "tiago": 0.1, "jaco": 0.1}

REACH_LIFT_M = 0.02  # T48: the lifted reach seed's height above the stated target, m
W_PROGRESS = {"rover2d": 1.0, "mobile_base": 10.0}  # follow_path seed weight per family (progress in metres)
NAV_CLEAR_FAMILIES = ("rover2d", "mobile_base")  # Task 24: wheeled nav seeds always carry a clearance term
NAV_CLEAR_M = 0.1  # its margin, m, where a seed stage has no clearance term of its own
CORRIDOR_GRID_M = 0.05  # T47: corridor seed grid cell, m
CORRIDOR_STEP_M = 0.5  # and waypoint spacing along the corridor, m
CORRIDOR_TOL_M = 0.15  # a waypoint stage ends this close to its waypoint, m
DETOUR_TURN_RADPS = 0.6  # T52b: a go_to detour leg in open ground turns onto its heading at this yaw rate, rad/s
DETOUR_V_MPS = 0.5  # and drives it at this speed, m/s
STEP_OFF_V_MPS = 0.3  # T54: a quadruped seed strafes off a box spawned between its feet at this speed, m/s
STEP_OFF_PAD_M = 0.1  # until its stance clears the box by the family floor plus this, m
CORRIDOR_PREFER_M = 0.3  # the corridor path pays extra for cells within this of the planner margin, m
MB_LANE_HOLD = 5.0  # Task 32: mobile_base lane seeds hold the lane with this follow_path w_contour
MB_BYPASS_M = (0.7, 0.8, 0.9)  # and pass a fixture on the path this far right of it, m (cone-to-curb band 0.67-0.95)
MB_BYPASS_S = 0.9  # between waypoints this far before and past it along the path, m, after a sidestep
MB_BYPASS_IN_M = 1.2  # of this length, m
W_ROT = 20.0  # kart slot seed heading weight: a 0.15 rad yaw error then costs about as much as 0.2 m of position
KART_HOLD_S = 3.0  # kart seeds end braking to rest (velocity_to 0) this long; 4 m/s needs 0.9 s at 4.5 m/s^2
KART_SWITCH_D = 4.0  # kart path stages hand over this far from the goal (regions sit at base height, so the 3D
#                      dist_below is the xy distance); a lane 3.25 m beside a parking slot never comes within 1 m
KART_CAP = 0.3  # Task 20: a braking kart seed caps the approach at 7.5 m/s, which stops in 6.3 m at 4.5 m/s^2, so
#                 the 10 m hand-over (the dist_below maximum) leaves margin; a kart over a limit only coasts
KART_BRAKE_S = 1.5  # and brakes (velocity_to 0) this long before the slow arrive stage: 7.5 m/s to about 0.8 m/s
KART_TRACK_CAPS = (0.3, 0.4)  # Task 37b: tracks seeds cruise at these speed limits (7.3 and 9.7 m/s)
KART_TRACK_DECEL = 1.8  # and plan one slow-down into the finish at this deceleration, m/s^2,
KART_TRACK_PAD_M = 3.0  # starting this much early, m,
KART_TRACK_V = (4.0, 2.0)  # to the first speed (follow_path v_ref_frac), m/s, by KART_TRACK_SWITCH_D from the finish
KART_TRACK_SWITCH_D = 10.0  # (m), then to the second, which stops inside the finish
KART_TRACK_EFFORT = 0.4  # with drive and brake torque limited to this fraction (1.8 m/s^2 at nominal mass)
KART_ARC_V = 0.8  # Task 20 park S-turn: velocity_to arcs at this speed, m/s, with the yaw rate commanded past
KART_ARC_RATE = 0.28  # the steering limit (0.8 / 2.41 = 0.33 rad/s), and sized for the rate the kart realises, rad/s
KART_LANE_DRIFT = 0.55  # a kart crawling along follow_path sits this far off the lane centre toward the slot, m
KART_LANE_HOLD = 5.0  # Task 20 (t20n): follow_path w_contour that holds the crawl on the lane centre instead
KART_SHUFFLE_S = 2.0  # and the straight reverse (velocity_to at -KART_ARC_V) before the terminal correction, s
KART_ROAD_CAPS = (0.3, 0.4, 0.5)  # T51: road seeds cruise at these speed limits and slow down once into the goal region
KART_ROAD_WP = 20.0  # T51b: with this follow_path w_progress (7 m/s in 2 s; the default reaches about 1.2 m/s^2)
KART_ROAD_EFFORT = 0.6  # and drive and brake torque limited to this fraction while slowing (2.7 m/s^2 at nominal mass)
KART_HALF_W = 0.55  # T51: kart half width and half length (robots/v2/models/kart.xml, wheel outer faces), m
KART_HALF_L = 1.0
KART_PASS_SLOW_M = 12.0  # T51b: the kart slows to KART_PASS_CAP over this many metres before a car on the route,
KART_PASS_CAP = 0.2  # then changes lane in velocity_to arcs (path_progress counts only within 2 m of the route, and a
KART_ARC_T_S = 1.0  # car out of sensing range or view is no valid pointer) of this duration, s, sized to clear the
KART_PASS_PADS = (0.45, 0.9)  # car's footprint by the kart half width plus these pads, m
KART_ARC_W = 40.0  # T51b: velocity_to weight of the arcs (at 10 the yaw rate lagged on a car at 10 Hz and 10 solver iterations)
LEGGED_HOLD_S = 4.0  # legged seeds end holding the goal this long (Task 21: stand cards need 3 s stopped)
LEGGED_W_CONTOUR = 10.0  # Task 27: legged route seeds hold the route this tightly (w_contour 1 strays 0.2 m and more)
LEGGED_VREF = 0.5  # one seed tracks v_ref_frac this along the whole route (g1: the tightest tracking, t27 probes)
LEGGED_CORNER_VREF = 0.4  # and one tracks it where the route turns LEGGED_CORNER_RAD or more (a limit term there
# makes the planner side-step and spin)
LEGGED_CORNER_RAD = 0.7  # within +-LEGGED_CORNER_M of arc (about 0.5 rad/s of yaw at the 0.72 m/s floor speed)
LEGGED_CORNER_M = 0.5
GENTLE_V = (1.0, 0.6)  # Task 39: gentle seeds cruise at these fractions of the family v_nom
GENTLE_FINISH = 0.5  # and run their last two stages (arrive, stop) at this fraction of the cruise
CAREFUL_V = (0.6, 0.8)  # Task 40: careful seeds walk every stage at these fractions of the family v_nom
CAREFUL_MARGIN = (1.0, 3.0)  # and keep this multiple of the family floor clearance in every stage
RAMP_V = (1.0, 1.35)  # Task 40: legged gentle ramp seeds cruise at these fractions of the family v_nom,
RAMP_STEPS = (1.0, 0.8, 0.6)  # step the speed limit down to these fractions of the cruise
RAMP_D = (1.2, 0.6)  # at these distances (m) from the goal, and arrive and stop at the last step


@dataclass
class Goal:
    # one object or robot-frame goal read from the test
    subject: str  # entity id or robot frame that must get there
    anchor: str  # static entity the target is expressed against
    offset: np.ndarray  # [3] world offset of the subject's target centre from the anchor's pose
    kind: str  # "frame" (robot frame), "place" (object, released), "hold" (object, kept in the gripper),
    #            "open" (articulated: pull its handle)
    tol_m: float = 0.03


@dataclass
class Binding:
    goals: list[Goal] = field(default_factory=list)
    path: str | None = None  # a path entity to follow (ground)
    family: str = ""


def _pos(scene: Scene, i: str) -> np.ndarray:
    return np.asarray(scene.get(i).pose[:3], np.float64)


def _ext(scene: Scene, i: str) -> np.ndarray:
    e = scene.get(i).extent
    return np.zeros(3) if e is None else np.asarray(e, np.float64)


VIEW_M = 0.05  # a shelf spot is this far inside the edge of view (perception noise, offset in the grip), m
OVER_PAD_M = 0.03  # T53: an arm at_pose target within this of an object's xy box (and above it) anchors on it, m
_VISIBLE: set[str] | None = None  # ids perception reports at the start (set by library); programs may point
#                                   only at those, so anchors come from this set
_RELEVANT: set[str] | None = None  # manipulation cards: the task-relevant ids (relevant(), set by library);
#                                    anchors come from this set too


def _support(scene: Scene, p: np.ndarray) -> str | None:
    # the fixture world point p rests over: its box contains p in xy and its top is the highest one below p
    from spec2mpc.rubric.v2.predicates import quat_to_mat
    best, top = None, -np.inf
    for e in scene.entities:
        if e.kind != "fixture" or e.extent is None or e.id == "floor":
            continue
        R = quat_to_mat(np.asarray(e.pose[3:], np.float64)[None])[0]
        loc = R.T @ (p - _pos(scene, e.id))
        z = float(e.pose[2] + np.abs(R[2]) @ _ext(scene, e.id))
        if np.all(np.abs(loc[:2]) <= _ext(scene, e.id)[:2]) and top < z <= p[2]:
            best, top = e.id, z
    return best


def relevant(card: TaskCard, scene: Scene) -> set[str]:
    """Task-relevant ids of a card: what its test names (not the undisturbed bystanders) and the handles of what it
    opens, the robot frames, and the support surfaces the scene's objects rest on."""
    preds = [d for d in card.test.predicates if d.get("pred") != "undisturbed"]
    out = {a for d in preds for a in d.get("args", [])} | set(card.public.robot.frames)
    out |= {f"{d['args'][0]}_handle" for d in preds if d.get("pred") == "open_frac" and d.get("args")}
    return out | {s for e in scene.entities if e.kind == "object" and (s := _support(scene, _pos(scene, e.id)))}


def _anchor(scene: Scene, p: np.ndarray, exclude: set[str]) -> str:
    # nearest static entity (fixture or region) to world point p: targets stay put while objects move
    cands = [e for e in scene.entities if e.kind in ("fixture", "region") and e.id not in exclude and e.id != "floor"
             and (_VISIBLE is None or e.id in _VISIBLE) and (_RELEVANT is None or e.id in _RELEVANT)]
    if not cands:
        cands = [e for e in scene.entities if e.id not in exclude and (_RELEVANT is None or e.id in _RELEVANT)] or \
            [e for e in scene.entities if e.id not in exclude]
    return min(cands, key=lambda e: float(np.linalg.norm(np.asarray(e.pose[:2]) - p[:2]))).id


def _over(scene: Scene, p: np.ndarray, exclude: set[str]) -> str | None:
    # T53: the object (or non-support fixture) world point p is held above: its xy box, padded OVER_PAD_M, contains p
    # and its top is the highest one below p. A reach or pour target above it is anchored on it, as the command says
    from spec2mpc.rubric.v2.predicates import quat_to_mat
    sups = {_support(scene, _pos(scene, e.id)) for e in scene.entities if e.kind == "object"}
    best, top = None, -np.inf
    for e in scene.entities:
        if e.kind not in ("object", "fixture") or e.extent is None or e.id in exclude | sups | {"floor"} \
                or (_VISIBLE is not None and e.id not in _VISIBLE):
            continue
        R = quat_to_mat(np.asarray(e.pose[3:], np.float64)[None])[0]
        loc = R.T @ (p - _pos(scene, e.id))
        z = float(e.pose[2] + np.abs(R[2]) @ _ext(scene, e.id))
        if np.all(np.abs(loc[:2]) <= _ext(scene, e.id)[:2] + OVER_PAD_M) and top < z <= p[2]:
            best, top = e.id, z
    return best


def _base_pos(robot: RobotSpec) -> np.ndarray:
    # world position of the robot's base frame at qpos0 (a fixed arm's base never moves), m
    import mujoco
    from spec2mpc.mpc.sampling.stages import resolve_frames
    from spec2mpc.robots.v2.registry import build_model
    m = build_model(robot)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    return np.asarray(resolve_frames(m, robot).pos(d)[list(robot.frames).index("base")], np.float64)


def bind(card: TaskCard, scene: Scene) -> Binding:
    """Read the hidden test into goals. scene: the ground-truth scene of the card's world."""
    robot, b = card.public.robot, Binding(family=card.public.family)
    frames = set(robot.frames)
    held = {d["args"][0] for d in card.test.predicates if d.get("pred") == "held"}
    ids = {e.id for e in scene.entities}
    for d in card.test.predicates:
        name, args = d.get("pred"), list(d.get("args", []))
        if not args or args[0] in ("robot",):
            continue
        a = args[0]
        kind = "frame" if a in frames else ("hold" if a in held else "place")
        if name == "at_pose" and "pose" in d:
            p = np.asarray(d["pose"][:3], np.float64)
            if card.public.family == "arm" and (o := _over(scene, p, {a})):
                # T53: a target above a named object is held against that object, at a cm-rounded offset
                b.goals.append(Goal(a, o, np.round(p - _pos(scene, o), 2), kind, float(d.get("tol_m", 0.03))))
                continue
            if robot.name == "stretch" and kind == "frame" and \
                    (o := _over(scene, p - [0.0, MM2_TIP[0], MM2_TIP[1]], {a}) or _over(scene, p, {a})):
                # MM2: stretch's reach target holds the fingertips (MM2_TIP from the ee frame; the ee frame on T50's
                # cards) over the named object, so it is held against that object, at a cm-rounded offset (as T53)
                b.goals.append(Goal(a, o, np.round(p - _pos(scene, o), 2), kind, float(d.get("tol_m", 0.03))))
                continue
            if kind == "frame" and card.public.family == "arm" and robot.name != "stretch" and "base" in frames:
                # T48b: a fixed arm's reach target is held against its own base, which every seed sees exactly; a
                # fixture anchor can drop out of perception on some seeds and carries up to 2 cm of pose noise
                b.goals.append(Goal(a, "base", p - _base_pos(robot), kind, float(d.get("tol_m", 0.03))))
                continue
            anc = _anchor(scene, p, {a})
            b.goals.append(Goal(a, anc, p - _pos(scene, anc), kind, float(d.get("tol_m", 0.03))))
        elif name == "at_pose" and len(args) > 1 and args[1] in ids:
            b.goals.append(Goal(a, args[1], np.zeros(3), kind, float(d.get("tol_m", 0.03))))
        elif name in ("on", "inside", "in_region") and len(args) > 1 and args[1] in ids:
            tgt = args[1]
            dz = 0.0
            if a in ids and name == "on":
                dz = _ext(scene, tgt)[2] + _ext(scene, a)[2] + 0.005
            elif a in ids and name == "in_region":
                dz = _ext(scene, a)[2] + 0.005
            elif a in ids and name == "inside":
                dz = _ext(scene, a)[2] - _ext(scene, tgt)[2] + 0.01
            g = Goal(a, tgt, np.array([0.0, 0.0, dz]), kind, float(d.get("tol_m", 0.02)))
            # on(a, table) next to in_region(a, zone) only says "stay on the table": keep the region goal
            if not any(x.subject == a for x in b.goals):
                b.goals.append(g)
            elif name != "on":
                b.goals = [x for x in b.goals if x.subject != a] + [g]
        elif name == "open_frac" and f"{a}_handle" in ids:
            b.goals.append(Goal(f"{a}_handle", f"{a}_handle", np.zeros(3), "open"))
    if _VISIBLE is not None:
        # a target perception does not report is re-expressed against the nearest visible static entity; a
        # subject it does not report cannot be moved by any program
        keep = []
        for g in b.goals:
            if g.subject not in frames and g.subject not in _VISIBLE:
                continue
            if g.anchor not in frames and g.anchor not in _VISIBLE:
                p = _pos(scene, g.anchor) + g.offset
                anc = _anchor(scene, p, {g.subject})
                g = Goal(g.subject, anc, p - _pos(scene, anc), g.kind, g.tol_m)
            keep.append(g)
        b.goals = keep
    paths = [e.id for e in scene.entities if e.kind == "path"]
    b.path = paths[0] if paths else None
    return b


# ---- skeletons ----

def _T(type: str, *args: str, **params: float) -> Term:
    return Term(type, list(args), {k: float(v) for k, v in params.items()})


def _st(terms: list[Term], until: Term) -> Stage:
    return Stage(terms, until)


def _offs(o: np.ndarray, dz: float = 0.0) -> dict[str, float]:
    return {"x_offset_m": float(o[0]), "y_offset_m": float(o[1]), "z_offset_m": float(o[2] + dz)}


def _careful_speed(robot: RobotSpec, k: float | None = None) -> float:
    # Task 27 (t27q): the limit(speed) value that walks mid careful band (style_rank careful_speed_frac x v_nom). On a
    # policy-driven robot the limit caps the joystick command at safety_margin (hier._replan), and hier.CALIB maps the
    # command to body speed; other robots map 1:1. k: k x v_nom instead (Task 39 gentle seeds)
    from spec2mpc.mpc.sampling.adapter import physical_limits
    from spec2mpc.mpc.sampling.hier import CALIB
    from spec2mpc.mpc.sampling.solver import load_cfg
    from spec2mpc.tasks.goals import CFG
    k = float(np.mean(CFG["style_rank"]["careful_speed_frac"])) if k is None else k
    v = k * float(CFG["families"][robot.family]["v_nom_mps"])
    if robot.name in CALIB:
        cmd, body = CALIB[robot.name]["vx"]
        v = float(np.interp(v, body, cmd))
    return v / float(load_cfg(robot.family)["safety_margin"]) / physical_limits(robot)["base_speed_mps"]


def _capped(stages: list[Stage], v: float) -> list[Stage]:
    # Task 39: the stages with every speed limit at most v (a stage without one gets limit(speed) v) and smooth
    def lim(st: Stage) -> list[float]:
        return [t.params["value"] for t in st.terms if t.type == "limit" and t.args == ["speed"]]
    return [_st([t for t in st.terms if not (t.type == "limit" and t.args == ["speed"])]
                + [_T("limit", "speed", value=min([v] + lim(st))), _T("smooth")], st.until) for st in stages]


def _ground(b: Binding, g: Goal, robot: RobotSpec, horizon_s: float, scene: Scene,
            careful: bool = False, gentle: bool = False, tracks: bool = False, road: bool = False) -> list[Program]:
    frame = g.subject if g.subject in robot.frames else "base"
    go = _T("pose_to", frame, g.anchor, **_offs(g.offset))
    clear = _T("clearance", "robot", "scene", margin_m=float(robot.floors.get("min_clearance_m", 0.05)))
    stop = _st([_T("pose_to", frame, g.anchor, **_offs(g.offset))], _T("timeout", t_s=2.0))
    arrive = _T("dist_below", frame, g.anchor, d=0.3)
    kart = robot.family == "kart"
    slow = _T("limit", "speed", value=0.15)
    if kart:
        # a kart coasts once its program ends (drive torque 0), and a pose_to hold at the goal reverses after an
        # overshoot: every kart seed enters the goal slowly (arrive stage) and then brakes to rest (hold stage)
        stop = _st([_T("velocity_to", frame, w=10.0)], _T("timeout", t_s=KART_HOLD_S))
        brake = _st([_T("velocity_to", frame, w=10.0)], _T("timeout", t_s=KART_BRAKE_S))
        # arrive 1 m out inside a region (its xy half-extent at most): the hold then stops the kart near the centre
        half = float(np.min(_ext(scene, g.anchor)[:2]))
        arrive = _T("dist_below", frame, g.anchor, d=min(1.0, half)) if half > 0 else arrive
    if robot.family in ("quadruped", "humanoid"):
        # Task 21: arrive within the goal's xy half-extent (0.3 m at most), then hold the goal LEGGED_HOLD_S
        half = float(np.min(_ext(scene, g.anchor)[:2]))
        arrive = _T("dist_below", frame, g.anchor, d=min(0.3, half) if half > 0 else 0.3)
        stop = _st([_T("pose_to", frame, g.anchor, **_offs(g.offset))], _T("timeout", t_s=LEGGED_HOLD_S))

    def land(terms: list[Term]) -> list[Stage]:
        # reach the goal with these terms, then stop; a kart drives at speed to 10 m, then arrives slowly
        if not kart:
            return [_st(terms, arrive), stop]
        keep = [t for t in terms if t.type != "limit"]
        # Task 37: a kart over the slow limit only coasts (T36: 14 m/s into it, then into a wall), so the approach is
        # capped at KART_CAP and the brake stage stops it inside the 10 m hand-over before the slow arrive
        cap = _T("limit", "speed", value=min([KART_CAP] + [t.params["value"] for t in terms if t.type == "limit"]))
        return [_st(keep + [cap], _T("dist_below", frame, g.anchor, d=10.0)), brake, _st(keep + [slow], arrive), stop]
    out = [Program(land([go])),
           Program(land([go, clear, _T("limit", "speed", value=0.6)])),
           Program(land([go, clear, _T("smooth")]) if kart else
                   [_st([go, clear, _T("smooth")], _T("timeout", t_s=horizon_s))])]
    if robot.family in NAV_CLEAR_FAMILIES and not b.path:
        out[:0] = _detour(scene, robot, frame, g, clear, [_st([go], arrive), stop])
    if b.path:
        pts = np.asarray(scene.get(b.path).points, np.float64)
        length = float(np.sum(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)))
        # follow_path rewards progress in metres; the per-family weight compensates for the effort term's actuator
        # units (closed-loop sweep, 1-50 m paths; families not yet measured use 4)
        fp = _T("follow_path", frame, b.path, w_progress=W_PROGRESS.get(robot.family, 4.0), w_contour=1.0)
        s0 = next((e.pose[:2] for e in scene.entities if e.id == "start"), np.zeros(2))  # the spawn (Task 15b)
        near = float(np.linalg.norm(_pos(scene, g.anchor)[:2] + g.offset[:2] - s0)) < 2.0  # goal next to the start (lap)
        # a lap's finish sits by the start, so "near the finish" would fire at once: follow the path away from the
        # start first (a quarter lap time at 1 m/s, 1/8 to 1/2 lap at 0.5 to 2 m/s), then until near the finish
        done = _T("dist_below", frame, g.anchor, d=KART_SWITCH_D if kart else 1.0)
        follow = (lambda ts: [_st(ts, _T("timeout", t_s=min(150.0, length / 4.0))), _st(ts, done)]) if near else \
            (lambda ts: [_st(ts, done)])
        sect: list[Program] = []
        end_goal = float(np.linalg.norm(_pos(scene, g.anchor)[:2] + g.offset[:2] - pts[-1, :2])) < arrive.params["d"]
        if robot.family in ("quadruped", "humanoid") and end_goal:
            # Task 27: a legged route that ends at its goal may pass the goal early: follow it, in order, until
            # path_progress is the arrive distance from its end
            fp = _T("follow_path", frame, b.path, w_progress=W_PROGRESS.get(robot.family, 4.0),
                    w_contour=LEGGED_W_CONTOUR)
            s_end = max(0.0, length - arrive.params["d"])
            follow = lambda ts: [_st(ts, _T("path_progress", frame, b.path, s_frac=s_end / max(length, 1e-9)))]
            cuts = [(a, b_) for a, b_ in _corners(pts[:, :2]) if a < s_end]
            if cuts:
                # Task 27: follow the route at the floor speed on the straights and at v_ref_frac LEGGED_CORNER_VREF
                # through the corners, each section until path_progress reaches its end
                secs, s_at = [], 0.0
                for a, b_ in cuts:
                    secs += [(s_at, a, False), (a, min(b_, s_end), True)]
                    s_at = min(b_, s_end)
                secs.append((s_at, s_end, False))
                fc = Term("follow_path", fp.args, {**fp.params, "v_ref_frac": LEGGED_CORNER_VREF})
                sect = [Program([_st([fc] if slow_ else [fp],
                                        _T("path_progress", frame, b.path, s_frac=e / max(length, 1e-9)))
                                    for a, e, slow_ in secs if e - a > 1e-6] + [_st([go], arrive), stop])]
            sect.insert(0, Program(follow([Term("follow_path", fp.args, {**fp.params, "v_ref_frac": LEGGED_VREF})])
                                   + [_st([go], arrive), stop]))
            if careful:
                # Task 27 (t27q): a careful route walks mid band; the other seeds' limits (0.5, 0.6) walk above it
                lim = _T("limit", "speed", value=_careful_speed(robot))
                sect.insert(0, Program(follow([fp, lim]) + [_st([go, lim], arrive), stop]))
        arr = [_st([go, slow] if kart else [go], arrive), stop]
        out += [Program(follow([fp, clear]) + arr),
                Program(follow([fp]) + arr),
                Program(follow([fp, _T("limit", "speed", value=0.5)]) + arr)] + sect
        if robot.family in NAV_CLEAR_FAMILIES and not near:
            out[:0] = _corridor(scene, robot, frame, g, pts, clear, arr)
        if robot.family == "mobile_base" and not near:
            # Task 32: a fixture on the path (the lane_follow cone) stops the lane hold 0.6 m short of it, and pose_to
            # drifts out of the 0.75 m keep-right band. Hold the lane, sidestep MB_BYPASS_M right of the fixture, pass
            # it between waypoints MB_BYPASS_S before and past it, then hold the lane to the goal
            hold = _T("follow_path", frame, b.path, w_progress=W_PROGRESS[robot.family], w_contour=MB_LANE_HOLD)
            seg = np.diff(pts[:, :2], axis=0)
            tgt = _pos(scene, g.anchor) + g.offset
            for e in scene.entities:
                if e.kind not in ("object", "fixture") or e.points is not None or e.id == "floor":
                    continue
                c = _pos(scene, e.id)
                u = np.clip(np.sum((c[:2] - pts[:-1, :2]) * seg, 1) / np.maximum(np.sum(seg * seg, 1), 1e-12), 0, 1)
                q = pts[:-1, :2] + u[:, None] * seg
                k = int(np.argmin(np.linalg.norm(q - c[:2], axis=1)))
                if np.linalg.norm(q[k] - c[:2]) >= np.min(_ext(scene, e.id)[:2]):
                    continue
                tg = seg[k] / max(float(np.linalg.norm(seg[k])), 1e-9)
                for m in MB_BYPASS_M:
                    w1, w2 = (np.r_[m * tg[1] + s * tg[0], -m * tg[0] + s * tg[1], tgt[2] - c[2]]
                              for s in (-MB_BYPASS_S, MB_BYPASS_S))
                    out += [Program(
                        [_st([hold, clear], _T("dist_below", frame, e.id, d=MB_BYPASS_S + MB_BYPASS_IN_M)),
                         _st([_T("pose_to", frame, e.id, **_offs(w1)), clear],
                             _T("dist_below", frame, e.id, d=float(np.hypot(m, MB_BYPASS_S)) + 0.1)),
                         _st([_T("pose_to", frame, e.id, **_offs(w2)), clear],
                             _T("dist_below", frame, g.anchor, d=float(np.linalg.norm(tgt - c - w2)) + 0.2))]
                        + follow([hold, clear]) + arr)]
        if kart and not near:
            # Task 20: follow the path or drive to the goal at KART_CAP to 10 m, brake, arrive slowly
            cap = _T("limit", "speed", value=KART_CAP)
            out += [Program([_st(ts, _T("dist_below", frame, g.anchor, d=10.0)), brake, _st([go, slow], arrive), stop])
                    for ts in ([fp, clear, cap], [go, clear, cap])]
        if robot.family == "kart" and scene.get(g.anchor).kind == "region":
            # a kart at full speed overshoots a finish box: follow the path to 10 m (3D) from the region, enter it
            # slowly and stop inside; a slot also needs the heading, so the last seed lines up 2 m behind the region
            # along its yaw (a kart cannot move sideways) and drives in turned to that yaw
            near10 = _T("dist_below", frame, g.anchor, d=10.0)
            q = scene.get(g.anchor).pose[3:]
            yaw = 2.0 * np.arctan2(q[3], q[0])
            back = g.offset - 2.0 * np.array([np.cos(yaw), np.sin(yaw), 0.0])
            turned = _T("pose_to", frame, g.anchor, **_offs(g.offset), w_rot=W_ROT)
            # park cards also carry at_pose on the base: arrive in the slot's heading too
            heading = any(x.subject == g.subject and x is not g for x in b.goals)
            settle = _T("at_pose", frame, g.anchor, tol_m=0.3, tol_rad=0.1) if heading else arrive
            crawl = _T("limit", "speed", value=0.04)  # 1 m/s
            out += [Program([_st([fp], near10), _st([fp, slow], _T("contact", frame, g.anchor)),
                             _st([go, slow], arrive), stop]),
                    Program([_st([_T("pose_to", frame, g.anchor, **_offs(back), w_rot=W_ROT),
                                  _T("limit", "speed", value=0.3)], _T("dist_below", frame, g.anchor, d=3.0)),
                             _st([turned, slow], settle), stop])]
            # park: follow the lane slowly to beside the slot, then turn in at walking pace and stop (two hand-over
            # distances: 4 m leaves 2.3 m along a lane 3.25 m from the slot, 5 m the 4.7 m a forward S-turn needs)
            out += [Program([_st([fp, _T("limit", "speed", value=0.1)], _T("dist_below", frame, g.anchor, d=d)),
                             _st([turned, crawl], settle), stop]) for d in (KART_SWITCH_D, 5.0)]
            if heading:
                # Task 20: those hold the heading within about 0.2 rad (w_rot) and never turn in. This one enters
                # diagonally with the heading free at 1 m/s, aimed 1 m past the slot centre along the travel
                # direction and 0.5 m deeper (away from the lane), then straightens in the slot. It brakes first:
                # a kart over the crawl limit only coasts and cannot turn in
                c = _pos(scene, g.anchor)[:2] + g.offset[:2]
                k = int(np.argmin(np.linalg.norm(pts[:, :2] - c, axis=1)))
                ax = np.array([np.cos(yaw), np.sin(yaw)])
                ax = ax if ax @ (pts[min(k + 1, len(pts) - 1), :2] - pts[max(k - 1, 0), :2]) >= 0 else -ax
                n = (c - pts[k, :2]) - ((c - pts[k, :2]) @ ax) * ax
                aim = g.offset + np.r_[ax + 0.5 * n / max(float(np.linalg.norm(n)), 1e-6), 0.0]
                # T52b: a timed velocity_to stop froze the kart wherever the settle stage left it (0.35 to 0.93 m off
                # the slot centre across seeds), so these seeds end holding the slot pose closed-loop instead
                hold_slot = _st([turned, crawl], _T("timeout", t_s=KART_HOLD_S))
                out += [Program([_st([fp, _T("limit", "speed", value=0.1)], _T("dist_below", frame, g.anchor, d=d)),
                                 brake,
                                 _st([_T("pose_to", frame, g.anchor, **_offs(aim)), crawl],
                                     _T("dist_below", frame, g.anchor, d=1.0)),
                                 _st([turned, crawl], settle), hold_slot]) for d in (7.5, 9.0)]
                # the 1 s planner never builds the S-turn from a point target, so script it: from a crawl along the
                # lane, a velocity_to arc toward the slot then one away, each turning phi, where the lateral shift
                # 2R(1 - cos phi) covers the lane-to-slot offset and the turn-in starts 2R sin phi (plus dx) before it
                lat = float(np.linalg.norm(n)) - KART_LANE_DRIFT
                rad = KART_ARC_V / KART_ARC_RATE
                phi = float(np.arccos(max(-1.0, 1.0 - lat / (2.0 * rad))))
                sgn = -1.0 if ax[0] * n[1] - ax[1] * n[0] < 0 else 1.0  # yaw-rate sign of the arc toward the slot
                for wz, dx in ((0.6, 0.0), (0.6, 0.5)):
                    arcs = [_st([_T("velocity_to", frame, vx_mps=KART_ARC_V, wz_radps=s * wz, w=10.0)],
                                _T("timeout", t_s=phi / KART_ARC_RATE)) for s in (sgn, -sgn)]
                    d0 = float(np.hypot(2.0 * rad * np.sin(phi) + dx, lat))
                    near0 = _T("dist_below", frame, g.anchor, d=d0)
                    out += [Program([_st([fp, _T("limit", "speed", value=0.1)], near10), brake,
                                     _st([fp, crawl], near0)] + arcs + [_st([turned, crawl], settle), hold_slot])]
                # Task 20 (t20n): the crawl drifted 0.5 to 1.3 m off the lane under latency, which moved the turn-in
                # and the S-turn's end. These hold the lane (w_contour KART_LANE_HOLD), so dist_below fires at a
                # fixed point along the lane and the arcs cover the full lane-to-slot offset; then they settle as
                # above, or correct closed-loop (heading-free pose_to to 0.3 m, then the heading), or first reverse
                # straight KART_SHUFFLE_S for room to correct
                hold = _T("follow_path", frame, b.path, w_progress=W_PROGRESS.get(robot.family, 4.0),
                          w_contour=KART_LANE_HOLD)
                lat = float(np.linalg.norm(n))
                phi = float(np.arccos(max(-1.0, 1.0 - lat / (2.0 * rad))))
                fix = [_st([go, crawl], _T("dist_below", frame, g.anchor, d=0.3)), _st([turned, crawl], settle),
                       hold_slot]
                # T52b: the turned settle cannot remove a lateral error (a kart cannot move sideways) and stalls beside
                # the slot centre, so this correction first backs closed-loop to 2 m short of the slot along the travel
                # direction, heading held, for run-in to correct, then settles and holds
                rear = _st([_T("pose_to", frame, g.anchor, **_offs(g.offset - np.r_[2.0 * ax, 0.0]), w_rot=W_ROT),
                            crawl], _T("timeout", t_s=2.0 * KART_SHUFFLE_S))
                redo = [rear, _st([turned, crawl], settle), hold_slot]
                rev = _st([_T("velocity_to", frame, vx_mps=-KART_ARC_V, w=10.0)], _T("timeout", t_s=KART_SHUFFLE_S))
                for dx in (0.0, 0.5):
                    arcs = [_st([_T("velocity_to", frame, vx_mps=KART_ARC_V, wz_radps=s * 0.6, w=10.0)],
                                _T("timeout", t_s=phi / KART_ARC_RATE)) for s in (sgn, -sgn)]
                    near0 = _T("dist_below", frame, g.anchor, d=float(np.hypot(2.0 * rad * np.sin(phi) + dx, lat)))
                    head = [_st([hold, _T("limit", "speed", value=0.1)], near10), brake, _st([hold, crawl], near0)] + arcs
                    out += [Program(head + [_st([turned, crawl], settle), hold_slot]), Program(head + fix),
                            Program(head + [rev] + fix), Program(head + redo)]
            if road:
                out[:0] = _kart_road(b, g, robot, scene, fp, pts, turned, arrive, stop)
    if gentle:
        # Task 39: the other seeds' arrive and stop stages carry no speed limit, so they run at the floor speed: a
        # rover2d lap capped at 0.8 m/s surged to 1.2 m/s and 1.8 m/s^2 into the finish box. These drive to the goal
        # (and along the path) at GENTLE_V x v_nom and arrive and stop at GENTLE_FINISH of that, every stage smooth
        skel = [land([go, clear])] + ([follow([fp, clear]) + arr] if b.path else [])
        for k in GENTLE_V:
            v = _careful_speed(robot, k)
            out += [Program(_capped(st[:-2], v) + _capped(st[-2:], GENTLE_FINISH * v)) for st in skel]
    if careful:
        # Task 40: the careful route seed (t27q) exists only for a legged route that ends at its goal, so a careful
        # walk_to or a finish short of the route end had no seed under 1.35 v_nom. These walk every stage at CAREFUL_V
        # with CAREFUL_MARGIN clearance (t40 probes: spot fell stepping on a rock by the goal at the floor margin),
        # queued first so the search's patience cannot stop before them
        skel = [land([go])] + ([follow([fp]) + arr] if b.path else [])
        cm = [_T("clearance", "robot", "scene", margin_m=m * clear.params["margin_m"]) for m in CAREFUL_MARGIN]
        out[:0] = [Program(_capped([_st([t for t in s_.terms if t.type != "clearance"] + [c], s_.until) for s_ in st],
                                   _careful_speed(robot, k))) for c in cm for k in CAREFUL_V for st in skel]
    if gentle and robot.family in ("quadruped", "humanoid"):
        # Task 40: a legged robot brakes from cruise to a stop at the goal in one step (spot walk_to: 1.4 m/s^2), and
        # the gentle seeds that cruise below 0.25 limit fell. These cruise at RAMP_V x v_nom and step the limit down
        # RAMP_STEPS at RAMP_D from the goal, with CAREFUL_MARGIN clearance, queued first
        steps = [_T("dist_below", frame, g.anchor, d=d) for d in RAMP_D]
        cm = [_T("clearance", "robot", "scene", margin_m=m * clear.params["margin_m"]) for m in CAREFUL_MARGIN]
        ramp = []
        for c in cm:
            for st in [land([go, c])] + ([follow([fp, c]) + [_st([go, c], arrive), stop]] if b.path else []):
                for k in RAMP_V:
                    v = [_careful_speed(robot, k * f) for f in RAMP_STEPS]
                    ramp.append(Program(_capped(st[:-2], v[0]) + [s_ for u, w in zip(steps, v) for s_ in
                                                                  _capped([_st(st[-2].terms, u)], w)]
                                        + _capped(st[-2:], v[-1])))
        out[:0] = ramp
    if tracks and kart and b.path and end_goal and not near:
        # Task 37b: a race-track finish takes one smooth slow-down; the stop-start seeds above (brake on a timer 10 m
        # out, re-accelerate, brake again) hit walls at the finish and looked unnatural. These cruise at a cap until
        # path_progress is the braking distance from the route end, then follow the route at two falling reference
        # speeds with torque limited (no speed limit, so the kart brakes, never coasts) and stop inside the finish.
        # The slow seeds above (cruise capped under KART_TRACK_CAPS, then a crawl) stay: accel/jerk cards pick them
        from spec2mpc.mpc.sampling.adapter import physical_limits
        from spec2mpc.mpc.sampling.solver import load_cfg
        v_max = physical_limits(robot)["base_speed_mps"]
        eff = _T("limit", "effort", value=KART_TRACK_EFFORT)
        slow_to = [Term("follow_path", fp.args, {**fp.params, "w_progress": 0.5, "v_ref_frac": v / v_max})
                   for v in KART_TRACK_V]
        tail = [_st([slow_to[0], eff, clear], _T("dist_below", frame, g.anchor, d=KART_TRACK_SWITCH_D)),
                _st([slow_to[1], eff, clear], arrive),
                _st([_T("velocity_to", frame, w=10.0), eff, clear], _T("timeout", t_s=KART_HOLD_S))]
        kept = [p for p in out if any(t.type == "limit" and t.args == ["speed"]
                                      and t.params["value"] < min(KART_TRACK_CAPS) for t in p.stages[0].terms)]
        out = []
        for cap in KART_TRACK_CAPS:
            v1 = cap * v_max * float(load_cfg(robot.family)["safety_margin"])
            d = (v1 ** 2 - KART_TRACK_V[0] ** 2) / (2.0 * KART_TRACK_DECEL) + KART_TRACK_SWITCH_D + KART_TRACK_PAD_M
            until = _T("path_progress", frame, b.path, s_frac=max(0.0, length - d) / max(length, 1e-9), tol_m=2.0)
            out += [Program([_st([t, _T("limit", "speed", value=cap), clear], until)] + tail) for t in (fp, go)]
        out += kept
    if kart:
        # Task 20: a kart planner sees curbs, cars, cones and walls only through clearance(robot, scene), so every
        # stage of every kart seed carries one (the family floor margin where the stage has none)
        out = [Program([st if any(t.type == "clearance" for t in st.terms) else Stage(list(st.terms) + [clear], st.until)
                        for st in p.stages]) for p in out]
    if robot.family in NAV_CLEAR_FAMILIES and any(e.kind in ("object", "fixture") and e.id != "floor"
                                                  for e in scene.entities):
        # Task 24: a wheeled nav planner sees curbs, walls, cars and obstacles only through a clearance term, so
        # every stage of every seed carries one (NAV_CLEAR_M where the stage has none)
        nc = _T("clearance", "robot", "scene", margin_m=NAV_CLEAR_M)
        out = [Program([st if any(t.type == "clearance" for t in st.terms) else Stage(list(st.terms) + [nc], st.until)
                        for st in p.stages]) for p in out]
    if robot.family in ("quadruped", "humanoid") and any(e.kind in ("object", "fixture") and e.id != "floor"
                                                         for e in scene.entities):
        # Task 27: likewise for legged seeds, at the family floor margin (HierMPC adds margin_pad_m for leg swing)
        out = [Program([st if any(t.type == "clearance" for t in st.terms) else Stage(list(st.terms) + [clear], st.until)
                        for st in p.stages]) for p in out]
    if robot.family == "quadruped":
        out += _step_off(scene, robot, g, clear, out)
    return out


def _step_off(scene: Scene, robot: RobotSpec, g: Goal, clear: Term, progs: list[Program]) -> list[Program]:
    # T54: a box spawned between the feet (walk_to-*-spot-e47eb8-s0: payload_0 under the base) comes within 0.04 m
    # of a hind foot as the trot walks forward off it. A sideways trot keeps every foot in its fore/aft lane, so these
    # seeds first strafe until the stance clears the box by the floor plus STEP_OFF_PAD_M, then run each seed above
    import mujoco
    from spec2mpc.mpc.sampling.stages import resolve_frames
    from spec2mpc.robots.v2.registry import build_model
    m = build_model(robot)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    p = np.asarray(resolve_frames(m, robot).pos(d), np.float64)[:, :2]  # [F, 2] frames at spawn
    s0 = next((np.asarray(e.pose[:2], np.float64) for e in scene.entities if e.id == "start"), None)
    p = p - p[list(robot.frames).index("base")] + (p[list(robot.frames).index("base")] if s0 is None else s0)
    lo, hi = p.min(0), p.max(0)
    under = [e for e in scene.entities if e.kind in ("object", "fixture") and e.extent is not None
             and e.points is None and e.id != "floor" and np.all((lo < e.pose[:2]) & (e.pose[:2] < hi))]
    if not under:
        return []
    r0 = resolve_frames(m, robot).mat(d)[list(robot.frames).index("base")]
    left = np.array([-r0[1, 0], r0[0, 0]])  # body +y in the world
    need = float(robot.floors.get("min_clearance_m", 0.05)) + STEP_OFF_PAD_M
    side = 1.0 if (_pos(scene, g.anchor)[:2] - p.mean(0)) @ left >= 0 else -1.0
    for sg in (side, -side):  # toward the goal's side first
        for s in np.arange(0.1, 1.01, 0.05):
            if float(np.min(_box_field(scene, p + sg * s * left))) >= need:
                strafe = _st([_T("velocity_to", "base", vy_mps=sg * STEP_OFF_V_MPS, w=10.0), clear],
                             _T("timeout", t_s=float(s) / STEP_OFF_V_MPS))
                return [Program([strafe] + list(q.stages)) for q in progs]
    return []


def _box_field(scene: Scene, P: np.ndarray) -> np.ndarray:
    # xy distance, m, from each point P [N, 2] to the nearest standing object or fixture box (what clearance measures)
    from spec2mpc.rubric.v2.predicates import quat_to_mat
    D = np.full(len(P), np.inf)
    for e in scene.entities:
        if e.kind not in ("object", "fixture") or e.extent is None or e.points is not None or e.id == "floor":
            continue
        R = quat_to_mat(np.asarray(e.pose[3:], np.float64)[None])[0][:2, :2]
        q = np.maximum(np.abs((P - np.asarray(e.pose[:2])) @ R) - np.asarray(e.extent[:2]), 0.0)
        D = np.minimum(D, np.hypot(q[:, 0], q[:, 1]))
    return D


def corridor_path(scene: Scene, start: np.ndarray, goal: np.ndarray, margin_m: float,
                  lo: np.ndarray, hi: np.ndarray) -> np.ndarray | None:
    """T47: shortest xy path [K, 2] from start to goal inside the box lo..hi whose every cell keeps at least margin_m
    from the scene's boxes, paying extra within CORRIDOR_PREFER_M of the margin; None when no such corridor exists."""
    import heapq
    h = CORRIDOR_GRID_M
    xs, ys = np.arange(lo[0], hi[0] + h, h), np.arange(lo[1], hi[1] + h, h)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    D = _box_field(scene, np.stack([X.ravel(), Y.ravel()], 1)).reshape(X.shape)
    cell = lambda p: (int(np.clip(round((p[0] - xs[0]) / h), 0, len(xs) - 1)),
                      int(np.clip(round((p[1] - ys[0]) / h), 0, len(ys) - 1)))
    si, gi = cell(start), cell(goal)
    ok = D >= margin_m
    ok[si] = ok[gi] = True
    pen = 1.0 + np.maximum(margin_m + CORRIDOR_PREFER_M - D, 0.0) / CORRIDOR_PREFER_M
    dist, par, pq = {si: 0.0}, {}, [(0.0, si)]
    while pq:
        c, (i, j) = heapq.heappop(pq)
        if (i, j) == gi:
            break
        if c > dist[(i, j)]:
            continue
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            a, b_ = i + di, j + dj
            if 0 <= a < len(xs) and 0 <= b_ < len(ys) and ok[a, b_]:
                n = c + h * float(np.hypot(di, dj)) * 0.5 * (pen[i, j] + pen[a, b_])
                if n < dist.get((a, b_), np.inf):
                    dist[(a, b_)], par[(a, b_)] = n, (i, j)
                    heapq.heappush(pq, (n, (a, b_)))
    if gi not in dist:
        return None
    path = [gi]
    while path[-1] in par:
        path.append(par[path[-1]])
    return np.array([[xs[i], ys[j]] for i, j in path[::-1]])


def _corridor(scene: Scene, robot: RobotSpec, frame: str, g: Goal, pts: np.ndarray, clear: Term,
              arr: list[Stage]) -> list[Program]:
    # T47: the planner keeps the base at least the floor margin plus the footprint pad (the radius of the circles
    # covering the footprint box, user-approved 2026-11-08) from every box, so a route through a narrower gap stalls
    # every candidate in front of it (BARN, barn_stall_debug). Where a corridor that wide links the start to the goal,
    # drive it instead: pose_to waypoints CORRIDOR_STEP_M apart along the corridor, each against its nearest visible
    # static entity, then arrive as usual
    from spec2mpc.mpc.sampling.solver import load_cfg
    from spec2mpc.mpc.sampling.stages import footprint_circles
    margin = clear.params["margin_m"] + (footprint_circles(robot)[1] if load_cfg(robot.family).get("footprint_pad")
                                         else 0.0)
    if float(np.min(_box_field(scene, pts[:, :2]))) >= margin:
        return []  # the route clears the planner margin: the follow_path seeds drive it
    goal = _pos(scene, g.anchor)[:2] + g.offset[:2]
    boxes = np.array([e.pose[:2] for e in scene.entities if e.kind in ("object", "fixture") and e.extent is not None
                      and e.points is None and e.id != "floor"])
    allp = np.vstack([pts[:, :2], goal[None]] + ([boxes] if len(boxes) else []))
    path = corridor_path(scene, pts[0, :2], goal, margin, allp.min(0) - 0.5, allp.max(0) + 0.5)
    if path is None:
        return []
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    z0 = float(pts[0, 2])
    # anchors as _anchor's (static, visible), nearest first, but one the robot is not already within reach of at the
    # previous waypoint, so dist_below cannot end the stage on entry
    cands = [e.id for e in scene.entities if e.kind in ("fixture", "region") and e.id != "floor"
             and (_VISIBLE is None or e.id in _VISIBLE)]
    stages, prev = [], pts[0, :3]
    for sk in np.arange(CORRIDOR_STEP_M, s[-1] - 1.0, CORRIDOR_STEP_M):
        w = np.array([np.interp(sk, s, path[:, 0]), np.interp(sk, s, path[:, 1]), z0])
        ok = [(float(np.linalg.norm(w - _pos(scene, a))), a) for a in cands]
        ok = sorted((d, a) for d, a in ok if np.linalg.norm(prev - _pos(scene, a)) > d + 2.0 * CORRIDOR_TOL_M)
        off = w - _pos(scene, ok[0][1]) if ok else np.full(3, np.inf)
        if np.any(np.abs(off) > 2.0):
            continue  # no anchor in reach (open ground): the next waypoint's pose_to drives straight past it
        seg = prev[:2] + np.linspace(0.0, 1.0, 20)[:, None] * (w[:2] - prev[:2])
        if float(np.min(_box_field(scene, seg))) < margin - CORRIDOR_TOL_M:
            return []  # skipping cut a corner the planner will not drive
        stages.append(_st([_T("pose_to", frame, ok[0][1], **_offs(off)), clear],
                          _T("dist_below", frame, ok[0][1], d=float(np.linalg.norm(off)) + CORRIDOR_TOL_M)))
        prev = w
    lim = _T("limit", "speed", value=0.5)
    return [Program(stages + arr), Program([_st(st.terms + [lim], st.until) for st in stages] + arr)]


def _detour(scene: Scene, robot: RobotSpec, frame: str, g: Goal, clear: Term, arr: list[Stage]) -> list[Program]:
    # T52b: a go_to with no route drives pose_to straight at the goal, so a box on that line stalls every seed in
    # front of it (go_to-neutral-diffdrive-80103f-s0 stopped 0.17 m from its start). Where the line misses the planner
    # margin, drive to each corner of the corridor (each corner the line of sight from the previous one cannot pass),
    # then arrive as usual. Pointers name regions only: perception drops a fixture once it leaves the field of view,
    # which ends the program as invalid_reference. A corner within the pose_to offset range of a region is a pose_to
    # on it; one in open ground is scripted, a velocity_to turn onto the leg's heading, then straight along it
    import mujoco
    from spec2mpc.mpc.sampling.solver import load_cfg
    from spec2mpc.mpc.sampling.stages import footprint_circles, resolve_frames
    from spec2mpc.robots.v2.registry import build_model
    margin = clear.params["margin_m"] + (footprint_circles(robot)[1] if load_cfg(robot.family).get("footprint_pad")
                                         else 0.0)
    s0 = next((np.asarray(e.pose[:3], np.float64) for e in scene.entities if e.id == "start"), None)
    s0 = _base_pos(robot) if s0 is None else s0
    goal = _pos(scene, g.anchor) + g.offset
    lin = np.linspace(0.0, 1.0, 40)[:, None]
    seen = lambda a, b_: float(np.min(_box_field(scene, a + lin * (b_ - a)))) >= margin
    if seen(s0[:2], goal[:2]):
        return []
    boxes = np.array([e.pose[:2] for e in scene.entities if e.kind in ("object", "fixture") and e.extent is not None
                      and e.points is None and e.id != "floor"])
    allp = np.vstack([s0[None, :2], goal[None, :2]] + ([boxes] if len(boxes) else []))
    path = corridor_path(scene, s0[:2], goal[:2], margin, allp.min(0) - 0.5, allp.max(0) + 0.5)
    if path is None:
        return []
    corners, i = [], 0
    while True:
        j = max((k for k in range(i + 1, len(path)) if seen(path[i], path[k])), default=None)
        if j is None:
            return []
        if j == len(path) - 1:
            break
        corners.append(np.r_[path[j], s0[2]])
        i = j
    m = build_model(robot)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    r0 = resolve_frames(m, robot).mat(d)[list(robot.frames).index("base")]
    yaw = float(np.arctan2(r0[1, 0], r0[0, 0]))
    cands = [e.id for e in scene.entities if e.kind == "region" and (_VISIBLE is None or e.id in _VISIBLE)]
    stages, prev = [], s0
    for w in corners:
        offs = sorted((float(np.linalg.norm(w - _pos(scene, a))), a) for a in cands
                      if np.all(np.abs(w - _pos(scene, a)) <= 2.0))
        # the stage ends on the region the robot closes on fastest, among those whose distance falls all the way to
        # the corner (projection past the corner), so dist_below cannot fire early
        ends = [(float(np.linalg.norm(prev - _pos(scene, a)) - np.linalg.norm(w - _pos(scene, a))), a) for a in cands
                if (_pos(scene, a) - prev)[:2] @ (w - prev)[:2] >= (w - prev)[:2] @ (w - prev)[:2]]
        ends = [x for x in ends if x[0] > CORRIDOR_TOL_M]
        if not ends:
            return []
        e_ = max(ends)[1]
        near = _T("dist_below", frame, e_, d=float(np.linalg.norm(w - _pos(scene, e_))) + CORRIDOR_TOL_M)
        head = float(np.arctan2(*(w - prev)[1::-1]))
        if offs:
            stages.append(_st([_T("pose_to", frame, offs[0][1], **_offs(w - _pos(scene, offs[0][1]))), clear], near))
        else:
            turn = float(np.angle(np.exp(1j * (head - yaw))))
            if abs(turn) > 0.1:
                stages.append(_st([_T("velocity_to", frame, wz_radps=float(np.sign(turn)) * DETOUR_TURN_RADPS,
                                      w=10.0)], _T("timeout", t_s=abs(turn) / DETOUR_TURN_RADPS)))
            stages.append(_st([_T("velocity_to", frame, vx_mps=DETOUR_V_MPS, w=10.0), clear], near))
        prev, yaw = w, head
    lim = _T("limit", "speed", value=0.5)
    return [Program(stages + arr), Program([_st(st.terms + [lim], st.until) for st in stages] + arr)]


def _kart_road(b: Binding, g: Goal, robot: RobotSpec, scene: Scene, fp: Term, pts: np.ndarray, turned: Term,
               arrive: Term, stop: Stage) -> list[Program]:
    # T51: a CommonRoad kart drives its route from rest and must stop in the goal region, in the goal's heading,
    # within a horizon of 1.5x the rest-to-rest time at 0.6 of top speed. The seeds above brake 10 m out, crawl in at
    # 3.6 m/s and stop behind a car parked on the route. These cruise at KART_ROAD_CAPS, slow down once (as the
    # tracks seeds, Task 37b), enter the region along its heading (pose_to with w_rot) and stop. The bypass seeds
    # first pass each car on the route (all traffic is frozen at its t=0 pose in the sim) on its roomier side.
    # pose_to offsets (2 m) and dist_below (10 m) cannot reach past a car, so the lane change is scripted as for the
    # park S-turn: velocity_to arcs out, straight past the car, arcs back, started by path_progress
    from spec2mpc.mpc.sampling.adapter import physical_limits
    from spec2mpc.mpc.sampling.solver import load_cfg
    from spec2mpc.rubric.v2.predicates import quat_to_mat
    frame, path = fp.args
    v_max = physical_limits(robot)["base_speed_mps"] * float(load_cfg(robot.family)["safety_margin"])
    tgt = _pos(scene, g.anchor) + g.offset
    floor = float(robot.floors.get("min_clearance_m", 0.05))
    eff = _T("limit", "effort", value=KART_ROAD_EFFORT)
    slow_to = [Term("follow_path", fp.args, {**fp.params, "w_progress": 0.5, "v_ref_frac": v / v_max})
               for v in KART_TRACK_V]
    launch = Term("follow_path", fp.args, {**fp.params, "w_progress": KART_ROAD_WP})
    seg = np.diff(pts[:, :2], axis=0)
    ln = np.linalg.norm(seg, axis=1)
    s0 = np.r_[0.0, np.cumsum(ln)[:-1]]
    length = float(np.sum(ln))

    def along(p: np.ndarray) -> tuple[float, int]:
        # arc length of the route point nearest world point p, and its segment
        u = np.clip(np.sum((p - pts[:-1, :2]) * seg, 1) / np.maximum(ln * ln, 1e-12), 0.0, 1.0)
        j = int(np.argmin(np.linalg.norm(pts[:-1, :2] + u[:, None] * seg - p, axis=1)))
        return float(s0[j] + u[j] * ln[j]), j

    def at(s: float) -> Term:
        return _T("path_progress", frame, path, s_frac=float(np.clip(s / max(length, 1e-9), 0.0, 1.0)), tol_m=2.0)

    s_goal = along(tgt[:2])[0]
    # the route may end short of the region centre: hand over to the turned pose_to 1 m before its end
    d_end = min(10.0, max(arrive.params["d"], float(np.linalg.norm(tgt[:2] - pts[-1, :2])) + 1.0))

    def tail(cap: float) -> list[Stage]:
        # cruise, then one effort-limited slow-down to the crawl speed (a limit only coasts, a velocity_to stop at
        # speed spins the kart), enter the region turned to its heading and stop
        lim = _T("limit", "speed", value=cap)
        v1 = cap * v_max
        d = max(0.0, v1 ** 2 - KART_TRACK_V[0] ** 2) / (2.0 * KART_TRACK_DECEL * KART_ROAD_EFFORT / KART_TRACK_EFFORT) \
            + KART_TRACK_PAD_M
        return [_st([launch, lim], at(s_goal - d_end - d)),
                _st([slow_to[0], eff], _T("dist_below", frame, g.anchor, d=d_end)),
                _st([turned, eff, _T("limit", "speed", value=0.15)], arrive), stop]

    # cars on the route: footprint within the kart half width plus floor clearance (and 0.3 m) of the route
    dense = np.concatenate([pts[:-1, :2] + f * seg for f in np.linspace(0.0, 1.0, 10, endpoint=False)])
    on = []
    for e in scene.entities:
        if e.kind not in ("object", "fixture") or e.id == "floor" or e.extent is None:
            continue
        R = quat_to_mat(np.asarray(e.pose[3:], np.float64)[None])[0][:2, :2]
        gap = np.linalg.norm(np.maximum(np.abs((dense - _pos(scene, e.id)[:2]) @ R) - _ext(scene, e.id)[:2], 0.0), axis=1)
        if float(np.min(gap)) < KART_HALF_W + floor + 0.3:
            on.append((along(_pos(scene, e.id)[:2])[0], e.id, R))
    out = [Program(tail(cap)) for cap in KART_ROAD_CAPS]

    def room(p: np.ndarray, skip: str) -> float:
        # footprint gap from world point p to the nearest object other than skip, m
        return min([float(np.linalg.norm(np.maximum(np.abs(quat_to_mat(np.asarray(e.pose[3:], np.float64)[None])[0][
            :2, :2].T @ (p - _pos(scene, e.id)[:2])) - _ext(scene, e.id)[:2], 0.0))) for e in scene.entities
            if e.kind in ("object", "fixture") and e.id not in ("floor", skip) and e.extent is not None] + [99.0])

    if on:
        # pass the parked cars in route order: slow on the route, arc out to the roomier side so the kart clears
        # the car's footprint by pad, straight past it, arc back, and resume the route at the cruise cap
        cap, v = KART_ROAD_CAPS[0], KART_PASS_CAP * v_max
        cl = _T("clearance", "robot", "scene", margin_m=floor)
        lp = _T("limit", "speed", value=KART_PASS_CAP)
        for pad in KART_PASS_PADS:
            stages: list[Stage] = []
            for s_c, i, R in sorted(on):
                j = along(_pos(scene, i)[:2])[1]
                u = seg[j] / max(float(ln[j]), 1e-9)
                n = np.array([-u[1], u[0]])
                hl, hw = float(np.abs(R.T @ u) @ _ext(scene, i)[:2]), float(np.abs(R.T @ n) @ _ext(scene, i)[:2])
                c = _pos(scene, i)[:2]
                rp = pts[j, :2] + ((c - pts[j, :2]) @ u) * u
                lat = [float((c - rp) @ n) + sg * (hw + KART_HALF_W + pad) for sg in (1.0, -1.0)]
                y = max(lat, key=lambda y: min(room(rp + y * n + a * u, i)
                                                for a in np.linspace(-hl - 3.0, hl + 3.0, 9)))
                wz, sy = abs(y) / (v * KART_ARC_T_S ** 2), float(np.sign(y))  # lateral v wz t^2 over two arcs
                pre = 2.0 * v * KART_ARC_T_S + 2.0

                def arc(w: float, t: float) -> Stage:
                    return _st([_T("velocity_to", frame, vx_mps=v, wz_radps=w, w=KART_ARC_W), lp], _T("timeout", t_s=t))
                stages += [_st([fp, _T("limit", "speed", value=cap), cl], at(s_c - hl - pre - KART_PASS_SLOW_M)),
                           _st([fp, lp, cl], at(s_c - hl - pre)),
                           arc(sy * wz, KART_ARC_T_S), arc(-sy * wz, KART_ARC_T_S),
                           arc(0.0, (2.0 * hl + 2.0 * KART_HALF_L + 2.0) / v),
                           arc(-sy * wz, KART_ARC_T_S), arc(sy * wz, KART_ARC_T_S)]
            out.append(Program(stages + tail(cap)))
    return out


def _corners(pts: np.ndarray, ds: float = 0.05) -> list[tuple[float, float]]:
    # [(s_a, s_b)] arc intervals, m, of an xy route [N, 2] where its heading turns more than LEGGED_CORNER_RAD between
    # LEGGED_CORNER_M behind and ahead; intervals closer than 2 LEGGED_CORNER_M merge
    seg = np.diff(pts, axis=0)
    ln = np.linalg.norm(seg, axis=1)
    seg, ln = seg[ln > 1e-9], ln[ln > 1e-9]
    if not len(ln):
        return []
    s = np.r_[0.0, np.cumsum(ln)]
    q = np.arange(0.0, s[-1], ds)
    j = np.clip(np.searchsorted(s, q, side="right") - 1, 0, len(ln) - 1)
    h = np.unwrap(np.arctan2(seg[j, 1], seg[j, 0]))
    k, i = int(round(LEGGED_CORNER_M / ds)), np.arange(len(q))
    turn = np.abs(h[np.minimum(i + k, len(q) - 1)] - h[np.maximum(i - k, 0)]) > LEGGED_CORNER_RAD
    out: list[tuple[float, float]] = []
    for a in np.flatnonzero(turn & ~np.r_[False, turn[:-1]]):
        b = a + int(np.argmin(np.r_[turn[a:], False]))
        if out and q[a] - out[-1][1] < 2 * LEGGED_CORNER_M:
            out[-1] = (out[-1][0], float(q[b - 1]))
        else:
            out.append((float(q[a]), float(q[b - 1])))
    return out


def _legged(progs: list[Program], family: str) -> list[Program]:
    # legged robots walk only with balance and a gait in every stage (the Task 2 legged go-to recipe)
    if family not in ("quadruped", "humanoid"):
        return progs
    extra = [_T("balance"), Term("gait", ["trot" if family == "quadruped" else "walk"], {})]
    return [Program([Stage(list(st.terms) + extra, st.until) for st in p.stages]) for p in progs]


def _reach(g: Goal, robot: RobotSpec) -> list[Program]:
    go = _T("pose_to", g.subject, g.anchor, **_offs(g.offset))
    return [Program([_st([go], _T("timeout", t_s=6.0))]),
            Program([_st([go, _T("smooth")], _T("timeout", t_s=8.0))]),
            Program([_st([go, _T("clearance", "robot", "scene", margin_m=0.03)], _T("timeout", t_s=8.0))]),
            # T48: a target just above an object rests the fingers on it, so this one
            # holds the ee REACH_LIFT_M higher
            Program([_st([_T("pose_to", g.subject, g.anchor, **_offs(g.offset, REACH_LIFT_M))], _T("timeout", t_s=6.0))])]


def _level(w_rot: float = 30.0) -> Term:
    # keep the hand's orientation (pose_to weighs position only): a tilted hand puts the fingertips gz * sin(tilt)
    # beside the point the ee frame is steered to, so they land on the object instead of around it. Travel uses a
    # softer hold (a hard one stalls the planner); the vertical approach, descent and close hold hard
    return _T("relative_pose", "ee", "base", w_pos=0.0, w_rot=w_rot)


def _grasp_stages(obj: str, scene: Scene, gz: float, lift: float = 0.15, slow_k: float = 1.0) -> list[Stage]:
    # high above, down the vertical line, close, lift (the planner ignores objects, so the hand must come down
    # vertically or it sweeps the object away; lift is against the static support, not the moving object)
    sup = _anchor(scene, _pos(scene, obj) - [0, 0, 0.05], {obj})
    up = _pos(scene, obj) - _pos(scene, sup) + [0, 0, lift + gz]
    ee, slow, lv = "ee", _T("limit", "speed", value=0.4), _level()
    return [_st([_T("gripper", "open"), _T("pose_to", ee, obj, z_offset_m=gz + 0.25), lv], _T("timeout", t_s=2.0 * slow_k)),
            _st([_T("gripper", "open"), _T("pose_to", ee, obj, z_offset_m=gz + 0.08),
                 _T("approach_axis", ee, obj, "-z", dist_m=gz + 0.08), slow, _level(100.0)], _T("timeout", t_s=2.5 * slow_k)),
            _st([_T("gripper", "open"), _T("pose_to", ee, obj, z_offset_m=gz),
                 _T("approach_axis", ee, obj, "-z", dist_m=max(gz, 0.0), w=5.0), _T("limit", "speed", value=0.2),
                 _level(100.0)], _T("timeout", t_s=3.0 * slow_k)),
            # close in place (against the support): a hand chasing the object its fingers push lets it slip away
            _st([_T("gripper", "close"), _T("pose_to", ee, sup, **_offs(_pos(scene, obj) - _pos(scene, sup), gz)),
                 _level(100.0)], _T("timeout", t_s=0.8)),
            _st([_T("gripper", "close"), _T("pose_to", ee, sup, **_offs(up)), _T("limit", "speed", value=0.25),
                 _level(100.0)], _T("timeout", t_s=2.0))]


def _carry_stages(g: Goal, scene: Scene, gz: float, obj_z_half: float, release: bool,
                  w_level: float = 30.0) -> list[Stage]:
    # carry high over the target, lower vertically, release, retreat up; ee targets are the object target plus
    # the grasp offset. Slow: the planner's jerks at stage changes shake a held object out of the weak panda grip
    ee, slow, lv = "ee", _T("limit", "speed", value=0.25), _level(w_level)
    tgt = g.offset + [0, 0, gz]
    out = [_st([_T("gripper", "close"), _T("pose_to", ee, g.anchor, **_offs(tgt, 0.2)), slow, lv],
               _T("timeout", t_s=2.5)),
           _st([_T("gripper", "close"), _T("pose_to", ee, g.anchor, **_offs(tgt)), slow, lv], _T("timeout", t_s=2.0))]
    if release:
        out += [_st([_T("gripper", "open"), _T("pose_to", ee, g.anchor, **_offs(tgt)), lv], _T("timeout", t_s=0.8)),
                _st([_T("gripper", "open"), _T("pose_to", ee, g.anchor, **_offs(tgt, 0.15)), slow, lv],
                    _T("timeout", t_s=1.5))]
    else:
        out += [_st([_T("gripper", "close"), _T("pose_to", ee, g.anchor, **_offs(tgt)), lv], _T("timeout", t_s=3.0))]
    return out


def _push(g: Goal, scene: Scene, gz: float, floor: float = 0.0) -> list[Program]:
    # stand behind the object on the far side from the target, then drive the ee through to the target
    obj = g.subject
    p0 = _pos(scene, obj)
    goal_p = _pos(scene, g.anchor) + g.offset
    d = goal_p[:2] - p0[:2]
    u = d / max(np.linalg.norm(d), 1e-6)
    back = float(np.max(_ext(scene, obj)[:2])) + 0.05
    sup = _anchor(scene, p0 - [0, 0, 0.05], {obj})
    z = p0[2] - _pos(scene, sup)[2] + gz
    start = np.r_[p0[:2] - back * u, 0.0] - np.r_[_pos(scene, sup)[:2], 0.0] + [0, 0, z]
    end = np.r_[goal_p[:2] - (back - 0.03) * u, 0.0] - np.r_[_pos(scene, sup)[:2], 0.0] + [0, 0, z]
    ee = "ee"
    stages = [_st([_T("gripper", "close"), _T("pose_to", ee, sup, **_offs(start, 0.1))], _T("timeout", t_s=2.5)),
              _st([_T("gripper", "close"), _T("pose_to", ee, sup, **_offs(start))], _T("timeout", t_s=1.5)),
              _st([_T("gripper", "close"), _T("pose_to", ee, sup, **_offs(end)), _T("limit", "speed", value=0.3)],
                  _T("timeout", t_s=6.0)),
              _st([_T("gripper", "close"), _T("pose_to", ee, sup, **_offs(end, 0.1))], _T("timeout", t_s=1.5))]
    # T48b: the same push with the hand held pointing down and the start reached from high above: a free hand
    # tilts, so the wrist hangs at object height beside the ee and sweeps bystanders (hole_0, can_0) on the way down
    # and along the push; a level hand keeps the wrist above the ee
    lv, slow = _level(), _T("limit", "speed", value=0.3)
    level = [_st([_T("gripper", "close"), _T("pose_to", ee, sup, **_offs(start, 0.25)), _level()], _T("timeout", t_s=2.5)),
             _st([_T("gripper", "close"), _T("pose_to", ee, sup, **_offs(start)), slow, lv], _T("timeout", t_s=2.5)),
             _st([_T("gripper", "close"), _T("pose_to", ee, sup, **_offs(end)), slow, lv], _T("timeout", t_s=6.0)),
             _st([_T("gripper", "close"), _T("pose_to", ee, sup, **_offs(end, 0.15)), slow, lv], _T("timeout", t_s=1.5))]
    # T48d: the level push with the whole arm (base, ee and the clear_links spheres) kept clear of each bystander:
    # every object or fixture other than the pushed one and its support, at the clearance floor
    by = [e.id for e in scene.entities if e.kind in ("object", "fixture") and e.extent is not None
          and e.id not in (obj, "floor", _support(scene, p0)) and (_VISIBLE is None or e.id in _VISIBLE)]
    clear = [_T("clearance", "robot", i, margin_m=floor) for i in by]
    # the clear level push driven 0.4 half heights below the centre, with a softer hold on the high travel and 4 s
    # to come down: the tall box (0.08 m on a 0.034 m base) tips when pushed at its centre, and under the hard hold
    # a 7-dof arm with its ee at the pads (panda, xarm7) misses the start within 2.5 s and lands past the object
    lo = np.r_[0.0, 0.0, -0.4 * float(_ext(scene, obj)[2])]
    low = [_st([_T("gripper", "close"), _T("pose_to", ee, sup, **_offs(start, 0.25)), _level(10.0)],
               _T("timeout", t_s=2.5)),
           _st([_T("gripper", "close"), _T("pose_to", ee, sup, **_offs(start + lo)), slow, lv], _T("timeout", t_s=4.0)),
           _st([_T("gripper", "close"), _T("pose_to", ee, sup, **_offs(end + lo)), slow, lv], _T("timeout", t_s=6.0)),
           level[3]]
    return [Program([_st(st.terms + clear, st.until) for st in level]), Program(level), Program(stages),
            Program([_st(st.terms + clear, st.until) for st in low])]


def _top(scene: Scene, i: str) -> float:
    # world height of fixture i's top face
    from spec2mpc.rubric.v2.predicates import quat_to_mat
    e = scene.get(i)
    return float(e.pose[2] + np.abs(quat_to_mat(np.asarray(e.pose[3:], np.float64)[None])[0][2]) @ _ext(scene, i))


def _scrub(g: Goal, scene: Scene, gz: float, strokes: int = 6, half_m: float = 0.04) -> list[Program]:
    # wipe (Task 19 scrubbed): grasp the sponge, lower it onto the spill, stroke it back and forth pressed on the
    # counter (scrubbed counts path only while the sponge touches the support, and the spill region's centre sits
    # above the counter top, so the strokes aim the sponge's bottom press_m into the top), then release it there
    go = gz + max(_ext(scene, g.subject)[2] - 0.035, 0.0)
    carry = _carry_stages(g, scene, go, _ext(scene, g.subject)[2], True)
    sup = _support(scene, _pos(scene, g.anchor))
    out = []
    for press, ax in ((0.003, 0), (0.01, 0), (0.003, 1)):
        tgt = g.offset + [0, 0, go - 0.005]
        if sup is not None:
            tgt[2] = _top(scene, sup) - _pos(scene, g.anchor)[2] + _ext(scene, g.subject)[2] - press + go
        rub = [_st([_T("gripper", "close"), _T("pose_to", "ee", g.anchor, **_offs(tgt + half_m * (-1) ** k * np.eye(3)[ax])),
                    _T("limit", "speed", value=0.3), _level()], _T("timeout", t_s=1.2)) for k in range(strokes)]
        out.append(Program(_grasp_stages(g.subject, scene, go) + carry[:2] + rub + carry[2:]))
    return out


def _rub(g: Goal, scene: Scene, gz: float, strokes: int = 3, half_m: float = 0.05) -> list[Program]:
    # wipe by pushing (Task 19 scrubbed, any gripper yaw: a fixed-yaw hand cannot grasp a sponge lying across its
    # fingers): push the sponge across the spill to half_m past its centre, then push it back and forth along the
    # same line, each stroke from behind the sponge (up, over, down behind it, push)
    obj = g.subject
    p0, c = _pos(scene, obj), _pos(scene, g.anchor) + g.offset
    u = np.r_[(c - p0)[:2] / max(np.linalg.norm((c - p0)[:2]), 1e-6), 0.0]
    back = float(np.max(_ext(scene, obj)[:2])) + 0.05
    sup = _anchor(scene, p0 - [0, 0, 0.05], {obj})
    z = p0[2] - _pos(scene, sup)[2] + gz

    def at(q: np.ndarray, d: np.ndarray, dz: float = 0.0) -> Term:  # the hand behind sponge point q (d: push direction)
        return _T("pose_to", "ee", sup, **_offs(np.r_[(q - d * back)[:2] - _pos(scene, sup)[:2], z], dz))

    def push(q: np.ndarray, d: np.ndarray, t_s: float) -> Stage:  # push the sponge centre to q
        return _st([_T("gripper", "close"), at(q + 0.03 * d, d), _T("limit", "speed", value=0.3)], _T("timeout", t_s=t_s))
    st = [_st([_T("gripper", "close"), at(p0, u, 0.1)], _T("timeout", t_s=2.5)),
          _st([_T("gripper", "close"), at(p0, u)], _T("timeout", t_s=1.5)), push(c + half_m * u, u, 5.0)]
    for k in range(strokes):
        d = u * (-1) ** (k + 1)  # first stroke back toward the start
        st += [_st([_T("gripper", "close"), _T("pose_to", "ee", obj, z_offset_m=gz + 0.1)], _T("timeout", t_s=0.7)),
               _st([_T("gripper", "close"), _T("pose_to", "ee", obj, **_offs(-back * d, gz + 0.1))], _T("timeout", t_s=1.5)),
               _st([_T("gripper", "close"), _T("pose_to", "ee", obj, **_offs(-back * d, gz))], _T("timeout", t_s=0.8)),
               push(c + half_m * d, d, 1.5)]
    return [Program(st)]


def _gentle(stages: list[Stage], v: float = 0.15, k: float = 1.25) -> list[Stage]:
    # the same stages slower and smoother, with k times the time: a cylinder held in flat pads turns out of them
    # under the planner's sideways jerks
    def lim(t: Term) -> Term:
        return _T("limit", "speed", value=min(v, t.params["value"])) if t.type == "limit" else t
    return [_st([lim(t) for t in s.terms] + [_T("smooth")], _T("timeout", t_s=s.until.params["t_s"] * k)) for s in stages]


def _pour(g: Goal, scene: Scene, go: float) -> list[Program]:
    # pour (Task 19 tipped): carry the held cup over the target, tip it by turning the hand (pointing down, 180
    # degrees from upright) toward the anchor's upright orientation for t_s, then return the cup in hand to the
    # target with the orientation free: tipped is an event (the tilt over the target), at_pose and held the end state
    carry = _carry_stages(g, scene, go, _ext(scene, g.subject)[2], False)
    tgt = _offs(g.offset + [0, 0, go])
    out = []
    for w_rot, t_s in ((5.0, 1.5), (5.0, 3.0), (20.0, 1.0), (50.0, 0.6)):
        tip = _st([_T("gripper", "close"), _T("pose_to", "ee", g.anchor, **tgt, w_rot=w_rot)], _T("timeout", t_s=t_s))
        hold = _st([_T("gripper", "close"), _T("pose_to", "ee", g.anchor, **tgt)], _T("timeout", t_s=6.0))
        out.append(Program(_grasp_stages(g.subject, scene, go) + carry[:2] + [tip, hold]))
    return out


def _handover(g: Goal, scene: Scene, go: float) -> list[Program]:
    # handover (Task 19): the hand-off region is a 3D box at the arm's reach limit, so carry the held object to
    # the region's point nearest the arm base (inset m, object centre at the box bottom + m), no high pass over
    # it, then hold it there. The hand may tilt there (no level term) to reach; the grasp gets more time to align
    p, e = _pos(scene, g.anchor), _ext(scene, g.anchor)
    out = []
    for m, lv in ((0.02, True), (0.02, False), (0.035, False)):
        q = np.clip(np.zeros(3), p - e + m, p + e - m)  # arm bases sit at the world origin
        q[2] = p[2] - e[2] + m
        tgt, hold = _offs(q - p + [0, 0, go]), [_level()] if lv else []
        out.append(Program(_grasp_stages(g.subject, scene, go, slow_k=1.5) + [
            _st([_T("gripper", "close"), _T("pose_to", "ee", g.anchor, **tgt), _T("limit", "speed", value=0.4)]
                + hold, _T("timeout", t_s=6.0)),
            _st([_T("gripper", "close"), _T("pose_to", "ee", g.anchor, **tgt)] + hold, _T("timeout", t_s=4.0))]))
    return out


STRETCH_TIP = (0.081, 0.047)  # stretch fingertip centre from its ee frame (link_gripper_slider), m: out along the
#                               arm and down (the hand points along the telescoping arm, 30 degrees below level)
STRETCH_SIDE_REACH = 0.42  # m, deepest pick or place point from a side face that the stretch arm reaches
STRETCH_EE0 = (-0.021, 0.192)  # T50: stretch ee frame from the base with the arm retracted (along the heading, out
#                                along the arm), m


def _side_reach(g: Goal, scene: Scene) -> list[Program]:
    # T50 (stretch): the hand starts below the table top 6 cm from its edge, so a pose_to that extends and lifts at
    # once jams the fingertips on the table's side face (data/previews/v2_t50/reach_c1.png). Raise the retracted arm,
    # extend over the table, then lower onto the target, with the base held on its own line (the robot starts at the
    # world origin, yaw 0, and the arm extends toward -y)
    a, t = _pos(scene, g.anchor), _pos(scene, g.anchor) + g.offset
    base = _T("pose_to", "base", g.anchor, **_offs(np.array([t[0] - STRETCH_EE0[0], 0.0, 0.0]) - a))
    lv = _level()
    out = []
    for up in (0.05, 0.15):
        def ee(y: float, z: float) -> Term:
            return _T("pose_to", g.subject, g.anchor, **_offs(np.array([t[0], y, z]) - a))
        out.append(Program([
            _st([_T("gripper", "close"), base, ee(-STRETCH_EE0[1], t[2] + up), lv], _T("timeout", t_s=5.0)),
            _st([_T("gripper", "close"), base, ee(t[1], t[2] + up), _T("limit", "speed", value=0.3), lv],
                _T("timeout", t_s=4.0)),
            _st([_T("gripper", "close"), base, ee(t[1], t[2]), _T("limit", "speed", value=0.15), _T("smooth"), lv],
                _T("timeout", t_s=4.0))]))
    return out


MM2_TIP = (0.148, 0.107)  # MM2: stretch fingertip bottom from its ee frame, m: out along the arm (-y) and down
#                          (goals.MM_TIP_M); the retracted fingertips hang 0.09 m past a table edge at y -0.25
MM2_TIP_PAD_M = 0.15  # the hand travels with its fingertips this far over every object top it passes, m
MM2_LIFT_GAP_M = 0.17  # and rises where the retracted hand stays this far (xy) from every obstacle, m
MM2_LIFT_SPAN_M = 1.0  # searched along the base's line within this of the start, m
MM2_DRIVE_V = 0.15  # stage timeouts allow this base speed, m/s


def _mm2_gap(scene: Scene, x: float) -> float:
    # xy distance from the retracted stretch hand (ee frame to fingertips along -y, at world x) to the nearest
    # obstacle box (objects and fixtures but the supports)
    ys = (-STRETCH_EE0[1] - MM2_TIP[0] - 0.02, -STRETCH_EE0[1] + 0.02)
    best = np.inf
    for e in scene.entities:
        if e.kind not in ("object", "fixture") or e.extent is None or e.id in ("table_0", "counter_0", "floor"):
            continue
        p, h = _pos(scene, e.id), _ext(scene, e.id)
        dx = max(abs(p[0] - x) - h[0] - 0.03, 0.0)
        dy = max(ys[0] - (p[1] + h[1]), (p[1] - h[1]) - ys[1], 0.0)
        best = min(best, float(np.hypot(dx, dy)))
    return best


def _raise_reach(g: Goal, scene: Scene, fast: bool = False) -> list[Program]:
    # MM2 (stretch): searched reach programs swing the hand out low while the arm extends, and _side_reach's lift
    # in place passes the retracted fingertips 0.08 m from objects near the table edge (data/previews/v2_mm2/).
    # Drive the base (arm held) to a point on its line where the retracted hand rises clear, lift it until the
    # fingertips pass MM2_TIP_PAD_M over every object top in the strip it then crosses, drive to the target's x,
    # extend, and lower onto the target (the robot starts at the world origin, yaw 0, the arm extends toward -y)
    a, t = _pos(scene, g.anchor), _pos(scene, g.anchor) + g.offset
    x0, y0 = STRETCH_EE0[0], -STRETCH_EE0[1]
    tops = [p[2] + h[2] for e in scene.entities if e.kind == "object" and e.extent is not None
            for p, h in [(_pos(scene, e.id), _ext(scene, e.id))]
            if abs(p[0] - t[0]) < h[0] + 0.15 and min(y0, t[1]) - MM2_TIP[0] - h[1] - 0.1 < p[1] < y0 + h[1] + 0.1]
    zs = max([t[2]] + [z + MM2_TIP_PAD_M + MM2_TIP[1] for z in tops])
    xs = [x for x in np.round(np.arange(-MM2_LIFT_SPAN_M, MM2_LIFT_SPAN_M + 1e-9, 0.025), 3)
          if _mm2_gap(scene, x + x0) >= MM2_LIFT_GAP_M]
    xl = min(xs, key=lambda x: abs(x + x0 - t[0]) + 0.5 * abs(x)) if xs else 0.0
    lv, xt = _level(), t[0] - x0

    def base(x: float) -> Term:
        return _T("pose_to", "base", g.anchor, **_offs(np.array([x, 0.0, 0.0]) - a))
    out = []
    for w in (1.0, 3.0):
        def ee(x: float, y: float, z: float) -> Term:
            return _T("pose_to", g.subject, g.anchor, **_offs(np.array([x, y, z]) - a), **({"w": w} if w != 1.0 else {}))
        st = []
        if abs(xl) > 0.02:
            st.append(_st([_T("gripper", "close"), base(xl), _T("relative_pose", "ee", "base", w_pos=30.0, w_rot=30.0)],
                          _T("timeout", t_s=1.5 + abs(xl) / MM2_DRIVE_V)))
        st.append(_st([_T("gripper", "close"), base(xl), ee(xl + x0, y0, zs), lv], _T("timeout", t_s=3.0)))
        if abs(xt - xl) > 0.02:
            st.append(_st([_T("gripper", "close"), base(xt), ee(t[0], y0, zs), lv],
                          _T("timeout", t_s=1.5 + abs(xt - xl) / MM2_DRIVE_V)))
        # a fast card caps no stage's speed (style.GATE_FAST_CAP)
        cap = [] if fast else [_T("limit", "speed", value=0.3)]
        st += [_st([_T("gripper", "close"), base(xt), ee(t[0], t[1], zs), *cap, lv], _T("timeout", t_s=3.0)),
               _st([_T("gripper", "close"), base(xt), ee(t[0], t[1], t[2]),
                    *([] if fast else [_T("limit", "speed", value=0.15), _T("smooth")]), lv], _T("timeout", t_s=3.0))]
        out.append(Program(st))
    return out


def _side(objs: list[Goal], scene: Scene) -> list[Program]:
    # stretch (Task 19): the hand points out along the arm, so it grasps from the side. Park the base off a face of
    # the support (the arm then points along u into the support), slide the open hand in along u at the object's
    # height, close, lift, carry to the target with the base moved along the face, lower, release, back out. Base
    # and hand targets together fix the base yaw (the arm extends sideways from the base). Faces: the one nearest
    # the start at two stand-offs, and each side face that reaches every pick and place point, entered around the
    # near corner (the open fingers spread across u, so a side face clears neighbours that one along u would hit)
    sup = _support(scene, _pos(scene, objs[0].subject)) or _anchor(scene, _pos(scene, objs[0].subject), set())
    c, e = _pos(scene, sup), _ext(scene, sup)
    i = int(np.argmax(np.abs(c[:2])))  # the robot starts at the world origin
    out_d, down = STRETCH_TIP
    ee, lv = "ee", _level()
    pts = [p for g in objs for p in (_pos(scene, g.subject), _pos(scene, g.anchor) + g.offset)]
    # the near face first at the base's own line: the diff-drive base gets there driving along its heading, while
    # the stand-offs below need a sideways move it cannot plan (T49: data/previews/v2_t49/stretch_base_first.png)
    faces = [(i, np.sign(c[i]), 0.25), (i, np.sign(c[i]), 0.35)]
    if abs(c[i]) - e[i] > 0.0:
        faces.insert(0, (i, np.sign(c[i]), abs(c[i]) - e[i]))
    faces += [(1 - i, -s, 0.35) for s in (-1.0, 1.0)
              if max(e[1 - i] - s * (p[1 - i] - c[1 - i]) for p in pts) <= STRETCH_SIDE_REACH]
    progs = []
    for k, sgn, stand in faces:
        u = sgn * np.eye(3)[k]
        st: list[Stage] = []
        if k != i:  # around the near corner, arm stowed
            q = np.zeros(3)
            q[i] = c[i] - np.sign(c[i]) * (e[i] + 0.2)
            q[k] = c[k] - u[k] * (e[k] + stand)
            st += [_st([_T("gripper", "close"), _T("pose_to", "base", sup, **_offs(q - c)),
                        _T("relative_pose", ee, "base", w_pos=30.0, w_rot=30.0)], _T("timeout", t_s=6.0))]
        for g in objs:
            def base_at(p: np.ndarray) -> Term:
                q = p.copy()
                q[k] = c[k] - u[k] * (e[k] + stand)
                q[2] = 0.0
                return _T("pose_to", "base", sup, **_offs(q - c))

            def hand(rel: np.ndarray, back: float = 0.0, up: float = 0.0) -> Term:
                return _T("pose_to", ee, sup, **_offs(rel - (out_d + back) * u + [0, 0, down + up]))
            o = _pos(scene, g.subject)
            t = _pos(scene, g.anchor) + g.offset
            ob, tb = base_at(o), base_at(t)
            slow = _T("limit", "speed", value=0.3)
            # T50: raise the retracted hand first (extending and lifting at once jams the fingertips on the support's
            # side face), then park with the closed hand high above the neighbours, open and come down behind the object
            back = (o - c) @ u + e[k] + stand - out_d - STRETCH_EE0[1]
            st += [_st([_T("gripper", "close"), ob, hand(o - c, back, 0.2), lv], _T("timeout", t_s=3.0)),
                   _st([_T("gripper", "close"), ob, hand(o - c, 0.1, 0.2), lv], _T("timeout", t_s=5.0)),
                   _st([_T("gripper", "open"), ob, hand(o - c, 0.1, 0.1), slow, lv], _T("timeout", t_s=3.0)),
                   _st([_T("gripper", "open"), ob, hand(o - c, 0.1), lv], _T("timeout", t_s=2.0)),
                   _st([_T("gripper", "open"), ob, hand(o - c), slow, lv], _T("timeout", t_s=3.0)),
                   _st([_T("gripper", "close"), ob, hand(o - c), lv], _T("timeout", t_s=1.0)),
                   _st([_T("gripper", "close"), ob, hand(o - c, 0.0, 0.1), slow, lv], _T("timeout", t_s=2.0)),
                   _st([_T("gripper", "close"), tb, hand(t - c, 0.0, 0.1), slow, lv], _T("timeout", t_s=8.0))]
            if g.kind == "place":
                st += [_st([_T("gripper", "close"), tb, hand(t - c), slow, lv], _T("timeout", t_s=3.0)),
                       _st([_T("gripper", "open"), tb, hand(t - c), lv], _T("timeout", t_s=1.0)),
                       _st([_T("gripper", "open"), tb, hand(t - c, 0.1, 0.05), slow, lv], _T("timeout", t_s=2.0))]
            else:
                st += [_st([_T("gripper", "close"), tb, hand(t - c), slow, lv], _T("timeout", t_s=4.0))]
        progs.append(Program(st))
    return progs


def _open(g: Goal, scene: Scene, gz: float, sty: str = "neutral", margin: float = 0.0) -> list[Program]:
    # grasp the handle, then pull it toward the robot (-x, the generator's opening direction). ARM4: the pull is held
    # against the handle it pulls (R3d: a cabinet_0 anchor is not named by the command), so the target leads the
    # moving handle by the pull and the drawer runs to its stop
    h = g.subject
    out = []
    for pull in ([-0.1, 0.0, 0.0], [-0.2, 0.0, 0.0], [-0.3, 0.0, 0.0]):
        anc, tgt = h, np.asarray(pull)
        out.append(Program([
            _st([_T("gripper", "open"), _T("pose_to", "ee", h, x_offset_m=-0.08, z_offset_m=gz)], _T("timeout", t_s=2.5)),
            _st([_T("gripper", "open"), _T("pose_to", "ee", h, z_offset_m=gz)], _T("timeout", t_s=1.5)),
            _st([_T("gripper", "close"), _T("pose_to", "ee", h, z_offset_m=gz)], _T("timeout", t_s=0.8)),
            _st([_T("gripper", "close"), _T("pose_to", "ee", anc, **_offs(tgt, gz))]
                + ([] if sty == "fast" else [_T("limit", "speed", value=0.4)]), _T("timeout", t_s=5.0))]))
    # the same pulls entered from 0.25 m above the approach point: an arm whose start pose holds the hand over the
    # cabinet (panda) otherwise comes down across the drawer front, and a fingertip drags the drawer open too fast
    # (drawers only: a door's high entry comes down among the kitchen counter's objects)
    if h.startswith("drawer"):
        out += [Program([_st([_T("gripper", "open"), _T("pose_to", "ee", h, x_offset_m=-0.08, z_offset_m=gz + 0.25)],
                             _T("timeout", t_s=2.5))] + p.stages) for p in out]
    # ARM4 (R3d b079-b081): fast pulls carry no speed cap, energy_saving gets its own pulls capped at 0.25, and careful
    # walks every stage capped with the whole arm held clear of each bystander (every fixture or object other than
    # the pulled drawer and its handle) at the card's clearance margin
    if sty == "energy_saving":
        return [Program(_capped(p.stages, 0.25)) for p in out]
    if sty == "careful":
        by = [e.id for e in scene.entities if e.kind in ("object", "fixture") and e.extent is not None
              and e.id not in (h, h.removesuffix("_handle"), "floor") and (_VISIBLE is None or e.id in _VISIBLE)]
        clear = [_T("clearance", "robot", i, margin_m=margin) for i in by]
        return [Program([_st(st.terms + clear, st.until) for st in _capped(p.stages, 0.3)]) for p in out]
    return out


def _close(g: Goal, scene: Scene, gz: float) -> list[Program]:
    # C1 close_drawer (at_pose on a handle), three ways, each ending by backing straight out along the slide until
    # the hand is clear of every front in its lateral band (another drawer's handle above this one included), and
    # only then rising, so no finger hooks a handle on the way out:
    # (1) push the handle itself with the gripper shut (the release check allows contact with the target only);
    # (2) grasp the handle from above, slide it to the closed target, release; (3) push the drawer's front face
    # just below the top edge (a level hand cannot reach the handle's height that close to an arm's base)
    h, anc = g.subject, g.anchor
    body = h.removesuffix("_handle")
    p0, goal_p = _pos(scene, h), _pos(scene, anc) + g.offset
    u = (goal_p - p0) / max(float(np.linalg.norm(goal_p - p0)), 1e-6)
    shift = goal_p - p0  # this drawer's travel to closed
    face = _pos(scene, body) - float(np.abs(u) @ _ext(scene, body)) * u  # front face centre of the drawer
    top = _pos(scene, body)[2] + _ext(scene, body)[2]
    # the retreat line: 8 cm before the nearest front (closed poses) of the entities beside the slide line
    lat = lambda q: np.linalg.norm((q - p0)[:2] - float((q - p0)[:2] @ u[:2]) * u[:2])  # noqa: E731
    s_back = min(float((_pos(scene, e.id) + (shift if e.id in (h, body) else 0.0)) @ u - np.abs(u) @ _ext(scene, e.id))
                 for e in scene.entities if e.extent is not None and e.id != "floor" and e.kind != "robot"
                 and lat(_pos(scene, e.id)) < float(np.abs(u[[1, 0, 2]]) @ _ext(scene, e.id)) + 0.15) - 0.08
    back = lambda q: q + (s_back - float(q @ u)) * u  # noqa: E731
    lv, out = _level(), []

    def tail(q: np.ndarray, grip: str, lvl: list) -> list[Stage]:
        # q: absolute ee point at the end of the push; back out level along -u, then up
        b = back(q) - _pos(scene, anc)
        return [_st([_T("gripper", grip), _T("pose_to", "ee", anc, **_offs(b)), _T("limit", "speed", value=0.2)] + lvl,
                    _T("timeout", t_s=float(np.linalg.norm(q - back(q))) / 0.2 + 1.0)),
                _st([_T("gripper", grip), _T("pose_to", "ee", anc, **_offs(b, 0.15)), _T("limit", "speed", value=0.2)] + lvl,
                    _T("timeout", t_s=1.5))]

    def push(start: np.ndarray, end: np.ndarray, v: float, lvl: list) -> Program:
        a, e = start - _pos(scene, anc), end - _pos(scene, anc)
        return Program([
            _st([_T("gripper", "close"), _T("pose_to", "ee", anc, **_offs(a, 0.15))] + lvl, _T("timeout", t_s=2.5)),
            _st([_T("gripper", "close"), _T("pose_to", "ee", anc, **_offs(a)), _T("limit", "speed", value=0.3)] + lvl,
                _T("timeout", t_s=2.5)),
            _st([_T("gripper", "close"), _T("pose_to", "ee", anc, **_offs(e)), _T("limit", "speed", value=v)] + lvl,
                _T("timeout", t_s=float(np.linalg.norm(end - start)) / v + 2.0)),
            _st([_T("gripper", "close"), _T("pose_to", "ee", anc, **_offs(e))] + lvl, _T("timeout", t_s=1.0))]
            + tail(end, "close", lvl))
    # (1) the handle's front, a little past its closed pose; level and free to tilt
    hf = p0 - float(np.abs(u) @ _ext(scene, h)) * u
    for over, lvl in ((0.01, [lv]), (0.03, [lv]), (0.01, []), (0.03, [])):
        out.append(push(hf - 0.04 * u, hf + shift + over * u, 0.15, lvl))
    # (2) grasp from above (as the pick seeds do), slide level to the closed target without lifting, hold, release
    for over, v in ((0.0, 0.15), (0.02, 0.15), (0.02, 0.25)):
        q = goal_p + over * u + [0.0, 0.0, gz]
        tgt = q - _pos(scene, anc)
        out.append(Program(_grasp_stages(h, scene, gz)[:4] + [
            _st([_T("gripper", "close"), _T("pose_to", "ee", anc, **_offs(tgt)), _T("limit", "speed", value=v), lv],
                _T("timeout", t_s=float(np.linalg.norm(goal_p - p0)) / v + 2.0)),
            _st([_T("gripper", "close"), _T("pose_to", "ee", anc, **_offs(tgt)), lv], _T("timeout", t_s=1.0)),
            _st([_T("gripper", "open"), _T("pose_to", "ee", anc, **_offs(tgt)), lv], _T("timeout", t_s=0.8))]
            + tail(q, "open", [lv])))
    # (3) the front face below the top edge, to a far target (the push force grows with the error); the last one
    # free to tilt (a level hand of some arms, xarm7, stays above the drawer top that close to the base)
    for over, dz, lvl in ((0.12, 0.015, [lv]), (0.12, 0.03, [lv]), (0.12, 0.03, [])):
        f = np.r_[face[:2], top - dz]
        out.append(push(f - 0.03 * u, f + shift + (over - 0.01) * u, 0.15, lvl))
    return out


def _soft_release(g: Goal, scene: Scene, go: float) -> list[Program]:
    # C1 stack: the pick-and-place with a gentle release: lower slowly to contact (g.offset sits 5 mm above it),
    # settle, open and stay still, then back off straight up, first slowly, so the hand does not drag the block off
    ee, lv = "ee", _level(100.0)
    out = []
    for press in (0.0, 0.004):
        t = g.offset + [0.0, 0.0, go - 0.005 - press]
        out.append(Program(_grasp_stages(g.subject, scene, go) + _carry_stages(g, scene, go, 0.0, False)[:1] + [
            _st([_T("gripper", "close"), _T("pose_to", ee, g.anchor, **_offs(t)), _T("limit", "speed", value=0.05), lv],
                _T("timeout", t_s=4.0)),
            _st([_T("gripper", "close"), _T("pose_to", ee, g.anchor, **_offs(t)), lv], _T("timeout", t_s=1.0)),
            _st([_T("gripper", "open"), _T("pose_to", ee, g.anchor, **_offs(t)), lv], _T("timeout", t_s=1.5)),
            _st([_T("gripper", "open"), _T("pose_to", ee, g.anchor, **_offs(t, 0.03)), _T("limit", "speed", value=0.03), lv],
                _T("timeout", t_s=1.5)),
            _st([_T("gripper", "open"), _T("pose_to", ee, g.anchor, **_offs(t, 0.15)), _T("limit", "speed", value=0.2), lv],
                _T("timeout", t_s=1.5))]))
    return out


def _held_stack(g: Goal, scene: Scene, go: float) -> Program:
    # C1 stack: the grasp, then the held block's own perceived pose steered over and onto the anchor, each stage ending
    # once the block is there (reached, its timeout a fallback), so an off-centre grip still lands it on the anchor's
    # top (debug card: 3/3 seeds, against 2/3 with the hand steered and with timeouts alone)
    o, slow, lv = g.subject, _T("limit", "speed", value=0.25), _level(100.0)
    carry = [_st([_T("gripper", "close"), _T("pose_to", o, g.anchor, **_offs(g.offset, dz)), slow, lv],
                 _T("reached", o, g.anchor, t_s=6.0, tol_m=tol, min_s=0.3, **_offs(g.offset, dz)))
             for dz, tol in ((0.2, 0.02), (0.0, 0.008))]
    return Program(_grasp_stages(o, scene, go) + carry + _carry_stages(g, scene, go, 0.0, True)[2:])


def _side_open(g: Goal, scene: Scene, gz: float) -> list[Program]:
    # T50b (stretch): its fixtures stand on the arm side with their fronts toward the robot at the world origin, so
    # _open's -x pull drags the handle sideways (data/previews/v2_t50/screen_open_drawer_lib0.png). Pull along the
    # handle's dominant axis toward the origin, which retracts the arm, after coming in from that side
    h = g.subject
    anc = _anchor(scene, _pos(scene, h), {h, h.rsplit("_handle", 1)[0]})
    p = _pos(scene, h)
    rel = p - _pos(scene, anc)
    i = int(np.argmax(np.abs(p[:2])))
    u, v = np.zeros(3), np.zeros(3)
    u[i], v[1 - i] = -np.sign(p[i]), 1.0
    out = []
    tip = STRETCH_TIP[0] * u  # the ee frame stands back along the arm so the fingertips (not the wrist) meet the handle
    gz = STRETCH_TIP[1]
    for pull in (0.3 * u, 0.25 * u - 0.15 * v, 0.25 * u + 0.15 * v):
        out.append(Program([
            _st([_T("gripper", "open"), _T("pose_to", "ee", h, **_offs(tip + 0.08 * u, gz))], _T("timeout", t_s=2.5)),
            _st([_T("gripper", "open"), _T("pose_to", "ee", h, **_offs(tip, gz))], _T("timeout", t_s=1.5)),
            _st([_T("gripper", "close"), _T("pose_to", "ee", h, **_offs(tip, gz))], _T("timeout", t_s=0.8)),
            _st([_T("gripper", "close"), _T("pose_to", "ee", anc, **_offs(rel + tip + pull, gz)), _T("limit", "speed", value=0.4)],
                _T("timeout", t_s=5.0))]))
    return out


def library(goal: str, card: TaskCard, scene: Scene, visible: set[str] | None = None) -> list[Program]:
    """Seed programs for one card: skeletons of its goal family bound to its entities (may be empty).
    scene: the ground-truth scene; visible: ids perception reports at the start (None: every entity)."""
    global _VISIBLE, _RELEVANT
    _VISIBLE = None if visible is None else set(visible)
    _RELEVANT = relevant(card, scene) if card.public.family in ARM_LIKE else None
    try:
        return _library(goal, card, scene)
    finally:
        _VISIBLE = _RELEVANT = None


def _library(goal: str, card: TaskCard, scene: Scene) -> list[Program]:
    robot = card.public.robot
    b = bind(card, scene)
    if not b.goals:
        return []
    fam = card.public.family
    gz = GRASP_Z.get(robot.name, 0.05)
    if fam not in ARM_LIKE or all(g.kind == "frame" and g.subject == "base" for g in b.goals):
        from spec2mpc.oracle.style import STYLE_FAMILIES, card_style
        careful = fam in STYLE_FAMILIES and card_style(card) == "careful"
        return _legged(_ground(b, b.goals[0], robot, card.test.horizon_s, scene, careful,
                               card_style(card) == "gentle", card.source == "tracks", card.source == "commonroad"), fam)
    objs = [g for g in b.goals if g.kind in ("place", "hold")]
    if not objs:
        g = b.goals[0]
        if g.kind != "open" and robot.name == "stretch":
            from spec2mpc.oracle.style import card_style
            return _raise_reach(g, scene, card_style(card) == "fast") + _reach(g, robot) + _side_reach(g, scene)
        if robot.name == "stretch":
            return _side_open(g, scene, gz)
        if g.kind == "open":
            from spec2mpc.oracle.style import gate_style
            m = [t["good"] for t in card.test.graded if t["term"] == "clearance"]
            return _open(g, scene, gz, gate_style(card), max(m + [float(robot.floors.get("min_clearance_m", 0.0))]))
        return _reach(g, robot)
    # pick-and-place chains every object goal in test order
    pp: list[Stage] = []
    for g in objs:
        # grasp at the centre when the palm clears the top, else 3.5 cm below the top: the panda's fingers are
        # 4.5 cm long, so a centre grasp of a mug or box rests the palm on it (and a grasp far above the centre
        # lets the object swing out of the pads)
        go = gz + max(_ext(scene, g.subject)[2] - 0.035, 0.0)
        pp += _grasp_stages(g.subject, scene, go) + _carry_stages(g, scene, go, _ext(scene, g.subject)[2],
                                                                     g.kind == "place")
    out = [Program(pp)]
    if len(objs) == 1 and objs[0].kind == "place" and objs[0].subject.endswith("_handle"):
        out = _close(objs[0], scene, gz) + out
    if len(objs) == 1 and objs[0].kind == "place" and goal in ("push", "slide", "wipe", "rearrange"):
        out += _push(objs[0], scene, gz, float(robot.floors.get("min_clearance_m", 0.0)))
    if len(objs) == 1 and objs[0].kind == "place" and goal == "wipe":
        out += _scrub(objs[0], scene, gz) + _rub(objs[0], scene, gz)
    go = gz + max(_ext(scene, objs[0].subject)[2] - 0.035, 0.0)
    if len(objs) == 1 and objs[0].kind == "place" and goal == "stack":
        out += _soft_release(objs[0], scene, go)
        from spec2mpc.program.vocab import HELD_ROBOTS
        if robot.name in HELD_ROBOTS:
            out += [_held_stack(objs[0], scene, go)]
    if len(objs) == 1 and objs[0].kind == "hold" and goal == "pour":
        out += _pour(objs[0], scene, go)
    if len(objs) == 1 and objs[0].kind == "hold" and goal == "handover":
        out += _handover(objs[0], scene, go)
    if goal == "level_carry":  # the hand held level (hard) for the whole carry, not only the descent
        out += [Program([s for g in objs for s in _grasp_stages(g.subject, scene, go) + _carry_stages(
            g, scene, go, _ext(scene, g.subject)[2], g.kind == "place", w_level=100.0)])]
        out += [Program(_gentle([s for g in objs for s in _grasp_stages(g.subject, scene, go) + _carry_stages(
            g, scene, go, _ext(scene, g.subject)[2], g.kind == "place", w_level=100.0)]))]
    if robot.name == "stretch":
        out += _side(objs, scene)
    # each program again with its orientation holds capped at w_rot 10: under the hard hold a 7-dof arm with its ee at
    # the pads (panda) comes down at about 5 cm/s and closes on air above the object
    out += [_soft(p) for p in out if any(t.type == "relative_pose" and t.params["w_rot"] > 10.0
                                         for st in p.stages for t in st.terms)]
    # Franka labels: pick and the place-family goals again, with each object grasped at its centre height, the gripper
    # closed until the release stage, and no pose anchored on the support the object starts on
    if robot.name == "panda" and goal in ("pick", "place", "precise_place", "stow", "rearrange", "shelf_place"):
        out += _franka(goal, objs, scene, gz, robot)
    return out


def _franka(goal: str, objs: list[Goal], scene: Scene, gz: float, robot: RobotSpec) -> list[Program]:
    # one pick and place per object (precise_place binds its block twice): the goal with the tightest tolerance
    last = list({g.subject: g for g in sorted(objs, key=lambda g: -g.tol_m)}.values())
    K, KS = (1, 1.4, 1.8, 1.8, 1, 1, 1, 1, 1, 1), (1.5, 1.8, 2, 1.8, 1.5, 1.3)
    if goal == "pick":
        opts = [dict(k=KS, cap=0.5, w_pos=5.0), dict(k=(1.2, 1.4, 1.8, 1.8, 1.3, 1), cap=0.6, w_rot=10.0),
                dict(k=(1, 1.4, 1.8, 1.8, 1, 1), w_pos=5.0), dict(k=(0.6, 0.5, 0.65, 1, 0.45, 0.5), cap=0.0, w_pos=5.0),
                dict(k=(0.8, 0.7, 1, 1.4, 0.6, 0.6), cap=0.0, w_pos=5.0)]
        return [Program([s for g in last for s in _own_place(g, scene, gz, **o)]) for o in opts]
    if goal == "shelf_place":
        opts = [dict(k=K, w_pos=2.0, w_rot=3.0, rest=0.02, front=0.0), dict(k=K, w_pos=2.0, w_rot=3.0, rest=0.025, front=0.02),
                dict(k=(1, 1.4, 1.8, 1.8, 1, 1, 1, 1.8, 1, 1), w_pos=2.0, w_rot=3.0, rest=0.025, front=0.02, two=True),
                dict(k=K, w_pos=2.0, w_rot=3.0, rest=0.025, front=0.0)]
        return [Program([s for g in last for s in _own_place(g, scene, gz, **o)]) for o in opts] + [
            Program([s for g in last for s in _held_place(g, scene, gz, 5.0, front=robot)])]
    if goal == "precise_place":
        opts = [dict(k=K, w_pos=5.0, w_rot=10.0, rest=0.02), dict(k=K, w_pos=5.0, rest=0.012)]
        return [Program([s for g in last for s in _own_place(g, scene, gz, **o)]) for o in opts] + [
            Program([s for g in last for s in _held_place(g, scene, gz, slow=False)])]
    base = _soft(Program([s for g in last for s in _high_place(g, scene, gz)]))
    slow = {1: 1.4, 2: 1.8, 3: 1.8, 8: 1.8}
    return [_retime(base, slow), _retime(base, slow, w_pos=5.0), base,
            _retime(base, dict(enumerate((0.75, 0.8, 1.07, 1.25, 0.5, 0.4, 0.53, 0.52, 0.8, 0.75, 0.67))), w_pos=5.0, cap=0.0)] + (
            [Program([s for g in last for s in _held_place(g, scene, gz)])] if goal in ("place", "rearrange") else [])


def _held_place(g: Goal, scene: Scene, gz: float, w_held: float = 2.0, slow: bool = True,
                front: RobotSpec | None = None) -> list[Stage]:
    # pick and place steered by the object's perceived pose (a held object as the moved thing of pose_to, vocab.py), so
    # an offset of the object in the grip is taken out before the release. slow: the last 7 cm above the object at the
    # final speed; front: onto a shelf with this robot, from in front of its front face, or from above when perception
    # would lose the object on the way
    o, ez = g.subject, float(_ext(scene, g.subject)[2])
    go = gz + max(ez - 0.035, 0.018)
    op, sh = _T("gripper", "open"), _T("gripper", "close")
    out: list[Stage] = []

    def st(grip: Term, pose: Term, t_s: float, speed: float = 0.0, rot: float = 100.0) -> None:
        lim = [_T("limit", "speed", value=speed)] if speed else []
        out.append(_st([grip, pose] + lim + [_level(rot)], _T("timeout", t_s=t_s)))

    def near(h: float) -> Term:  # the ee h above the object
        return _T("pose_to", o, "ee", z_offset_m=-h, w_pos=2.0)

    def own(z: float = 0.0, w: float = 2.0) -> Term:
        return _T("pose_to", "ee", "ee", z_offset_m=z, w_pos=w)

    def to(q: np.ndarray) -> Term:  # the held object's centre at q from the anchor
        return _T("pose_to", o, g.anchor, w_pos=w_held, **_offs(np.asarray(q)))

    st(op, near(go + 0.25), 2.5, 0.4 if slow else 0.0)
    st(op, near(go + (0.07 if slow else 0.08)), 4.0 if slow else 3.0, 0.2 if slow else 0.4)
    st(op, near(go), 4.0, 0.2)
    st(sh, own(w=5.0), 1.2)
    a, p = _pos(scene, g.anchor), _pos(scene, o)
    if front:
        A = _ext(scene, g.anchor)
        q = np.r_[-A[0] + 0.025, np.clip(-a[1], -A[1] + 0.16, A[1] - 0.16), A[2] + ez + 0.004]
        pre = np.r_[-A[0] - 0.16, q[1], q[2] + 0.06]
        if min(_in_view_m(front, a + pre), _in_view_m(front, a + q)) >= 0.0:
            st(sh, own((a + pre - p)[2]), 5.0, 0.4)
            st(sh, to(pre), 4.0, 0.25)
            st(sh, to(q + [0, 0, 0.06]), 4.0, 0.25)
        else:  # the front-most spot VIEW_M inside the view (else the deepest one), lifted to over the sides first
            xs = np.arange(-A[0] + 0.025, A[0] - 0.04, 0.005)
            q[0] = next((x for x in xs if _in_view_m(front, a + np.r_[x, q[1:]]) >= VIEW_M), xs[-1])
            pre = q + [0, 0, 0.1]
            # a lift in two parts sways less; its top, kept near the base, and the next waypoint leave the elbow bent
            top = p[:2] * min(1.0, 0.45 / np.hypot(*p[:2])) - a[:2]
            st(sh, to(p - a + [0, 0, 0.15]), 3.0, 0.4)
            st(sh, to(np.r_[top, pre[2]]), 5.0, 0.4)
            st(sh, to(q + [0, 0, 0.08]), 4.0, 0.25)
        st(sh, to(q + [0, 0, 0.02]), 2.5, 0.25)
        st(sh, to(q), 4.0, 0.25)
        st(op, own(w=5.0), 1.0)
        st(op, own(0.1, 10.0), 2.5, 0.25, 40.0)
        st(op, _T("pose_to", "ee", g.anchor, w_pos=2.0, **_offs(pre + [0, 0, go + 0.03])), 2.5, 0.25)
        return out
    off, up = _rest_over(g, scene, go, 0.004)
    st(sh, own(up - go + a[2] - p[2]), 2.5, 0.25)
    st(sh, to(np.r_[off[:2], up - go]), 4.0, 0.25)
    st(sh, to(off + [0, 0, 0.03]), 4.0, 0.15)
    st(sh, to(off), 4.0, 0.15)
    st(op, own(w=5.0), 1.0)
    st(op, own(0.15), 2.0, 0.25)
    return out


def _in_view_m(robot: RobotSpec, p: np.ndarray) -> float:
    # how far p lies inside the edge of view of perception (a sensor at the base, at the origin), m; negative: outside
    f = robot.perception
    half, rng = float(f.get("fov_rad", 2 * np.pi)) / 2, float(f.get("range_m", np.inf))
    ang = np.arctan2(p[1], p[0]) - float(f.get("sensor_yaw_rad", 0.0))
    a = half - abs((ang + np.pi) % (2 * np.pi) - np.pi)
    side = np.hypot(p[0], p[1]) * np.sin(np.clip(a, -np.pi / 2, np.pi / 2)) if half < np.pi else np.inf
    return float(min(side, rng - np.linalg.norm(p)))


def _retime(p: Program, k: dict[int, float], w_pos: float = 0.0, cap: float = 1.0) -> Program:
    # the stage times scaled by k (per object of 11 stages); with w_pos: that weight on the close and release poses;
    # cap 0: no speed limits
    out = []
    for i, st in enumerate(p.stages):
        terms = []
        for t in st.terms:
            q = dict(t.params)
            if t.type == "limit" and not cap:
                continue
            if w_pos and t.type == "pose_to" and i % 11 in (2, 3, 8, 9):
                q["w_pos"] = w_pos
            terms.append(Term(t.type, t.args, q))
        out.append(Stage(terms, _T("timeout", t_s=round(st.until.params["t_s"] * k.get(i % 11, 1.0), 2))))
    return Program(out)


def _own_place(g: Goal, scene: Scene, gz: float, k: tuple, cap: float = 1.0, w_pos: float = 0.0, w_rot: float = 20.0,
               rest: float = 0.005, front: float | None = None, two: bool = False) -> list[Stage]:
    # pick (and place) with the close, the lift and the release held against the hand's own pose at the stage entry.
    # k: stage time factors; cap: factor on the speed limits (0: none); rest: height of the release above rest.
    # One descent stage: a tighter speed limit at a second one drops the hand several cm at the stage change, onto the
    # target. front: enter from the anchor's front face, this far above the release height (shelf_place); two: that
    # entry at height first, then down
    o, ez = g.subject, float(_ext(scene, g.subject)[2])
    go = gz + max(ez - 0.035, 0.0)
    W = {"w_pos": w_pos} if w_pos else {}
    op, sh = _T("gripper", "open"), _T("gripper", "close")

    def st(terms: list[Term], t_s: float, rot: float, speed: float = 0.0) -> None:
        lim = [_T("limit", "speed", value=round(speed * cap, 3))] if speed and cap else []
        out.append(_st(terms + lim + [_level(min(rot, w_rot))], _T("timeout", t_s=round(t_s * k[len(out)], 2))))

    def own(z: float = 0.0) -> Term:
        return _T("pose_to", "ee", "ee", z_offset_m=z, **W)

    def to(q: np.ndarray) -> Term:
        return _T("pose_to", "ee", g.anchor, **W, **_offs(np.asarray(q)))

    out: list[Stage] = []
    st([op, _T("pose_to", "ee", o, z_offset_m=go + 0.25)], 2.0, 30.0)
    st([op, _T("pose_to", "ee", o, z_offset_m=go + 0.08), _T("approach_axis", "ee", o, "-z", dist_m=go + 0.08)], 2.5, 100.0, 0.4)
    st([op, _T("pose_to", "ee", o, z_offset_m=go, **W), _T("approach_axis", "ee", o, "-z", dist_m=max(go, 0.0), w=5.0)],
       3.0, 100.0, 0.2)
    st([sh, own()], 0.8, 100.0)
    if g.kind != "place":
        st([sh, own(float((_pos(scene, g.anchor) + g.offset - _pos(scene, o))[2]))], 2.5, 100.0, 0.25)
        st([sh, own()], 2.5, 30.0)
        return out
    a, rise = _pos(scene, g.anchor), _pos(scene, g.anchor)[2] - go - _pos(scene, o)[2]
    if front is not None:
        A = _ext(scene, g.anchor)
        q = np.r_[-A[0] + 0.025, np.clip(-a[1], -A[1] + 0.12, A[1] - 0.12), A[2] + ez + rest + go]
        pre = np.r_[-A[0] - 0.08, q[1], q[2] + front]
        st([sh, own(pre[2] + rise)], 4.0, 100.0, 0.25)
        st([sh, to(pre)], 4.0, 30.0, 0.25)
        if two:
            st([sh, to(q + [0, 0, front])], 2.5, 30.0, 0.15)
            st([sh, to(q)], 1.5, 30.0, 0.1)
        else:
            st([sh, to(q)], 4.0, 30.0, 0.1)
        st([op, own()], 0.8, 30.0)
        st([op, to(pre)], 2.5, 30.0, 0.15)
        return out
    off, up = _rest_over(g, scene, go, rest)
    st([sh, own(up + rise)], 2.5, 100.0, 0.25)
    st([sh, to(np.r_[off[:2], up])], 3.0, 30.0, 0.25)
    st([sh, to(off + [0, 0, go])], 4.0, 100.0, 0.1)
    st([op, own()], 0.8, 100.0)
    st([op, own(0.15)], 1.5, 30.0, 0.25)
    return out


def _rest_over(g: Goal, scene: Scene, go: float, rest: float = 0.005) -> tuple[np.ndarray, float]:
    # the object's resting offset from the anchor (rest above the support's top, so it is let go, not pushed in), and
    # the ee travel height over the anchor that clears every fixture and object top on the way by 5 cm
    from spec2mpc.rubric.v2.predicates import quat_to_mat
    ez = float(_ext(scene, g.subject)[2])
    a, p0 = _pos(scene, g.anchor), _pos(scene, g.subject)
    off = np.asarray(g.offset, np.float64).copy()
    sup = _support(scene, a + off)
    if sup is not None:
        off[2] = _top(scene, sup) + ez + rest - a[2]
    # the highest fixture or object top within reach of the straight xy line from the object to the target
    pad = float(np.max(_ext(scene, g.subject)[:2])) + 0.04
    line = p0[:2] + np.linspace(0.0, 1.0, 21)[:, None] * ((a + off)[:2] - p0[:2])
    hi = max(p0[2], (a + off)[2])
    for e in scene.entities:
        if e.kind not in ("fixture", "object") or e.extent is None or e.id in ("floor", g.subject):
            continue
        R = quat_to_mat(np.asarray(e.pose[3:], np.float64)[None])[0]
        loc = (line - _pos(scene, e.id)[:2]) @ R[:2, :2]
        if np.any(np.all(np.abs(loc) <= _ext(scene, e.id)[:2] + pad, axis=1)):
            hi = max(hi, _top(scene, e.id) + ez)
    return off, max(hi + 0.05, p0[2] + 0.15) + go - a[2]


def _high_place(g: Goal, scene: Scene, gz: float) -> list[Stage]:
    # grasp at the object's centre height, rise vertically above every top on the way, travel level, come down
    # vertically to the resting height, open, retreat up; every pose after the grasp is against the goal's anchor
    go = gz + max(float(_ext(scene, g.subject)[2]) - 0.035, 0.0)
    off, up = _rest_over(g, scene, go)
    start = _pos(scene, g.subject) - _pos(scene, g.anchor)
    tgt = off + [0, 0, go]
    ee, slow, lv = "ee", _T("limit", "speed", value=0.25), _level()
    shut = _T("gripper", "close")
    return _grasp_stages(g.subject, scene, go)[:3] + [
        _st([shut, _T("pose_to", ee, g.anchor, **_offs(start, go)), _level(100.0)], _T("timeout", t_s=0.8)),
        _st([shut, _T("pose_to", ee, g.anchor, **_offs(start, go + 0.15)), slow, _level(100.0)], _T("timeout", t_s=2.0)),
        _st([shut, _T("pose_to", ee, g.anchor, **_offs(np.r_[start[:2], up])), slow, lv], _T("timeout", t_s=2.0)),
        _st([shut, _T("pose_to", ee, g.anchor, **_offs(np.r_[tgt[:2], up])), slow, lv], _T("timeout", t_s=3.0)),
        _st([shut, _T("pose_to", ee, g.anchor, **_offs(tgt, 0.03)), _T("limit", "speed", value=0.15), _level(100.0)],
            _T("timeout", t_s=2.5)),
        _st([shut, _T("pose_to", ee, g.anchor, **_offs(tgt)), _T("limit", "speed", value=0.05), _level(100.0)],
            _T("timeout", t_s=1.5)),
        _st([_T("gripper", "open"), _T("pose_to", ee, g.anchor, **_offs(tgt)), _level(100.0)], _T("timeout", t_s=0.8)),
        _st([_T("gripper", "open"), _T("pose_to", ee, g.anchor, **_offs(tgt, 0.15)), slow, lv],
            _T("timeout", t_s=1.5))]


def _soft(p: Program, w_rot: float = 10.0) -> Program:
    return Program([Stage([Term(t.type, t.args, {**t.params, "w_rot": min(t.params["w_rot"], w_rot)})
                           if t.type == "relative_pose" else t for t in st.terms], st.until) for st in p.stages])


def zero_program(horizon_s: float) -> Program:
    """The do-nothing reference: hold still for the whole episode."""
    return Program([Stage([], Term("timeout", [], {"t_s": float(horizon_s)}))])
