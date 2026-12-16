"""Success predicates over an episode trace (rubric side: hidden from executors).

Trace format (Episode.trace, produced by the v2 SimEnv; T = number of logged steps):
  t_s                  [T]     float, sim time of each step, s
  entity_pose/<id>     [T, 7]  float, xyz (m) + quaternion wxyz, world frame; every object, fixture,
                               and robot frame a test names (robot frames use RobotSpec.frames ids, e.g. "ee")
  entity_extent/<id>   [3]     float, box half-sizes in the entity frame, m (static); needed by on, inside,
                               and box regions
  entity_points/<id>   [N, 3]  float, world-frame polygon vertices of a region (static); in_region uses xy
  open_frac/<id>       [T]     float in [0, 1], opening fraction of an articulated entity (drawer, door, lid)
  settle_from_s        scalar  float, optional, sim time the program ended; the steps after it are the settle window
  contacts             [T]     list (or object ndarray) of per-step lists of (id_a, id_b) or (id_a, id_b, force_N)
                               tuples; ids are entity ids, robot links are "robot:<link>" ("robot" matches all)
  robot_base_height    [T]     float, base height above ground, m
  robot_base_pose      [T, 7]  float, optional, base pose; not_fallen uses it when max_tilt_rad is given
  min_clearance_m      [T]     float, optional, robot-to-scene minimum distance (graded "clearance"); for arm,
                               mobile_manipulator, rover2d the min over every clearance_m/<id>, held subjects included
  clearance_m/<id>     [T]     float, optional, arm, mobile_manipulator, rover2d: signed distance from the robot's
                               collidable geoms to entity <id> (supports and the floor not logged)
  energy_J             [T]     float, optional, cumulative actuator energy (graded "energy")
  <counter>            [T]     float, optional, cumulative event counters, e.g. solver_failures, floor_clips
                               (penalty "count")

Predicate dict format (TaskTest.predicates entries), flat:
  {"pred": <name>, "args": [<entity ids>], <param>: <value>, ...}
The nested form {"type": <name>, "args": [...], "params": {...}} is accepted too.

Each predicate maps a trace to a per-step bool array [T]. State predicates (on, inside, open_frac, upright,
at_pose, in_region, held, undisturbed, stopped) are judged at the last step. Invariants (not_fallen, no_contact, on_road, on_route) are cumulative:
step t is true only if the condition held at every step up to t. Event predicates (tipped, scrubbed, airborne, route_progress) are cumulative
the other way: step t is true once the event happened at some step up to t. set_down is a state predicate whose
step t also looks back at how the object arrived on its support. time_below(t_s) is true iff the other state
predicates became true and stayed true from a step whose time is below t_s (alone: the episode ended before t_s).
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

Pred = Callable[[dict, list[str], dict], np.ndarray]  # (trace, args, params) -> [T] bool

DEFAULT_TOL_M = 0.02
OPEN_HOLD_TOL = 0.02  # max open_frac change over the settle window


def normalize(d: dict) -> tuple[str, list[str], dict[str, Any]]:
    # accept {"pred"|"term"|"type": name, "args": [...], params flat or under "params"}
    name = d.get("pred", d.get("term", d.get("type")))
    if name is None:
        raise ValueError(f"no predicate name in {d!r}")
    params = dict(d["params"]) if "params" in d else {k: v for k, v in d.items()
                                                      if k not in ("pred", "term", "type", "args")}
    return str(name), list(d.get("args", [])), params


# ---- geometry helpers ----

def pose(tr: dict, id: str) -> np.ndarray:
    k = f"entity_pose/{id}"
    if k not in tr:
        raise KeyError(f"trace has no {k!r}")
    return np.asarray(tr[k], np.float64).reshape(-1, 7)  # [T, 7]


def extent(tr: dict, id: str) -> np.ndarray:
    k = f"entity_extent/{id}"
    if k not in tr:
        raise KeyError(f"trace has no {k!r}")
    return np.asarray(tr[k], np.float64).reshape(3)


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    # q: [..., 4] wxyz -> [..., 3, 3]
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def tilt_rad(q: np.ndarray) -> np.ndarray:
    # angle between the body z axis and world z; q: [T, 4] -> [T]
    return np.arccos(np.clip(quat_to_mat(q)[..., 2, 2], -1.0, 1.0))


def quat_angle(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    # rotation angle between orientations; [T, 4], [T, 4] or [4] -> [T]
    q1 = q1 / np.linalg.norm(q1, axis=-1, keepdims=True)
    q2 = q2 / np.linalg.norm(q2, axis=-1, keepdims=True)
    return 2 * np.arccos(np.clip(np.abs(np.sum(q1 * q2, axis=-1)), 0.0, 1.0))


def to_local(p: np.ndarray, frame: np.ndarray) -> np.ndarray:
    # world points p [T, 3] into frame poses [T, 7] -> [T, 3]
    R = quat_to_mat(frame[:, 3:])  # [T, 3, 3]
    return np.einsum("tji,tj->ti", R, p - frame[:, :3])


def half_height(q: np.ndarray, ext: np.ndarray) -> np.ndarray:
    # world-z half-extent of a box with half-sizes ext [3] at orientation q [T, 4] -> [T]
    return np.abs(quat_to_mat(q)[:, 2, :]) @ ext


def steps(tr: dict) -> int:
    return len(tr["t_s"])


def contacts(tr: dict) -> list[list[tuple]]:
    return [list(c) for c in tr["contacts"]]


def match(cid: str, id: str) -> bool:
    # "robot" matches "robot:<link>"; ids otherwise match exactly
    return cid == id or cid.startswith(id + ":")


def touching(tr: dict, a: str, b: str) -> np.ndarray:
    # [T] bool: any contact between a and b at each step
    return np.array([any((match(c[0], a) and match(c[1], b)) or (match(c[0], b) and match(c[1], a))
                         for c in cs) for cs in contacts(tr)], bool)


def _always(x: np.ndarray) -> np.ndarray:
    # cumulative "held at every step so far"
    return np.logical_and.accumulate(x)


# ---- predicates ----

def on(tr: dict, args: list[str], p: dict) -> np.ndarray:
    a, b = args
    pa, pb, ea, eb = pose(tr, a), pose(tr, b), extent(tr, a), extent(tr, b)
    loc = to_local(pa[:, :3], pb)
    in_xy = (np.abs(loc[:, 0]) <= eb[0]) & (np.abs(loc[:, 1]) <= eb[1])
    gap = (pa[:, 2] - half_height(pa[:, 3:], ea)) - (pb[:, 2] + half_height(pb[:, 3:], eb))
    return in_xy & (np.abs(gap) <= float(p.get("tol_m", DEFAULT_TOL_M)))


def inside(tr: dict, args: list[str], p: dict) -> np.ndarray:
    a, b = args
    loc = to_local(pose(tr, a)[:, :3], pose(tr, b))
    return np.all(np.abs(loc) <= extent(tr, b) + float(p.get("tol_m", 0.0)), axis=1)


def open_frac(tr: dict, args: list[str], p: dict) -> np.ndarray:
    (a,) = args
    k = f"open_frac/{a}"
    if k not in tr:
        raise KeyError(f"trace has no {k!r}")
    f = np.asarray(tr[k], np.float64)
    ok = f >= float(p["min"])
    # the last step also needs the opening held over the settle window, so a drawer still coasting or rebounding
    # after the program ends fails; a flick that ends stably open passes (T29)
    if "settle_from_s" in tr:
        w = f[np.asarray(tr["t_s"], np.float64) >= float(tr["settle_from_s"]) - 1e-9]
        ok[-1] &= float(w.max() - w.min()) <= float(p.get("hold_tol", OPEN_HOLD_TOL))
    return ok


def upright(tr: dict, args: list[str], p: dict) -> np.ndarray:
    (a,) = args
    return tilt_rad(pose(tr, a)[:, 3:]) <= float(p["tol_rad"])


def at_pose(tr: dict, args: list[str], p: dict) -> np.ndarray:
    # target from params "pose" ([3] or [7]) or from a second entity id
    pa = pose(tr, args[0])
    tgt = pose(tr, args[1]) if len(args) > 1 else np.asarray(p["pose"], np.float64)
    tgt = np.broadcast_to(tgt, (len(pa), tgt.shape[-1]))
    ok = np.linalg.norm(pa[:, :3] - tgt[:, :3], axis=1) <= float(p.get("tol_m", DEFAULT_TOL_M))
    if "tol_rad" in p and tgt.shape[-1] == 7:
        ok &= quat_angle(pa[:, 3:], tgt[:, 3:]) <= float(p["tol_rad"])
    return ok


def _in_polygon(xy: np.ndarray, poly: np.ndarray) -> np.ndarray:
    # even-odd ray casting; xy [T, 2], poly [N, 2] -> [T]
    x, y = xy[:, 0:1], xy[:, 1:2]
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    crosses = ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / np.where(y1 == y0, 1e-12, y1 - y0) + x0)
    return np.sum(crosses, axis=1) % 2 == 1


def supported(tr: dict, a: str) -> np.ndarray:
    # [T] bool: a touches something other than the robot (it rests on a support, it is not only grasped)
    return np.array([any((match(c[0], a) and not match(c[1], "robot")) or (match(c[1], a) and not match(c[0], "robot"))
                     for c in cs) for cs in contacts(tr)], bool)


def in_region(tr: dict, args: list[str], p: dict) -> np.ndarray:
    # region: polygon in entity_points/<r> (xy only), else an oriented box from pose + extent. rest (objects put
    # down in a region): the object must also be supported, so a lifted or still-grasped object does not count
    a, r = args
    pa = pose(tr, a)[:, :3]
    if f"entity_points/{r}" in tr:
        out = _in_polygon(pa[:, :2], np.asarray(tr[f"entity_points/{r}"], np.float64)[:, :2])
    else:
        out = inside(tr, [a, r], p)
    return out & supported(tr, a) if p.get("rest") else out


def stopped(tr: dict, args: list[str], p: dict) -> np.ndarray:
    # a (a robot base that must end in a region, Task 20c) is at rest: its net displacement over the last
    # window_s s (default 0.5) divided by that time is at most max_mps, so passing through the region at speed
    # does not count. Displacement, not path length, so stepping or swaying in place counts as at rest.
    # hold_s (stand cards, Task 21) replaces window_s and also requires a full window: the episode has lasted hold_s
    t, pa = np.asarray(tr["t_s"], np.float64), pose(tr, args[0])[:, :3]
    w = float(p.get("hold_s", p.get("window_s", 0.5)))
    i = np.searchsorted(t, t - w, side="left")  # [T] first step of each window
    dt = t - t[i]
    v = np.divide(np.linalg.norm(pa - pa[i], axis=1), dt, out=np.zeros_like(dt), where=dt > 0)  # [T] m/s
    out = v <= float(p["max_mps"])
    return out & (t - t[0] >= w - 1e-9) if "hold_s" in p else out


def speed_below(tr: dict, args: list[str], p: dict) -> np.ndarray:
    # invariant: a's speed (net displacement over window_s, as in stopped) stayed at most max_mps at every step so far
    return _always(stopped(tr, args, p))


def kept_upright(tr: dict, args: list[str], p: dict) -> np.ndarray:
    # invariant: a's tilt stayed at most tol_rad at every step so far
    return _always(upright(tr, args, p))


def kept_on(tr: dict, args: list[str], p: dict) -> np.ndarray:
    # invariant: a's bottom stayed within tol_m of support b's top (heights as in on) at every step so far
    a, b = args
    pa, pb = pose(tr, a), pose(tr, b)
    gap = (pa[:, 2] - half_height(pa[:, 3:], extent(tr, a))) - (pb[:, 2] + half_height(pb[:, 3:], extent(tr, b)))
    return _always(np.abs(gap) <= float(p["tol_m"]))


def _in_xy(tr: dict, a: str, r: str) -> np.ndarray:
    # [T] bool: a's xy inside region r (polygon, else the box footprint)
    pa = pose(tr, a)[:, :3]
    if f"entity_points/{r}" in tr:
        return _in_polygon(pa[:, :2], np.asarray(tr[f"entity_points/{r}"], np.float64)[:, :2])
    return np.all(np.abs(to_local(pa, pose(tr, r))[:, :2]) <= extent(tr, r)[:2], axis=1)


def on_road(tr: dict, args: list[str], p: dict) -> np.ndarray:
    # invariant: a's xy stayed inside the drivable area at every step so far; poly: [[x, y], ...] world-frame
    # outline of the area bounded by r (e.g. the road between its curbs), else region r itself
    a, r = args
    if "poly" in p:
        return _always(_in_polygon(pose(tr, a)[:, :2], np.asarray(p["poly"], np.float64)[:, :2]))
    return _always(_in_xy(tr, a, r))


def _seg_dist(xy: np.ndarray, pts: np.ndarray) -> np.ndarray:
    # [T, 2] points, [M, 2] polyline -> [T] distance from each point to the nearest polyline segment
    a, ab = pts[:-1], np.diff(pts, axis=0)  # [M-1, 2]
    u = np.clip(np.einsum("tmk,mk->tm", xy[:, None] - a, ab) / np.maximum((ab * ab).sum(1), 1e-12), 0.0, 1.0)
    return np.linalg.norm(xy[:, None] - (a + u[..., None] * ab), axis=-1).min(1)


def on_route(tr: dict, args: list[str], p: dict) -> np.ndarray:
    # invariant: a's xy stayed within tol_m of the route polyline at every step so far; path: [[x, y], ...]
    # world-frame route points of path entity r
    a, _r = args
    return _always(_seg_dist(pose(tr, a)[:, :2], np.asarray(p["path"], np.float64)[:, :2]) <= float(p["tol_m"]))


def route_progress(tr: dict, args: list[str], p: dict) -> np.ndarray:
    # event: a's xy has come within tol_m of every route point (path, as in on_route), in route order
    a, _r = args
    xy, pts, tol = pose(tr, a)[:, :2], np.asarray(p["path"], np.float64)[:, :2], float(p["tol_m"])
    out, k = np.zeros(len(xy), bool), 0  # k: next route point to reach
    for i in range(len(xy)):
        while k < len(pts) and np.linalg.norm(xy[i] - pts[k]) <= tol:
            k += 1
        out[i] = k == len(pts)
    return out


def not_fallen(tr: dict, args: list[str], p: dict) -> np.ndarray:
    h = np.asarray(tr["robot_base_height"], np.float64)
    ok = h >= float(p.get("min_height_m", 0.7 * h[0]))
    if "max_tilt_rad" in p:
        ok &= tilt_rad(np.asarray(tr["robot_base_pose"], np.float64)[:, 3:]) <= float(p["max_tilt_rad"])
    return _always(ok)


def time_below(tr: dict, args: list[str], p: dict) -> np.ndarray:
    # standalone meaning: the clock is still below t_s; evaluate() replaces it with completion time
    return np.asarray(tr["t_s"], np.float64) < float(p["t_s"])


def no_contact(tr: dict, args: list[str], p: dict) -> np.ndarray:
    a, b = args
    return _always(~touching(tr, a, b))


def held(tr: dict, args: list[str], p: dict) -> np.ndarray:
    # touched by the robot and by nothing else (lifted off every support)
    (a,) = args
    out = np.zeros(steps(tr), bool)
    for t, cs in enumerate(contacts(tr)):
        others = [c[1] if match(c[0], a) else c[0] for c in cs if match(c[0], a) or match(c[1], a)]
        out[t] = bool(others) and all(match(o, "robot") for o in others)
    return out


def undisturbed(tr: dict, args: list[str], p: dict) -> np.ndarray:
    # every named (non-target) object stays within tol_m of its start: knocked over, pushed away, or fallen off
    # its support all move it further
    out = np.ones(steps(tr), bool)
    for a in args:
        pa = pose(tr, a)[:, :3]
        out &= np.linalg.norm(pa - pa[0], axis=1) <= float(p["tol_m"])
    return out


def set_down(tr: dict, args: list[str], p: dict) -> np.ndarray:
    # obj touches support and arrived gently: from the last step up to the one this contact began at which obj
    # touched anything else (the gripper letting go; else the start), obj fell at most max_drop_m, and from then
    # through the arrival step it moved down at most max_impact_mps. Bounces keep the drop measured from release.
    a, b = args
    z, t = pose(tr, a)[:, 2], np.asarray(tr["t_s"], np.float64)
    on_b = touching(tr, a, b)
    other = np.array([any((match(c[0], a) and not match(c[1], b)) or (match(c[1], a) and not match(c[0], b))
                          for c in cs) for cs in contacts(tr)], bool)
    v = np.r_[0.0, -np.diff(z) / np.maximum(np.diff(t), 1e-9)]  # [T] downward speed
    out = np.zeros(len(z), bool)
    j, ok = 0, False  # j: last step so far touching something other than the support
    for k in range(len(z)):
        if other[k]:
            j = k
        if on_b[k] and (k == 0 or not on_b[k - 1]):  # a contact run begins: judge its arrival
            ok = float(np.max(z[j:k + 1]) - z[k]) <= float(p["max_drop_m"]) and \
                float(np.max(v[min(j + 1, k):k + 1])) <= float(p["max_impact_mps"])
        out[k] = on_b[k] and ok
    return out


def tipped(tr: dict, args: list[str], p: dict) -> np.ndarray:
    # event: the container a was tilted past min_tilt_rad while its centre was within tol_m (xy) of target b
    a, b = args
    pa, pb = pose(tr, a), pose(tr, b)
    ok = (tilt_rad(pa[:, 3:]) >= float(p["min_tilt_rad"])) & \
        (np.linalg.norm(pa[:, :2] - pb[:, :2], axis=1) <= float(p["tol_m"]))
    return np.logical_or.accumulate(ok)


def scrubbed(tr: dict, args: list[str], p: dict) -> np.ndarray:
    # event: a has moved at least min_path_m (xy path length) inside region r while touching support s
    a, r, sup = args
    ok = _in_xy(tr, a, r) & touching(tr, a, sup)
    d = np.r_[0.0, np.linalg.norm(np.diff(pose(tr, a)[:, :2], axis=0), axis=1)]  # [T]
    return np.cumsum(np.where(ok & np.r_[False, ok[:-1]], d, 0.0)) >= float(p["min_path_m"])


def airborne(tr: dict, args: list[str], p: dict) -> np.ndarray:
    # event: after first touching b (the floor), a touched nothing of b for at least min_s continuous seconds
    a, b = args
    t, down = np.asarray(tr["t_s"], np.float64), touching(tr, a, b)
    out = np.zeros(len(t), bool)
    seen, t0 = False, None  # t0: start time of the current airborne run
    for k in range(len(t)):
        seen = seen or bool(down[k])
        t0 = None if down[k] or not seen else (t[k] if t0 is None else t0)
        out[k] = t0 is not None and t[k] - t0 >= float(p["min_s"])
    return np.logical_or.accumulate(out)


PREDICATES: dict[str, Pred] = {
    "on": on, "inside": inside, "open_frac": open_frac, "upright": upright, "at_pose": at_pose,
    "in_region": in_region, "not_fallen": not_fallen, "time_below": time_below, "no_contact": no_contact,
    "held": held, "undisturbed": undisturbed, "set_down": set_down, "tipped": tipped, "scrubbed": scrubbed,
    "on_road": on_road, "airborne": airborne, "stopped": stopped, "speed_below": speed_below,
    "kept_upright": kept_upright, "kept_on": kept_on, "on_route": on_route, "route_progress": route_progress,
}
INVARIANTS = {"not_fallen", "no_contact", "on_road", "speed_below", "kept_upright", "kept_on", "on_route"}


def run(d: dict, tr: dict) -> np.ndarray:
    name, args, params = normalize(d)
    if name not in PREDICATES:
        raise ValueError(f"unknown predicate {name!r}")
    return np.asarray(PREDICATES[name](tr, args, params), bool)  # [T]


def completion_index(predicates: list[dict], tr: dict) -> int | None:
    # first step from which every state predicate holds through the end; None if they fail at the end
    st = [run(d, tr) for d in predicates if normalize(d)[0] not in INVARIANTS | {"time_below"}]
    if not st:
        return steps(tr) - 1
    allv = np.logical_and.reduce(st)
    if not allv[-1]:
        return None
    bad = np.flatnonzero(~allv)
    return int(bad[-1] + 1) if len(bad) else 0


def evaluate(predicates: list[dict], tr: dict) -> list[bool]:
    """End-of-episode truth value of each predicate, in order."""
    out: list[bool] = []
    done: Any = ...
    for d in predicates:
        name, _, params = normalize(d)
        if name == "time_below" and len(predicates) > 1:
            if done is ...:
                done = completion_index(predicates, tr)
            out.append(done is not None and float(tr["t_s"][done]) < float(params["t_s"]))
        else:
            out.append(bool(run(d, tr)[-1]))
    return out
