import numpy as np
import pytest

from spec2mpc.core import TaskTest
from spec2mpc.rubric.v2 import GRADED, PENALTIES, PREDICATES, evaluate, score

T = 11
Q_UP = [1.0, 0.0, 0.0, 0.0]
Q_TIP = [np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0]  # 90 deg about x


def _pose(xyz, q=Q_UP) -> np.ndarray:
    return np.tile(np.array([*xyz, *q], np.float64), (T, 1))  # [T, 7]


def _move(a, b, q=Q_UP) -> np.ndarray:
    # linear motion from a to b over T steps, [T, 7]
    p = np.linspace(np.array(a, float), np.array(b, float), T)
    return np.concatenate([p, np.tile(np.array(q, float), (T, 1))], axis=1)


def _trace(**kw) -> dict:
    tr = {"t_s": np.linspace(0.0, 5.0, T), "contacts": [[] for _ in range(T)]}
    tr.update(kw)
    return tr


def _end(pred: dict, tr: dict) -> bool:
    return evaluate([pred], tr)[0]


def P(name, *args, **params) -> dict:
    return {"pred": name, "args": list(args), **params}


# a 0.1 m cube mug and a 0.6 x 0.4 x 0.02 m plate top at z=0.02
TABLE = {"entity_pose/plate": _pose([0.0, 0.0, 0.0]), "entity_extent/plate": np.array([0.3, 0.2, 0.02]),
         "entity_extent/mug": np.array([0.05, 0.05, 0.05])}


def test_vocab_exact():
    assert set(PREDICATES) == {"on", "inside", "open_frac", "upright", "at_pose", "in_region", "not_fallen",
                               "time_below", "no_contact", "held", "undisturbed", "set_down", "tipped", "scrubbed",
                               "on_road", "airborne", "stopped", "speed_below", "kept_upright",
                               "kept_on", "on_route", "route_progress"}


def test_on():
    tr = _trace(**TABLE, **{"entity_pose/mug": _move([0.5, 0, 0.3], [0.1, 0.05, 0.07])})
    assert _end(P("on", "mug", "plate"), tr)
    tr["entity_pose/mug"] = _move([0.1, 0.05, 0.07], [0.5, 0, 0.07])  # slid off the footprint
    assert not _end(P("on", "mug", "plate"), tr)
    tr["entity_pose/mug"] = _pose([0.1, 0.05, 0.2])  # floating above
    assert not _end(P("on", "mug", "plate"), tr)


def test_inside():
    tr = _trace(**{"entity_pose/drawer": _pose([1, 0, 0.5]), "entity_extent/drawer": np.array([0.2, 0.2, 0.1]),
                   "entity_pose/mug": _pose([1.1, -0.1, 0.45])})
    assert _end(P("inside", "mug", "drawer"), tr)
    tr["entity_pose/mug"] = _pose([1.1, -0.1, 0.7])
    assert not _end(P("inside", "mug", "drawer"), tr)


def test_inside_rotated_container():
    # container yawed 90 deg: its long x half-extent now lies along world y
    qz = [np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)]
    tr = _trace(**{"entity_pose/bin": _pose([0, 0, 0], qz), "entity_extent/bin": np.array([0.5, 0.1, 0.1]),
                   "entity_pose/mug": _pose([0.0, 0.4, 0.0])})
    assert _end(P("inside", "mug", "bin"), tr)
    tr["entity_pose/mug"] = _pose([0.4, 0.0, 0.0])
    assert not _end(P("inside", "mug", "bin"), tr)


def test_open_frac():
    tr = _trace(**{"open_frac/drawer": np.linspace(0, 0.8, T)})
    assert _end(P("open_frac", "drawer", min=0.7), tr)
    assert not _end(P("open_frac", "drawer", min=0.9), tr)


def test_open_frac_held_over_settle_window():
    # a flick released at 0.5 that coasts to 0.9 and stays there passes; a drawer that rebounds (or still moves
    # more than hold_tol) over the settle window (t >= settle_from_s) fails even if it ends above min (T29)
    frac = np.r_[np.linspace(0, 0.5, 5), 0.7, np.full(T - 6, 0.9)]
    flick = [[("robot:finger", "drawer_handle")] if k < 5 else [] for k in range(T)]
    of = P("open_frac", "drawer", min=0.8)
    assert _end(of, _trace(**{"open_frac/drawer": frac}, contacts=flick, settle_from_s=4.0))
    rebound = np.r_[np.linspace(0, 1.0, T - 2), 0.92, 0.85]
    assert not _end(of, _trace(**{"open_frac/drawer": rebound}, contacts=flick, settle_from_s=4.0))
    assert _end(of, _trace(**{"open_frac/drawer": rebound}, contacts=flick))  # no settle window: the end only
    small = np.r_[np.linspace(0, 1.0, T - 2), 0.99, 0.985]
    assert _end(of, _trace(**{"open_frac/drawer": small}, contacts=flick, settle_from_s=4.0))


def test_upright():
    tr = _trace(**{"entity_pose/mug": _pose([0, 0, 0])})
    assert _end(P("upright", "mug", tol_rad=0.1), tr)
    tr["entity_pose/mug"] = _pose([0, 0, 0], Q_TIP)
    assert not _end(P("upright", "mug", tol_rad=0.1), tr)


def test_at_pose_param_and_entity():
    tr = _trace(**{"entity_pose/ee": _move([0, 0, 0], [0.5, 0.0, 0.3]), "entity_pose/goal": _pose([0.51, 0, 0.3])})
    assert _end(P("at_pose", "ee", pose=[0.5, 0, 0.3, 1, 0, 0, 0], tol_m=0.02, tol_rad=0.1), tr)
    assert _end(P("at_pose", "ee", "goal", tol_m=0.02), tr)
    assert not _end(P("at_pose", "ee", "goal", tol_m=0.005), tr)
    assert not _end(P("at_pose", "ee", pose=[0.5, 0, 0.3, *Q_TIP], tol_m=0.02, tol_rad=0.1), tr)
    assert _end(P("at_pose", "ee", pose=[0.5, 0, 0.3], tol_m=0.02), tr)  # position only


def test_in_region_box_and_polygon():
    tr = _trace(**{"entity_pose/base": _move([0, 0, 0.3], [2.0, 1.0, 0.3]),
                   "entity_pose/dock": _pose([2.0, 1.0, 0.0]), "entity_extent/dock": np.array([0.3, 0.3, 1.0]),
                   "entity_points/zone": np.array([[1.5, 0.5, 0], [2.5, 0.5, 0], [2.5, 1.5, 0], [1.5, 1.5, 0]])})
    assert _end(P("in_region", "base", "dock"), tr)
    assert _end(P("in_region", "base", "zone"), tr)
    tr["entity_pose/base"] = _pose([0, 0, 0.3])
    assert not _end(P("in_region", "base", "dock"), tr)
    assert not _end(P("in_region", "base", "zone"), tr)


def test_not_fallen():
    h = np.full(T, 0.3)
    tr = _trace(robot_base_height=h)
    assert _end(P("not_fallen", "robot", min_height_m=0.2), tr)
    assert _end(P("not_fallen", "robot"), tr)  # default: 0.7 of the initial height
    h2 = h.copy()
    h2[4] = 0.05  # fell then got up: still a failure
    tr["robot_base_height"] = h2
    assert not _end(P("not_fallen", "robot", min_height_m=0.2), tr)
    tr = _trace(robot_base_height=h, robot_base_pose=_pose([0, 0, 0.3], Q_TIP))
    assert not _end(P("not_fallen", "robot", min_height_m=0.2, max_tilt_rad=0.8), tr)


def test_not_fallen_default_catches_lying_robot():
    # Task 27: Spot lying across platforms with its base at 0.53 of its start height used to pass the 0.5 default
    h = np.full(T, 0.46)
    h[T // 2:] = 0.246
    assert not _end(P("not_fallen", "robot"), _trace(robot_base_height=h))
    h[T // 2:] = 0.83 * 0.46  # lowest standing ratio among accepted legged replays
    assert _end(P("not_fallen", "robot"), _trace(robot_base_height=h))


def test_time_below_uses_completion_time():
    # mug reaches the plate at step 5 (t=2.5 s) and stays; the episode runs to 5 s
    p = np.concatenate([_move([0.5, 0, 0.3], [0.1, 0, 0.07])[::2], _pose([0.1, 0, 0.07])[:5]])
    tr = _trace(**TABLE, **{"entity_pose/mug": p})
    preds = [P("on", "mug", "plate"), P("time_below", t_s=3.5)]
    assert evaluate(preds, tr) == [True, True]
    preds[1] = P("time_below", t_s=2.5)
    assert evaluate(preds, tr) == [True, False]
    # never completes: time_below fails
    tr["entity_pose/mug"] = _pose([0.5, 0, 0.3])
    assert evaluate([P("on", "mug", "plate"), P("time_below", t_s=100.0)], tr) == [False, False]
    # alone: true iff the episode ended before t
    assert _end(P("time_below", t_s=6.0), tr) and not _end(P("time_below", t_s=4.0), tr)


def test_no_contact():
    c = [[] for _ in range(T)]
    tr = _trace(contacts=c)
    assert _end(P("no_contact", "robot", "vase"), tr)
    c[3] = [("robot:link7", "vase", 4.0)]
    assert not _end(P("no_contact", "robot", "vase"), tr)  # prefix match on robot parts
    assert _end(P("no_contact", "robot", "mug"), tr)
    tr["contacts"] = np.array([[("vase", "robot:hand")] if i == 2 else [] for i in range(T)], dtype=object)
    assert not _end(P("no_contact", "vase", "robot"), tr)  # either order, object array


def test_held():
    c = [[("mug", "plate")] for _ in range(T)]
    c[-1] = [("robot:left_finger", "mug", 10.0), ("mug", "robot:right_finger", 10.0)]
    tr = _trace(contacts=c)
    assert _end(P("held", "mug"), tr)
    c[-1] = c[-1] + [("mug", "plate")]  # still resting on the plate
    assert not _end(P("held", "mug"), tr)
    c[-1] = [("mug", "plate")]
    assert not _end(P("held", "mug"), tr)


def test_undisturbed():
    # still or jiggling within tol: true; pushed 0.1 m or fallen 0.2 m off the table: false; one bad object fails all
    still, shake = _pose([0.3, 0.0, 0.25]), _move([0.3, 0.0, 0.25], [0.32, 0.0, 0.25])
    pushed, fallen = _move([0.3, 0.0, 0.25], [0.4, 0.0, 0.25]), _move([0.3, 0.0, 0.25], [0.3, 0.0, 0.05])
    tr = _trace(**{"entity_pose/a": still, "entity_pose/b": shake, "entity_pose/c": pushed,
                   "entity_pose/d": fallen})
    assert _end(P("undisturbed", "a", "b", tol_m=0.05), tr)
    assert not _end(P("undisturbed", "c", tol_m=0.05), tr)
    assert not _end(P("undisturbed", "d", tol_m=0.05), tr)
    assert not _end(P("undisturbed", "a", "c", tol_m=0.05), tr)
    assert _end(P("undisturbed", "c", tol_m=0.2), tr)
    with pytest.raises(KeyError):
        _end(P("undisturbed", "a"), tr)  # the tolerance comes from the card (configs/v2/goals.yaml)


def _z_path(zs) -> np.ndarray:
    # the mug at x = y = 0.1 with these centre heights, [T, 7]
    return np.array([[0.1, 0.05, z, *Q_UP] for z in zs], np.float64)


def test_set_down():
    # rest z = 0.07 on the plate. Lowered while gripped, then released: true. Released 0.1 m above and dropped
    # (with a bounce): false. Slammed down while still gripped (one 0.05 m step in 0.5 s = 0.1 m/s): speed test
    sd = P("set_down", "mug", "plate", max_drop_m=0.03, max_impact_mps=0.77)
    grip = [("robot:finger", "mug")]
    zs = [0.3, 0.25, 0.2, 0.15, 0.1, 0.08, 0.07, 0.07, 0.07, 0.07, 0.07]
    c = [grip] * 6 + [grip + [("mug", "plate")]] * 2 + [[("mug", "plate")]] * 3
    tr = _trace(**TABLE, **{"entity_pose/mug": _z_path(zs)}, contacts=c)
    assert _end(sd, tr) and _end(P("on", "mug", "plate"), tr)
    drop = [0.3, 0.2, 0.17, 0.12, 0.07, 0.09, 0.07, 0.07, 0.07, 0.07, 0.07]
    c = [grip] * 3 + [[]] * 1 + [[("mug", "plate")]] + [[]] + [[("mug", "plate")]] * 5
    tr = _trace(**TABLE, **{"entity_pose/mug": _z_path(drop)}, contacts=c)
    assert _end(P("on", "mug", "plate"), tr) and not _end(sd, tr)
    assert _end({**sd, "max_drop_m": 0.2, "max_impact_mps": 1.0}, tr)  # thresholds come from the card
    slam = [0.3, 0.25, 0.2, 0.15, 0.12, 0.07, 0.07, 0.07, 0.07, 0.07, 0.07]
    c = [grip] * 5 + [grip + [("mug", "plate")]] * 2 + [[("mug", "plate")]] * 4
    tr = _trace(**TABLE, **{"entity_pose/mug": _z_path(slam)}, contacts=c)
    assert _end(sd, tr) and not _end({**sd, "max_impact_mps": 0.05}, tr)
    c = [grip] * 6 + [grip + [("mug", "plate")]] * 2 + [grip] * 3  # lifted off again at the end
    tr = _trace(**TABLE, **{"entity_pose/mug": _z_path(zs)}, contacts=c)
    assert not _end(sd, tr)


def test_in_region_rest():
    # an object over the region counts only if it rests there (supported, not only grasped); base frames and
    # region tests without rest are unchanged
    pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float64)
    lifted = _pose([0.5, 0.5, 0.54])
    c = [[("robot:left_finger", "mug"), ("mug", "robot:right_finger")]] * T
    tr = _trace(**{"entity_pose/mug": lifted, "entity_points/zone": pts, "entity_pose/base": lifted}, contacts=c)
    assert _end(P("in_region", "mug", "zone"), tr)
    assert not _end(P("in_region", "mug", "zone", rest=True), tr)
    assert _end(P("in_region", "base", "zone"), tr)
    tr["contacts"] = [[("mug", "table_0")]] * T
    assert _end(P("in_region", "mug", "zone", rest=True), tr)
    tr["contacts"] = [c[0] + [("table_0", "mug")]] * T  # pushed in and still touched by the hand
    assert _end(P("in_region", "mug", "zone", rest=True), tr)


def test_tipped():
    # tilted past min_tilt_rad over the target at some step: true even if it ends upright; tilted elsewhere: false
    q = [Q_UP] * 4 + [Q_TIP] * 3 + [Q_UP] * 4
    over = np.array([[0.02, 0.0, 0.2, *qq] for qq in q])
    tr = _trace(**{"entity_pose/mug": over, "entity_pose/bowl": _pose([0.0, 0.0, 0.05])})
    tp = P("tipped", "mug", "bowl", min_tilt_rad=1.0, tol_m=0.08)
    assert _end(tp, tr)
    assert not _end({**tp, "min_tilt_rad": 1.7}, tr)
    tr["entity_pose/mug"] = over + np.r_[0.3, 0, 0, 0, 0, 0, 0]
    assert not _end(tp, tr)
    tr["entity_pose/mug"] = _pose([0.02, 0.0, 0.2], Q_UP)  # held over the bowl, never tipped
    assert not _end(tp, tr)


def test_scrubbed():
    # path inside the spill while touching the counter: 10 strokes of 0.08 m = 0.8 m
    xs = [0.04 * (-1) ** k for k in range(T)]
    path = np.array([[x, 0.0, 0.03, *Q_UP] for x in xs])
    spill = {"entity_pose/spill": _pose([0.0, 0.0, 0.01]), "entity_extent/spill": np.array([0.06, 0.06, 0.01])}
    tr = _trace(**spill, **{"entity_pose/sponge": path}, contacts=[[("sponge", "counter")]] * T)
    sc = P("scrubbed", "sponge", "spill", "counter", min_path_m=0.3)
    assert _end(sc, tr)
    assert not _end({**sc, "min_path_m": 1.0}, tr)
    tr["contacts"] = [[]] * T  # wiping the air
    assert not _end(sc, tr)
    tr["contacts"] = [[("sponge", "counter")]] * T
    tr["entity_pose/sponge"] = path + np.r_[0.3, 0, 0, 0, 0, 0, 0]  # scrubbing beside the spill
    assert not _end(sc, tr)
    one = _trace(**spill, **{"entity_pose/sponge": _move([-0.06, 0, 0.03], [0.06, 0, 0.03])},
                 contacts=[[("sponge", "counter")]] * T)
    assert not _end(sc, one)  # one 0.12 m sweep


def test_on_road():
    road = [[0, -1], [10, -1], [10, 1], [0, 1]]
    tr = _trace(**{"entity_pose/base": _move([1, 0, 0], [9, 0.5, 0])})
    assert _end(P("on_road", "base", "curb", poly=road), tr)
    tr["entity_pose/base"] = _move([1, 0, 0], [13, 0, 0])  # past the road end
    assert not _end(P("on_road", "base", "curb", poly=road), tr)
    tr["entity_pose/base"] = np.r_[_move([1, 0, 0], [9, 3, 0])[:6], _move([9, 0, 0], [5, 0, 0])[6:]]  # off, back on
    assert not _end(P("on_road", "base", "curb", poly=road), tr)  # cumulative
    tr.update({"entity_points/lot": np.array([[0, -1, 0], [10, -1, 0], [10, 4, 0], [0, 4, 0.0]])})
    assert _end(P("on_road", "base", "lot"), tr)  # no poly: the region's own polygon


def test_airborne():
    # floor contact at steps 0-3, none at 4-7 (2 s), contact again from 8
    c = [[("floor", "robot:foot")] if k < 4 or k >= 8 else [] for k in range(T)]
    ab = P("airborne", "robot", "floor", min_s=1.0)
    assert _end(ab, _trace(contacts=c))  # event: still true after landing
    assert not _end({**ab, "min_s": 2.0}, _trace(contacts=c))  # the run spans 1.5 s between logged steps
    assert not _end(ab, _trace(contacts=[[]] * T))  # never touched the floor: dropped in, not a hop
    assert not _end(ab, _trace(contacts=[[("floor", "robot:foot")] if k % 2 else [] for k in range(T)]))


def test_stopped():
    # t_s steps of 0.5 s: a base still moving at 0.4 m/s at the end is not at rest at 0.1 m/s; one that stops
    # in the last window is; swaying 2 cm back and forth in place counts as at rest
    st = P("stopped", "base", max_mps=0.1, window_s=0.5)
    assert not _end(st, _trace(**{"entity_pose/base": _move([0, 0, 0.3], [2.0, 0, 0.3])}))
    p = _move([0, 0, 0.3], [2.0, 0, 0.3])
    p[-2:] = p[-3]  # arrives at step 8, still for the last 1 s
    assert _end(st, _trace(**{"entity_pose/base": p}))
    assert not _end({**st, "max_mps": 0.1, "window_s": 1.5}, _trace(**{"entity_pose/base": p}))
    sway = _pose([1.0, 0, 0.3])
    sway[1::2, 0] += 0.02
    assert _end(st, _trace(**{"entity_pose/base": sway}))
    # with in_region, completion (time_below) waits for the stop
    tr = _trace(**{"entity_pose/base": p, "entity_points/zone": np.array([[1.5, -1, 0], [2.5, -1, 0], [2.5, 1, 0],
                                                                          [1.5, 1, 0]], np.float64)})
    assert evaluate([P("in_region", "base", "zone"), P("time_below", t_s=4.25)], tr) == [True, True]
    assert evaluate([P("in_region", "base", "zone"), st, P("time_below", t_s=4.25)], tr) == [True, True, False]


def test_speed_below_and_kept_upright():
    # Task 25 invariants: a handle moved at 0.4 m/s (steps of 0.5 s) passes a 0.5 m/s bound and fails 0.3 m/s; one
    # jerk of 0.3 m in one step fails 0.3 m/s for good although the handle ends at rest. A box tipped at one step
    # and set back upright fails kept_upright but passes upright (end state)
    sb = P("speed_below", "handle", max_mps=0.5, window_s=0.5)
    slow = _trace(**{"entity_pose/handle": _move([0, 0, 0.3], [2.0, 0, 0.3])})
    assert _end(sb, slow) and not _end({**sb, "max_mps": 0.3}, slow)
    p = _pose([0.5, 0, 0.3])
    p[4:, 0] += 0.3
    assert not _end({**sb, "max_mps": 0.3}, _trace(**{"entity_pose/handle": p}))
    box = _pose([0.5, 0, 0.3])
    box[5, 3:] = Q_TIP
    assert _end(P("upright", "box", tol_rad=0.3), _trace(**{"entity_pose/box": box}))
    assert not _end(P("kept_upright", "box", tol_rad=0.3), _trace(**{"entity_pose/box": box}))
    assert _end(P("kept_upright", "box", tol_rad=0.3), _trace(**{"entity_pose/box": _pose([0.5, 0, 0.3])}))


def test_on_route_and_route_progress():
    # an L-shaped route (0,0) -> (4,0) -> (4,4), points every 1 m; tolerance 0.5 m
    path = [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [4, 1], [4, 2], [4, 3], [4, 4]]
    on, prog = P("on_route", "base", "route", path=path, tol_m=0.5), P("route_progress", "base", "route", path=path, tol_m=0.5)

    def xy(*pts):  # T points -> [T, 7]
        return np.array([[x, y, 0.0, *Q_UP] for x, y in pts], np.float64)
    walk = xy((0, 0.2), (1, 0.2), (2, 0.2), (3, 0.2), (3.8, 0.2), (4.3, 0.3), (4.3, 1), (4.3, 2), (4.3, 3),
              (4.2, 3.6), (4.2, 4))  # along the L, up to 0.3 m off
    tr = _trace(**{"entity_pose/base": walk})
    assert _end(on, tr) and _end(prog, tr)
    tr["entity_pose/base"] = _move([0, 0, 0], [4, 4, 0])  # diagonal shortcut: same start and end, off the route
    assert not _end(on, tr) and not _end(prog, tr)
    tr["entity_pose/base"] = _move([0, 0.2, 0], [4, 0.2, 0])  # on the route but stops at the corner
    assert _end(on, tr) and not _end(prog, tr)
    tr["entity_pose/base"] = xy((0, 0), (4, 4), (4, 3), (4, 2), (4, 1), (4, 0), (3, 0), (2, 0), (1, 0), (0, 0), (0, 0))
    assert _end(on, tr) and not _end(prog, tr)  # every point reached, but not in route order
    tr["entity_pose/base"] = np.r_[walk[:9], xy((5.0, 3.5)), walk[10:]]  # one step 1 m off the route
    assert not _end(on, tr) and _end(prog, tr)  # invariant: one step off fails it


def test_kept_on():
    # Task 26: a mug slid across the plate (bottom 3 mm above its top) stays on it; the same move lifted 25 cm at one
    # step fails for good although the mug ends back on the plate; a mug pushed off the edge (falls) fails
    kept = P("kept_on", "mug", "plate", tol_m=0.02)
    slide = _move([-0.2, 0, 0.073], [0.2, 0, 0.073])
    assert _end(kept, _trace(**TABLE, **{"entity_pose/mug": slide}))
    lift = slide.copy()
    lift[3:6, 2] += 0.25
    assert _end(P("on", "mug", "plate"), _trace(**TABLE, **{"entity_pose/mug": lift}))
    assert not _end(kept, _trace(**TABLE, **{"entity_pose/mug": lift}))
    assert not _end(kept, _trace(**TABLE, **{"entity_pose/mug": _move([0.2, 0, 0.073], [0.5, 0, -0.2])}))


def test_stopped_hold():
    # Task 21 (stand cards): hold_s replaces window_s and the episode must have lasted hold_s. Standing still for
    # 5 s passes a 3 s hold; the same trace over 1.5 s fails it, though window_s=0.5 passes; a base that stops
    # only for the last 1 s fails it
    h, still = P("stopped", "base", max_mps=0.15, hold_s=3.0), _pose([1.0, 0, 0.3])
    assert _end(h, _trace(**{"entity_pose/base": still}))
    short = _trace(**{"entity_pose/base": still, "t_s": np.linspace(0.0, 1.5, T)})
    assert _end(P("stopped", "base", max_mps=0.15, window_s=0.5), short) and not _end(h, short)
    p = _move([0, 0, 0.3], [2.0, 0, 0.3])
    p[-2:] = p[-3]
    assert not _end(h, _trace(**{"entity_pose/base": p}))

def test_failure_scores_zero_minus_penalties():
    # graded terms and partial predicates earn nothing on a failure; penalties still apply
    tr = _trace(**TABLE, **{"entity_pose/mug": _pose([0.1, 0.05, 0.3])}, energy_J=np.zeros(T),
                solver_failures=np.array([0] * 5 + [1] * 6))
    g = [{"term": "energy", "good": 0.0, "bad": 40.0}, {"term": "count", "args": ["solver_failures"], "weight": 0.2}]
    out = score(_task([P("on", "mug", "plate"), P("upright", "mug", tol_rad=0.1)], g), tr)
    assert not out["success"] and out["progress"] == pytest.approx(0.5)
    assert out["score"] == pytest.approx(-0.2)


def test_accel_jerk_smoothed_percentile():
    # 25 Hz trace: 1 m/s^2 then 3 m/s^2 along x, plus 1 cm alternating jitter at the control rate. Raw finite
    # differences of the jitter alone give ~ 4 * 0.01 * 25^2 = 25 m/s^2; the measure follows the motion instead
    def tr_of(a):
        t = np.arange(0, 8, 0.04)
        x = 0.5 * a * t ** 2 + 0.01 * (-1.0) ** np.arange(len(t))
        p = np.c_[x, np.zeros((len(t), 2)), np.tile(Q_UP, (len(t), 1))]
        return {"t_s": t, "contacts": [[] for _ in t], "entity_pose/base": p}
    lo, hi = tr_of(1.0), tr_of(3.0)
    acc = {"term": "accel", "args": ["base"], "good": 1.5, "bad": 2.5}
    assert GRADED["accel"](lo, ["base"], acc, []) == 1.0 and GRADED["accel"](hi, ["base"], acc, []) == 0.0
    jk = {"term": "jerk", "args": ["base"], "good": 0.0, "bad": 2.0}
    assert GRADED["jerk"](lo, ["base"], jk, []) > 0.5  # constant acceleration: little jerk despite the jitter


def test_nested_dict_form_accepted():
    tr = _trace(**{"open_frac/drawer": np.full(T, 0.8)})
    assert _end({"type": "open_frac", "args": ["drawer"], "params": {"min": 0.5}}, tr)


def test_unknown_predicate_raises():
    with pytest.raises(ValueError):
        evaluate([P("levitates", "mug")], _trace())


def test_missing_trace_key_raises():
    with pytest.raises(KeyError):
        evaluate([P("upright", "ghost", tol_rad=0.1)], _trace())


def _task(preds, graded=()) -> TaskTest:
    return TaskTest("t0", list(preds), list(graded), 10.0)


def test_success_requires_all():
    tr = _trace(**TABLE, **{"entity_pose/mug": _pose([0.1, 0.05, 0.07])})
    ok = score(_task([P("on", "mug", "plate"), P("upright", "mug", tol_rad=0.1)]), tr)
    assert ok["success"] and ok["score"] == pytest.approx(1.0)
    bad = score(_task([P("on", "mug", "plate"), P("upright", "mug", tol_rad=0.1),
                       P("inside", "mug", "plate")]), tr)
    assert not bad["success"]
    assert bad["score"] == 0.0 and bad["progress"] == pytest.approx(2 / 3)  # a failure earns no partial score
    assert list(bad["per_predicate"].values()) == [True, True, False]


def test_graded_terms_and_ramp():
    assert set(GRADED) >= {"time", "speed", "accel", "jerk", "tilt", "force", "clearance", "energy"}
    tr = _trace(**TABLE, **{"entity_pose/mug": _move([0, 0, 0.07], [0.5, 0, 0.07])},  # 0.1 m/s
                min_clearance_m=np.linspace(0.3, 0.1, T), energy_J=np.linspace(0, 20, T))
    g = [{"term": "speed", "args": ["mug"], "good": 0.05, "bad": 0.15},  # 0.1 -> 0.5
         {"term": "clearance", "good": 0.2, "bad": 0.0},  # min 0.1 -> 0.5
         {"term": "energy", "good": 0.0, "bad": 40.0},  # final 20 -> 0.5
         {"term": "tilt", "args": ["mug"], "good": 0.0, "bad": 0.5}]  # 0 -> 1
    out = score(_task([P("upright", "mug", tol_rad=0.1)], g), tr)
    assert [round(v, 6) for v in out["graded"].values()] == [0.5, 0.5, 0.5, 1.0]
    assert out["score"] == pytest.approx((1.0 + 0.5 + 0.5 + 0.5 + 1.0) / 5)


def test_graded_time():
    tr = _trace(**TABLE, **{"entity_pose/mug": _move([0.1, 0.05, 0.3], [0.1, 0.05, 0.07])})  # done at 5 s
    g = [{"term": "time", "good": 0.0, "bad": 10.0}]
    out = score(_task([P("on", "mug", "plate")], g), tr)
    assert out["graded"]["0:time"] == pytest.approx(0.5)
    tr["entity_pose/mug"] = _pose([0.1, 0.05, 0.3])  # never completes
    assert score(_task([P("on", "mug", "plate")], g), tr)["graded"]["0:time"] == 0.0


def test_graded_force():
    c = [[("robot:hand", "mug", 5.0 * i)] for i in range(T)]  # peak 50 N
    out = score(_task([], [{"term": "force", "args": ["robot", "mug"], "good": 0.0, "bad": 100.0}]), _trace(contacts=c))
    assert out["graded"]["0:force"] == pytest.approx(0.5)


def test_score_range():
    rng = np.random.default_rng(0)
    for _ in range(50):
        tr = _trace(**TABLE, **{"entity_pose/mug": np.concatenate(
            [rng.uniform(-1, 1, (T, 3)), np.tile(Q_UP, (T, 1))], axis=1)},
            min_clearance_m=rng.uniform(-1, 1, T), energy_J=np.cumsum(rng.uniform(0, 10, T)))
        g = [{"term": "speed", "args": ["mug"], "good": 0.1, "bad": 1.0},
             {"term": "clearance", "good": 0.2, "bad": 0.0}, {"term": "energy", "good": 0, "bad": 50},
             {"term": "time", "good": 1, "bad": 4}, {"term": "jerk", "args": ["mug"], "good": 0, "bad": 50},
             {"term": "accel", "args": ["mug"], "good": 0, "bad": 5}]
        out = score(_task([P("on", "mug", "plate"), P("upright", "mug", tol_rad=0.2)], g), tr)
        assert 0.0 <= out["score"] <= 1.0


def test_penalties_subtract_after():
    assert set(PENALTIES) >= {"contact_events", "fell", "count"}
    c = [[] for _ in range(T)]
    for i in (2, 3, 7):
        c[i] = [("robot:hand", "vase")]  # two onsets: steps 2 and 7
    tr = _trace(**TABLE, **{"entity_pose/mug": _pose([0.1, 0.05, 0.07])}, contacts=c,
                solver_failures=np.array([0] * 5 + [1] * 6), robot_base_height=np.full(T, 0.3))
    g = [{"term": "contact_events", "args": ["robot", "vase"], "weight": 0.1},
         {"term": "count", "args": ["solver_failures"], "weight": 0.2},
         {"term": "fell", "args": ["robot"], "weight": 1.0}]
    out = score(_task([P("on", "mug", "plate")], g), tr)
    assert out["penalties"] == {"0:contact_events": pytest.approx(0.2), "1:count": pytest.approx(0.2),
                                "2:fell": 0.0}
    assert out["score"] == pytest.approx(1.0 - 0.4)
    assert out["success"]
