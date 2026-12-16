"""LocoMuJoCo humanoid and quadruped tasks (humanoid and quadruped families).

Code: <ASSET_ROOT>/src/loco-mujoco (github robfiras/loco-mujoco, MIT); only its env and dataset tables are used.
Reference motions: <ASSET_ROOT>/locomujoco/{mocap,lafan1}/<Env>/<clip>.npz from the HF dataset
robfiras/loco-mujoco-datasets (CC BY-NC-ND 4.0). They stay on local disk: scene() reads the root (pelvis) path of a
clip at build time, and cards hold no motion data. Files are read with allow_pickle=False (qpos, frequency only).

Translations, all with not_fallen(robot):
  mocap locomotion clip (walk, run, steps, hop): a seeded window of the clip's root path, moved to start at the
    origin facing +x and scaled by the registry member's base height over the clip's; route = that path, goal = a
    circle at its end (in_region). Window ends where the root drops (crawls, falls) are rejected.
  mocap in-place clip (step in place, balance): stand for the window inside a home circle with the torso upright.
  RL velocity task (GoalRandomRootVelocity, |vx|, |vy|, |yaw rate| <= 1): one command held for a window and
    integrated from the origin; route = the arc, goal at its end; flat floor or LocoMuJoCo's rough terrain
    (8 m square heightfield, heights in [-0.05, 0.05] m, flat 1 m platform at the centre).
Squat, high-knee, jumps, dances and fights have no end-state predicate; fall-and-get-up clips start fallen.
Musculoskeletal human models have no registry counterpart. Mjx<Env> variants are the same tasks.
Robots: UnitreeG1 -> g1; UnitreeH1, UnitreeH1v2 -> h1 (HumanoidBench robot: overlapping kinds dropped); other
humanoids -> any member the HumanoidBench rule allows; UnitreeA1, UnitreeGo2 -> go2, AnymalC -> anymal_c,
BDSpot -> spot.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from spec2mpc.core import Entity, TaskCard, TaskPublic
from spec2mpc.tasks.sources import Translation, pred, write_coverage
from spec2mpc.tasks.sources import _legged as L
from spec2mpc.tasks.sources import _nav as N

SOURCE = "locomujoco"
ROOT = N.ASSET_ROOT / "src" / "loco-mujoco"
DATA = N.ASSET_ROOT / "locomujoco"
LICENSES = {"code": "MIT", "reference_motions": "CC BY-NC-ND 4.0 (local use only, not redistributed)"}

# source env -> registry member (None: any humanoid member the HumanoidBench rule allows)
HUMANOIDS: dict[str, str | None] = {"UnitreeG1": "g1", "UnitreeH1": "h1", "UnitreeH1v2": "h1", "Talos": None,
                                    "Atlas": None, "Apollo": None, "BoosterT1": None, "FourierGR1T2": None,
                                    "ToddlerBot": None}
MUSCULOSKELETAL = ("MyoSkeleton", "SkeletonMuscle", "SkeletonTorque")
QUADRUPEDS: dict[str, str] = {"UnitreeA1": "go2", "UnitreeGo2": "go2", "AnymalC": "anymal_c", "BDSpot": "spot"}

# clip -> (kind, mode); mode path | step | inplace, or a skip reason
DEFAULT_CLIPS: dict[str, tuple[str, str]] = {
    "walk": ("walk", "path"), "random_walk": ("walk", "path"), "walkturn": ("walk", "path"), "run": ("run", "path"),
    "onestepleft": ("walk", "step"), "onestepright": ("walk", "step"), "onesteplong": ("walk", "step"),
    "onestepside1": ("walk", "step"), "onestepside2": ("walk", "step"), "onehopforward": ("hop", "step"),
    "stepinplace1": ("stand", "inplace"), "stepinplace2": ("stand", "inplace"),
    "stepinplace3": ("stand", "inplace"), "balance": ("balance", "inplace"),
    "squat": ("squat", "no_predicate: squat posture, end state equals the start"),
    "highknee": ("highknee", "no_predicate: knee-height gait, end state equals the start"),
    "highjump": ("jump", "no_predicate: jump height, end state equals the start"),
    "highjump2": ("jump", "no_predicate: jump height, end state equals the start"),
    "jumpturn": ("jump", "no_predicate: airborne turn"),
}
LAFAN1_CLIPS: dict[str, tuple[str, str]] = {
    **{c: ("run", "path") for c in ("run1_subject2", "run1_subject5", "run2_subject1", "run2_subject4",
                                    "sprint1_subject2", "sprint1_subject4")},
    **{c: ("walk", "path") for c in ("walk1_subject1", "walk1_subject2", "walk1_subject5", "walk2_subject1",
                                     "walk2_subject3", "walk2_subject4", "walk3_subject1", "walk3_subject2",
                                     "walk3_subject3", "walk3_subject4", "walk3_subject5", "walk4_subject1")},
    **{c: ("dance", "no_predicate: dance, whole-body style") for c in (
        "dance1_subject1", "dance1_subject2", "dance1_subject3", "dance2_subject1", "dance2_subject2",
        "dance2_subject3", "dance2_subject4", "dance2_subject5")},
    **{c: ("fight", "no_predicate: fight moves, whole-body style") for c in (
        "fight1_subject2", "fight1_subject3", "fight1_subject5", "fightAndSports1_subject1",
        "fightAndSports1_subject4")},
    **{c: ("jump", "no_predicate: jump sequence, whole-body style") for c in (
        "jumps1_subject1", "jumps1_subject2", "jumps1_subject5")},
    **{c: ("getup", "initial_state: starts fallen; TaskPublic has no initial-state field") for c in (
        "fallAndGetUp1_subject1", "fallAndGetUp1_subject4", "fallAndGetUp1_subject5", "fallAndGetUp2_subject2",
        "fallAndGetUp2_subject3", "fallAndGetUp3_subject1")},
}
TERRAINS = ("flat", "rough")

WINDOW_S = {"path": (5.0, 10.0), "step": (1.5, 3.0), "inplace": (5.0, 10.0), "velocity": (4.0, 8.0)}
MIN_DISP_M = {"velocity": 1.0}
MIN_DISP_FRAC = {"path": 1.25, "step": 0.3}  # mocap: minimum window displacement / the clip's root height
MIN_ROOT_FRAC = 0.8  # windows whose root height drops below this fraction of the clip's first frame are rejected
# step clips loop out-step and step-back: a step window starts within this fraction of the root height of the clip's
# first-frame (rest) position, so it holds the out-step
STEP_HOME_FRAC = 0.1
HOP_AIR_S = 0.1  # hop cards: the robot is off the floor for at least this long (about 1 cm of ballistic rise)
FORWARD_CLIPS = ("onehopforward",)  # the clip also hops backwards: its windows must end ahead of their start
ROUTE_DT_S = 0.25
# Task 27 route_progress tolerance (route_tol_m): a shortcut saves at least this fraction of the arc it cuts; the
# floor is about 3x g1's and 1.8x h1's base sway measured walking straight (0.030, 0.056 m)
ROUTE_CUT_FRAC = 0.1
ROUTE_TOL_FLOOR_M = 0.1
FEASIBLE_SPEED_FRAC = 0.8  # fast route cards allow the route at this fraction of the member's feasible speed, yaw rate
TURN_DS_M = 0.5  # route_turn_rad resamples the route at this arc step (mocap jitter and gait sway add little turn)
HOME_R_M = 0.5
VEL_MAX = (1.0, 1.0, 1.0)  # GoalRandomRootVelocity defaults: max_x_vel, max_y_vel, max_yaw_vel
ROUGH_HALF_M, ROUGH_RES, ROUGH_COARSE = 4.0, 80, 32  # RoughTerrain: hfield_size[0], hfield_length, 0.4 * length
ROUGH_H_M, ROUGH_STEP_M, ROUGH_PLATFORM_M = 0.05, 0.005, 1.0
EDGE_MARGIN_M = 1.0


@dataclass(frozen=True)
class Task:
    env: str
    clip: str | None  # None: velocity task
    dataset: str  # mocap | lafan1 | velocity
    kind: str
    mode: str  # path | step | inplace | velocity
    terrain: str = "flat"


def available() -> bool:
    return ROOT.exists() and DATA.exists()


def _clip_path(t: Task) -> Path:
    return DATA / t.dataset / t.env / f"{t.clip}.npz"


@lru_cache(maxsize=64)
def _root(path: str) -> tuple[np.ndarray, float]:
    # clip root free joint [T, 7] (xyz + quat wxyz) and its frame rate
    with np.load(path, allow_pickle=False) as d:
        return np.asarray(d["qpos"][:, :7], np.float64), float(d["frequency"])


def _yaw(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


@lru_cache(maxsize=64)
def _windows(path: str, mode: str) -> tuple[int, ...]:
    # valid window start frames (0.5 s stride, step clips 0.1 s) for the shortest window of the mode
    root, hz = _root(path)
    n = int(WINDOW_S[mode][0] * hz)
    z0 = root[0, 2]
    out = []
    for s in range(0, len(root) - n, max(1, int((0.1 if mode == "step" else 0.5) * hz))):
        w = root[s:s + n]
        if w[:, 2].min() < MIN_ROOT_FRAC * z0:
            continue
        if mode != "inplace" and np.hypot(*(w[-1, :2] - w[0, :2])) < MIN_DISP_FRAC[mode] * z0:
            continue
        if mode == "step" and np.hypot(*(w[0, :2] - root[0, :2])) > STEP_HOME_FRAC * z0:
            continue
        if Path(path).stem in FORWARD_CLIPS and _ahead(w) <= 0.0:
            continue
        out.append(s)
    return tuple(out)


def _ahead(w: np.ndarray) -> float:
    # displacement of a root window [n, 7] along its start heading, m
    a = _yaw(w[0, 3:])
    return float(np.dot(w[-1, :2] - w[0, :2], [np.cos(a), np.sin(a)]))


def _tasks() -> tuple[dict[str, Task], dict[str, str]]:
    tasks: dict[str, Task] = {}
    skipped: dict[str, str] = {}
    for env in list(HUMANOIDS) + list(MUSCULOSKELETAL):
        for ds, clips in (("mocap", DEFAULT_CLIPS), ("lafan1", LAFAN1_CLIPS)):
            for clip, (kind, mode) in clips.items():
                name = f"{env}_{clip}" if ds == "mocap" else f"{env}_lafan1_{clip}"
                if env in MUSCULOSKELETAL:
                    skipped[name] = "no_registry_robot: musculoskeletal human model"
                elif mode not in WINDOW_S:
                    skipped[name] = mode
                elif L.source_is_hb_robot(env) and kind in L.HB_OVERLAP:
                    skipped[name] = f"heldout_overlap: {env} {kind} duplicates a HumanoidBench task"
                else:
                    tasks[name] = Task(env, clip, ds, kind, mode)
        for terrain in TERRAINS:
            name = f"{env}_velocity_{terrain}"
            if env in MUSCULOSKELETAL:
                skipped[name] = "no_registry_robot: musculoskeletal human model"
            elif L.source_is_hb_robot(env):
                skipped[name] = f"heldout_overlap: {env} walk duplicates a HumanoidBench task"
            else:
                tasks[name] = Task(env, None, "velocity", "walk", "velocity", terrain)
    for env in QUADRUPEDS:
        for terrain in TERRAINS:
            tasks[f"{env}_velocity_{terrain}"] = Task(env, None, "velocity", "walk", "velocity", terrain)
    # clips must be on disk with at least one valid window
    for name, t in list(tasks.items()):
        if t.clip is None:
            continue
        p = _clip_path(t)
        if not p.exists():
            skipped[name] = "data_missing: clip not fetched"
            del tasks[name]
        elif not _windows(str(p), t.mode):
            skipped[name] = "no_valid_window: root drops or too little displacement in every window"
            del tasks[name]
    return tasks, skipped


def _family(t: Task) -> str:
    return "quadruped" if t.env in QUADRUPEDS else "humanoid"


def _spec(t: Task) -> L.Spec:
    fam = _family(t)
    if fam == "quadruped":
        members = (QUADRUPEDS[t.env],)
    else:
        fixed = HUMANOIDS[t.env]
        members = L.members_for(fam, t.kind, (fixed,) if fixed else None)
    cmd = {"path": "path_run" if t.kind == "run" else "path", "step": "hop" if t.kind == "hop" else "step",
           "inplace": "stand", "velocity": "goal"}[t.mode]
    goal = {"path": "follow_course", "step": "walk_to", "inplace": "stand", "velocity": "walk_to"}[t.mode]
    dropped = {"path": ("root_path_tracking: approximated by staying within the goal radius of the route, passing its "
                        "points in order within a tolerance set by the route's shape, and reaching the window end",),
               "step": ("step_motion: approximated by reaching the displaced root position",),
               "inplace": ("whole_body_motion: only position, uprightness and not falling are checked",),
               "velocity": ("velocity_tracking_reward: approximated by reaching the integrated command end",)}
    return L.Spec(fam, members, t.kind, goal, cmd, dropped[t.mode])


def _route(root: np.ndarray, hz: float, scale: float) -> np.ndarray:
    # root window [n, 7] -> [M, 3] path at the origin facing +x, scaled
    p = root[:, :2] - root[0, :2]
    a = -_yaw(root[0, 3:])
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    p = scale * p @ R.T
    idx = np.r_[np.arange(0, len(p) - 1, max(1, int(ROUTE_DT_S * hz))), len(p) - 1]
    p = p[idx]
    return np.c_[p, np.zeros(len(p))]


def _segment(root: np.ndarray, hz: float, starts: tuple[int, ...], mode: str,
             rng: np.random.Generator, forward: bool = False) -> np.ndarray:
    # a seeded window [n, 7] from a valid start: random length, root never dropping, enough displacement;
    # falls back to the shortest window, which _windows() checked
    z0, n_min = root[0, 2], int(WINDOW_S[mode][0] * hz)
    s = int(starts[int(rng.integers(len(starts)))])
    for _ in range(20):
        seg = root[s:s + int(rng.uniform(*WINDOW_S[mode]) * hz)]
        ok = mode == "inplace" or np.hypot(*(seg[-1, :2] - seg[0, :2])) >= MIN_DISP_FRAC[mode] * z0
        ok = ok and (not forward or _ahead(seg) > 0.0)
        if ok and seg[:, 2].min() >= MIN_ROOT_FRAC * z0:
            return seg
    return root[s:s + n_min]


def _rough(rng: np.random.Generator) -> np.ndarray:
    # LocoMuJoCo RoughTerrain: discrete random heights on a coarse grid, upsampled, flat centre platform
    levels = np.arange(-ROUGH_H_M, ROUGH_H_M + ROUGH_STEP_M, ROUGH_STEP_M)
    h = L.upsample(rng.choice(levels, (ROUGH_COARSE, ROUGH_COARSE)), ROUGH_RES)
    c, k = ROUGH_RES // 2, int(ROUGH_PLATFORM_M * ROUGH_RES / (2 * ROUGH_HALF_M)) // 2
    h[c - k:c + k, c - k:c + k] = 0.0
    return h


def route_tol_m(pts: np.ndarray, r: float) -> float:
    """Task 27: route_progress tolerance from the route's shape. A shortcut is a chord between two route points that
    saves at least ROUTE_CUT_FRAC of the arc it cuts and leaves a route point more than 2 * ROUTE_TOL_FLOOR_M away;
    the tolerance is half the smallest such distance, so every shortcut misses a route point. Arcs within
    2 * ROUTE_TOL_FLOOR_M of their chord (about gait sway) are not enforced, and a cut made of several chords is
    caught only if one of them is a shortcut. At most r."""
    p = np.asarray(pts, float)[:, :2]  # [M, 2]
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]  # [M]
    dev = np.inf
    for a in range(len(p) - 2):
        for b in range(a + 2, len(p)):
            ab = p[b] - p[a]
            if s[b] - s[a] - np.linalg.norm(ab) < ROUTE_CUT_FRAC * (s[b] - s[a]):
                continue
            u = np.clip((p[a + 1:b] - p[a]) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0)  # [b-a-1]
            d = float(np.linalg.norm(p[a + 1:b] - p[a] - u[:, None] * ab, axis=1).max())
            if d > 2 * ROUTE_TOL_FLOOR_M:
                dev = min(dev, d)
    return float(min(r, 0.5 * dev))


def route_turn_rad(pts: np.ndarray) -> float:
    """Task 27: total heading change along a route, sum |dheading| over the route resampled at TURN_DS_M."""
    p = np.asarray(pts, float)[:, :2]  # [M, 2]
    q = np.vstack([N.resample(p, TURN_DS_M), p[-1:]])  # [K, 2]
    d = np.diff(q, axis=0)
    d = d[np.linalg.norm(d, axis=1) > 1e-6]  # [K', 2]
    return float(np.abs(np.diff(np.unwrap(np.arctan2(d[:, 1], d[:, 0])))).sum()) if len(d) > 1 else 0.0


def _build(pub: TaskPublic) -> L.Built:
    _, name, sseed = N.parse_task_id(pub.task_id)
    t = _table()[0][name]
    fam = _family(t)
    rng = np.random.default_rng(sseed)
    w = N.World(f"{SOURCE}_{name}", floor_half_m=50.0)
    floor = None
    ents: list[Entity] = [N.start([0, 0, 0], 0.0)]
    preds = [pred("not_fallen", "robot")]
    info: dict = {}
    v = L.v_nom_mps(fam)
    if t.mode == "velocity":
        if t.terrain == "rough":
            floor = L.hfield_floor(w, _rough(rng), ROUGH_HALF_M)
            ents.append(Entity("floor", "rough terrain", "fixture", N.pose7([0, 0, 0]),
                               np.array([ROUGH_HALF_M, ROUGH_HALF_M, ROUGH_H_M]), None, None))
        pts, win = L.command_arc(rng, [(-m, m) for m in VEL_MAX], WINDOW_S["velocity"],
                                 ROUGH_HALF_M - EDGE_MARGIN_M if t.terrain == "rough" else None,
                                 MIN_DISP_M["velocity"], ROUTE_DT_S)
        nominal = max(win, N.arclen(pts) / v)
    else:
        root, hz = _root(str(_clip_path(t)))
        scale = L.stand_height_m(fam, pub.robot.name) / root[0, 2]
        seg = _segment(root, hz, _windows(str(_clip_path(t)), t.mode), t.mode, rng, t.clip in FORWARD_CLIPS)
        win = len(seg) / hz
        pts = _route(seg, hz, scale)
        nominal = win if t.mode == "inplace" else max(win, N.arclen(pts) / v)
    if t.mode == "inplace":
        ents.append(N.region("home", N.circle(np.zeros(2), HOME_R_M), z=L.stand_height_m(fam, pub.robot.name)))
        preds = [pred("in_region", "base", "home"), pred("upright", "torso", tol_rad=L.TILT_TOL_RAD)] + preds
    else:
        end = pts[-1, :2]
        r = min(L.GOAL_R_M, 0.4 * float(np.hypot(*end)))
        ents += [N.region("goal", N.circle(end, r), z=L.stand_height_m(fam, pub.robot.name)), N.path("route", pts)]
        preds = [pred("in_region", "base", "goal")] + preds
        if t.mode == "path":  # Task 27: route adherence: a corridor of the goal radius, points passed in order
            route = np.round(pts[:, :2], 3)
            preds[1:1] = [pred("on_route", "base", "route", path=route.tolist(), tol_m=r),
                          pred("route_progress", "base", "route", path=route.tolist(),
                               tol_m=route_tol_m(route, r))]
            vf, wf = L.v_feasible_mps(fam, pub.robot.name), L.w_feasible_rps(fam, pub.robot.name)
            if vf is not None:  # the route's length at the feasible speed plus its turns at the feasible yaw rate
                info["t_feasible_s"] = (N.arclen(pts) / vf + (0.0 if wf is None else route_turn_rad(pts) / wf)) \
                    / FEASIBLE_SPEED_FRAC
    if t.kind == "hop":  # a hop leaves the floor: reaching the goal region alone could be a step
        ents.append(Entity("floor", "floor", "fixture", N.pose7([0, 0, 0]), np.array([50.0, 50.0, 0.0]), None, None))
        preds.append(pred("airborne", "robot", "floor", min_s=HOP_AIR_S))
    return L.Built(w.xml(floor), N.scene_of(ents), preds, float(nominal), {"window_s": float(win), **info})


def scene(card: TaskCard | TaskPublic):
    """MJCF world xml (no robot) and the Scene for a locomujoco card."""
    b = _build(card.public if isinstance(card, TaskCard) else card)
    return b.xml, b.scene


@lru_cache(maxsize=1)
def _table() -> tuple[dict[str, Task], dict[str, str], dict[str, L.Spec]]:
    # (translated tasks, skipped task -> reason, specs); reads every clip once
    tasks, skipped = _tasks() if available() else ({}, {})
    return tasks, skipped, {k: _spec(t) for k, t in tasks.items()}


def translations() -> list[Translation]:
    tasks, _, specs = _table()
    out = []
    for k, t in sorted(tasks.items()):
        sp = specs[k]
        ents = ["base", "home", "torso"] if t.mode == "inplace" else ["base", "goal"]
        preds = ([pred("in_region", "base", "home"), pred("upright", "torso", tol_rad=L.TILT_TOL_RAD)]
                 if t.mode == "inplace" else [pred("in_region", "base", "goal")]) + [pred("not_fallen", "robot")]
        if t.mode == "path":
            ents.append("route")
            preds[1:1] = [pred("on_route", "base", "route"), pred("route_progress", "base", "route")]
        out.append(Translation(k, preds, ents, L.first_command(sp.command), sp.goal,
                               L.SLACK * WINDOW_S[t.mode][1] + 5.0, list(sp.dropped), sp.members[0]))
    return out


def coverage() -> dict:
    tasks, skipped, specs = _table()
    return write_coverage(SOURCE, sorted(tasks) + sorted(skipped), translations(), skipped, {
        "licenses": LICENSES, "families": L.family_counts(specs),
        "members": {k: list(sp.members) for k, sp in sorted(specs.items())}})


def cards(n: int, seed: int) -> list[TaskCard]:
    """n cards cycling through the translated LocoMuJoCo tasks, windows and commands sampled per card."""
    if not available():
        raise RuntimeError(f"LocoMuJoCo source or reference motions missing under {ROOT}, {DATA}")
    coverage()
    return L.legged_cards(SOURCE, _table()[2], _build, n, seed)
