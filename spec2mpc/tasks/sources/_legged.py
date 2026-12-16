"""Shared helpers for the legged-robot training sources (locomujoco, dmcontrol, playground_legged, bigym).

Scenes follow the _nav conventions (start, goal, route; geoms of a multi-geom entity named "<id>:<k>") and are
rebuilt from TaskPublic alone. Each source task names a `kind` in the source's own vocabulary (walk, run, stand,
...). HumanoidBench is held out: HB_OVERLAP lists the task kinds HumanoidBench defines on its H1 robot, and a
source task of such a kind never becomes a card on a registry member in HB_ROBOTS. Tasks whose source robot is
H1 are dropped (reason heldout_overlap); tasks from other humanoids keep only the members that do not replicate
the HumanoidBench robot. Nothing here imports HumanoidBench; tests check HB_OVERLAP against
spec2mpc.bench.humanoidbench.TASKS.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

import numpy as np
import yaml

from spec2mpc.core import Scene, TaskCard, TaskPublic
from spec2mpc.tasks.sources import REPO, pred
from spec2mpc.tasks.sources import _nav as N

# task kinds HumanoidBench defines (its task names up to the first "_"), and the members that replicate its H1
HB_OVERLAP = frozenset({
    "walk", "reach", "hurdle", "crawl", "maze", "push", "cabinet", "door", "truck", "cube", "bookshelf",
    "basketball", "window", "spoon", "kitchen", "package", "powerlift", "room", "stand", "run", "sit", "balance",
    "stair", "slide", "pole", "insert", "highbar"})
HB_ROBOTS = frozenset({"h1"})
HB_SOURCE_ROBOTS = frozenset({"h1", "h1v2", "h1_2", "unitreeh1", "unitreeh1v2"})  # source-side names of H1

GOAL_R_M = 0.5
SLACK = 2.0  # horizon = SLACK * nominal time + 5 s
TILT_TOL_RAD = 0.35  # upright tolerance for stand tasks (dm_control humanoid: torso zz >= 0.9 is about 0.45 rad)


def overlaps(family: str, member: str, kind: str) -> bool:
    return family == "humanoid" and member in HB_ROBOTS and kind in HB_OVERLAP


def source_is_hb_robot(source_robot: str) -> bool:
    return source_robot.lower().replace("-", "").replace(" ", "") in HB_SOURCE_ROBOTS


def members_for(family: str, kind: str, allowed: tuple[str, ...] | None = None) -> tuple[str, ...]:
    # registry members a task of this kind may use (HumanoidBench rule applied)
    return tuple(m for m in (allowed or tuple(N.members(family))) if not overlaps(family, m, kind))


@lru_cache(maxsize=None)
def stand_height_m(family: str, name: str) -> float:
    # nominal base-frame height of a registry member at its first keyframe (qpos0 if it has none)
    from spec2mpc.robots.v2 import build_model, load_robot, robot_frames_as_entities

    rb = load_robot(family, name, None)
    m = build_model(rb)
    q = m.key_qpos[0] if m.nkey else m.qpos0
    return float(next(e for e in robot_frames_as_entities(rb, q) if e.id == "base").pose[2])


@lru_cache(maxsize=None)
def v_nom_mps(family: str) -> float:
    return float(yaml.safe_load((REPO / "configs" / "v2" / "goals.yaml").read_text())["families"][family]["v_nom_mps"])


def v_feasible_mps(family: str, member: str) -> float | None:
    # Task 27: the member's measured max steady flat walking speed under HierMPC; None where not measured
    f = yaml.safe_load((REPO / "configs" / "v2" / "goals.yaml").read_text())["families"][family]
    v = f.get("v_feasible_mps", {}).get(member)
    return None if v is None else float(v)


def w_feasible_rps(family: str, member: str) -> float | None:
    # Task 27: the member's measured max steady yaw rate while walking under HierMPC; None where not measured
    f = yaml.safe_load((REPO / "configs" / "v2" / "goals.yaml").read_text())["families"][family]
    w = f.get("w_feasible_rps", {}).get(member)
    return None if w is None else float(w)


# ---- terrain ----

def upsample(a: np.ndarray, res: int) -> np.ndarray:
    # [r, c] grid -> [res, res], bilinear over the same extent
    r = np.linspace(0, a.shape[0] - 1, res)
    c = np.linspace(0, a.shape[1] - 1, res)
    rows = np.stack([np.interp(c, np.arange(a.shape[1]), row) for row in a])  # [r, res]
    return np.stack([np.interp(r, np.arange(a.shape[0]), rows[:, j]) for j in range(res)], 1)  # [res, res]


def hfield_floor(w: N.World, elev: np.ndarray, half_m: float, z_offset: float = 0.0) -> str:
    # elev [res, res] heights in m (rows along y) -> hfield asset on w; returns the floor geom (named "floor")
    lo, hi = float(elev.min()), float(elev.max())
    rng_m = max(hi - lo, 1e-3)
    vals = " ".join(f"{v:.4g}" for v in ((elev - lo) / rng_m).ravel())
    w.assets.append(f'<hfield name="terrain" nrow="{elev.shape[0]}" ncol="{elev.shape[1]}" '
                    f'size="{half_m:.4g} {half_m:.4g} {rng_m:.4g} 0.1" elevation="{vals}"/>')
    return (f'<geom name="floor" type="hfield" hfield="terrain" pos="0 0 {lo + z_offset:.4g}" '
            f'rgba="0.4 0.35 0.3 1"/>')


def annulus(r_in: float, r_out: float, n: int = 32) -> np.ndarray:
    # [2n + 2, 3] keyhole polygon of the ring r_in <= |xy| <= r_out (even-odd in_region treats it as the ring)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    outer = np.stack([r_out * np.cos(a), r_out * np.sin(a)], 1)
    inner = np.stack([r_in * np.cos(a), r_in * np.sin(a)], 1)[::-1]
    pts = np.vstack([outer, outer[:1], np.roll(inner, 1, 0), inner[-1:]])
    return np.c_[pts, np.zeros(len(pts))]


def command_arc(rng: np.random.Generator, ranges: list[tuple[float, float]], window_s: tuple[float, float],
                lim: float | None, min_disp_m: float, dt: float = 0.25) -> tuple[np.ndarray, float]:
    # one body-frame (vx, vy, yaw rate) command from ranges, held for a window and integrated from the origin
    # facing +x -> ([M, 3] path, window s); the end stays within |x|, |y| <= lim and at least min_disp_m away
    lo, hi = np.array(ranges, np.float64).T
    for _ in range(200):
        v = rng.uniform(lo, hi)
        win = float(rng.uniform(*window_s))
        th = v[2] * np.arange(0.0, win, dt)
        dx, dy = v[0] * np.cos(th) - v[1] * np.sin(th), v[0] * np.sin(th) + v[1] * np.cos(th)
        xy = np.vstack([[0.0, 0.0], np.c_[np.cumsum(dx), np.cumsum(dy)] * dt])
        if np.hypot(*xy[-1]) >= min_disp_m and (lim is None or np.all(np.abs(xy) <= lim)):
            return np.c_[xy, np.zeros(len(xy))], win
    raise RuntimeError("no command sample")


# ---- commands ----

STYLES: dict[str, dict[str, list[str]]] = {
    "goal": {
        "default": ["Walk over to the marked goal spot.", "Go to the goal marker and stop there.",
                    "Head to the goal area without falling over."],
        "fast": ["Get to the goal marker as fast as you can without falling.",
                 "Hurry over to the goal spot, but stay on your feet."],
        "careful": ["Walk carefully to the goal and keep your body steady.",
                    "Make your way to the goal marker slowly and steadily, no stumbling."]},
    "run": {  # run tasks always carry the fast-style time limit
        "fast": ["Run to the goal marker without falling.", "Sprint to the goal as fast as you can.",
                 "Run flat out to the goal marker without falling."]},
    "path": {
        "default": ["Follow the marked path to its end.", "Walk along the route to the end marker.",
                    "Trace the path on the ground and stop at its end."],
        "fast": ["Follow the marked path to its end as quickly as you can."],
        "careful": ["Follow the marked path carefully, keeping your body steady.",
                    "Walk the route slowly and steadily to its end."]},
    "path_run": {  # run clips always carry the fast-style time limit
        "fast": ["Run along the marked path to its end.", "Follow the route at a run and stop at its end."]},
    "step": {
        "default": ["Take a step over to the marked spot.", "Shift over onto the marker next to you."]},
    "hop": {
        "default": ["Hop forward onto the marked spot.", "Jump forward and land on the marker."]},
    "stand": {
        "default": ["Stand still and stay upright.", "Hold your position and keep your balance.",
                    "Stay where you are without falling over."]},
    "handstand": {
        "default": ["Lift your back legs and balance on your front legs.", "Do a handstand on your front legs."]},
    "footstand": {
        "default": ["Rear up and stand on your hind legs.", "Lift your front legs and balance on your back legs."]},
    "corridor": {
        "fast": ["Run down the corridor to the far end.", "Run down the corridor to the end as fast as you can.",
                 "Get past the walls and run to the end of the corridor."]},
    "gaps": {
        "default": ["Cross the platforms to the end of the course without falling in.",
                    "Make it to the far side, jumping over the gaps."]},
    "escape": {
        "default": ["Climb out of the bowl.", "Get out of the bowl you are standing in.",
                    "Find your way up and out of the basin."]},
    "fetch": {
        "default": ["Bring the ball to the target.", "Push the ball onto the target spot.",
                    "Fetch the ball and get it onto the target."]},
}


def first_command(key: str) -> str:
    # representative command of a command key (coverage tables)
    styles = STYLES[key]
    return styles["default" if "default" in styles else sorted(styles)[0]][0]


# ---- cards ----

@dataclass(frozen=True)
class Spec:
    family: str
    members: tuple[str, ...]  # registry members the task may use (HumanoidBench rule already applied)
    kind: str  # task kind in the source's vocabulary
    goal: str  # coarse goal type
    command: str  # key into STYLES
    dropped: tuple[str, ...] = ()


@dataclass
class Built:
    xml: str
    scene: Scene
    predicates: list[dict]
    nominal_s: float  # time a nominal-speed run needs
    info: dict = field(default_factory=dict)


def tests_for(b: Built, style: str) -> tuple[list[dict], list[dict], float]:
    # style-dependent predicates and graded terms on top of a built task
    horizon = SLACK * b.nominal_s + 5.0
    preds = [dict(d) for d in b.predicates]
    graded = [{"term": "time", "args": [], "good": b.nominal_s, "bad": horizon}]
    if style == "fast":
        # Task 27: never below the route time at a fraction of the member's feasible speed and yaw rate (t_feasible_s)
        t_lim = max(round(0.75 * b.nominal_s + 1.0, 2), round(float(b.info.get("t_feasible_s", 0.0)), 2))
        preds.append(pred("time_below", t_s=t_lim))
        horizon = max(horizon, t_lim + 5.0)  # Task 27: an episode can run to the limit (turn time can pass 2x nominal)
        # a success always beats t_lim, so the time term grades inside it
        graded = [{"term": "time", "args": [], "good": round(0.6 * t_lim, 2), "bad": t_lim}]
    if style == "careful":
        graded = [{"term": "tilt", "args": ["base"], "good": 0.1, "bad": 0.5},
                  {"term": "jerk", "args": ["base"], "good": 5.0, "bad": 50.0}]
    return preds, graded, horizon


def legged_cards(source: str, specs: dict[str, Spec], build: Callable[[TaskPublic], Built], n: int,
                 seed: int) -> list[TaskCard]:
    """n cards cycling through a seeded permutation of the translated tasks; scene rebuilt from TaskPublic."""
    if not specs:
        raise RuntimeError(f"{source}: no translated tasks (is the source installed?)")
    rng = np.random.default_rng(seed)
    names = sorted(specs)
    order = rng.permutation(len(names))
    out = []
    for j in range(n):
        task = names[int(order[j % len(names)])]
        sp = specs[task]
        style = N.pick(rng, sorted(STYLES[sp.command]))
        sseed = int(rng.integers(0, 2**31 - 1))
        rb = N.robot(sp.family, N.pick(rng, list(sp.members)), sseed)
        pub = TaskPublic(N.task_id(source, task, sseed), rb.family, rb, sseed, "", sp.goal)
        preds, graded, horizon = tests_for(build(pub), style)
        out.append(N.card(source, task, sseed, rb, N.pick(rng, STYLES[sp.command][style]), sp.goal, preds, graded,
                          horizon))
    return out


def family_counts(specs: dict[str, Spec]) -> dict[str, int]:
    out: dict[str, int] = {}
    for sp in specs.values():
        out[sp.family] = out.get(sp.family, 0) + 1
    return dict(sorted(out.items()))
