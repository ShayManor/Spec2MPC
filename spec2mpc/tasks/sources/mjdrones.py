"""MuJoCo-Drones-Gym (Tayal 2026, arXiv 2606.08039, MIT): single-drone aviaries for the quadrotor family.

Assets: <ASSET_ROOT>/drones/MuJoCo-drones-gym (git clone). Task constants (target height, gate list, gate radius,
start positions, episode lengths) are read from multi_drone_mujoco/envs/*.py by static AST analysis. The obstacle
layouts are the source's procedural types (wrappers/obstacles.py: forest, urban, indoor, random, gates) rebuilt
here with the same ranges, plus one rule the source lacks: obstacles keep a margin from the route, so every layout
is flyable. Random-clutter obstacles keep only their yaw.

Translated: HoverAviary (end in a box around the target, level, no floor or obstacle contact) and RaceAviary (one
lap: pass the first four gates without touching them and end inside the fifth gate's opening, since the sixth sits
right above the start and would make the lap a short climb; gate order, the sixth gate, and the second lap are
dropped conjuncts, the route through the gate centers carries the order). Each task runs with every
obstacle type and on both quadrotor members, the arena scaled per member.
"""
from __future__ import annotations

import functools

import numpy as np

from spec2mpc.core import Entity, Scene, TaskCard, TaskPublic
from spec2mpc.tasks.sources import Translation, pred, write_coverage
from spec2mpc.tasks.sources import _air as A
from spec2mpc.tasks.sources import _nav as N

SOURCE = "mjdrones"
ROOT = N.ASSET_ROOT / "drones" / "MuJoCo-drones-gym"
ENVS = ROOT / "multi_drone_mujoco" / "envs"
QUAD_SCALE = {"crazyflie2": 1.0, "skydio_x2": 4.0}  # source arenas are Crazyflie-sized
OBSTACLE_TYPES = ("none", "forest", "urban", "indoor", "random", "gates")
RACE_OBSTACLES = ("none", "forest", "urban", "indoor", "random")  # gate layout clashes with the race gates
ARENA = (3.0, 3.0, 2.5)  # ObstacleConfig defaults: arena_size, num_obstacles, min_spacing, safe_zone_radius
N_OBST, MIN_SPACING_M, SAFE_ZONE_M = 20, 0.3, 0.5
ROUTE_MARGIN_M = 0.25  # added rule: obstacle clearance from the route, at scale 1
HOVER_BOX_M = 0.1  # half-size of the hover target box (FlyThroughAviary waypoint radius)
UPRIGHT_TOL_RAD = 0.15
GATE_BAR_M = 0.03  # gate bar half-thickness, as in the source gate obstacles
RACE_FINISH_GATE = 4  # 0-based; the sixth gate sits right above the start, so the lap ends at the fifth
SKIPPED = {
    "FlyThroughAviary": "waypoint_order: the last waypoint sits right above the start, so without visit order the "
                        "task collapses to a short climb",
    "VelocityAviary": "velocity_tracking: no velocity-tracking predicate",
    "MultiHoverAviary": "multi_agent: several controlled drones",
    "FormationAviary": "multi_agent: several controlled drones",
    "MultiAgentAviary": "multi_agent: several controlled drones",
}
MEMBERS = ("crazyflie2", "skydio_x2")


def available() -> bool:
    return (ENVS / "hover_aviary.py").exists() and (ENVS / "race_aviary.py").exists()


@functools.lru_cache(maxsize=None)
def consts() -> dict[str, dict]:
    hv = A.class_consts(str(ENVS / "hover_aviary.py"), "HoverAviary")
    rc = A.class_consts(str(ENVS / "race_aviary.py"), "RaceAviary")
    return {
        "hover": {"target": np.array([0.0, 0.0, float(hv["arg:target_height"])]),
                  "start": np.asarray(hv["local:initial_xyzs"], np.float64).reshape(-1, 3)[0],
                  "episode_s": float(hv["EPISODE_LEN_SEC"])},
        "race": {"gates": np.asarray(rc["GATES"], np.float64), "gate_r": float(rc["arg:gate_radius"]),
                 "start": np.asarray(rc["local:initial_xyzs"], np.float64).reshape(-1, 3)[0],
                 "episode_s": float(rc["EPISODE_LEN_SEC"])},
    }


def task_names() -> list[str]:
    out = [f"HoverAviary+{o}@{m}" for o in OBSTACLE_TYPES for m in MEMBERS]
    return out + [f"RaceAviary+{o}@{m}" for o in RACE_OBSTACLES for m in MEMBERS]


def _parse(task: str) -> tuple[str, str, str]:
    env, rest = task.split("+")
    obst, member = rest.split("@")
    return env, obst, member


# ---- obstacle layouts (source ranges, scale 1) ----

def _gen(kind: str, rng: np.random.Generator, spawn: np.ndarray, rt: np.ndarray) -> list[tuple]:
    xh, yh, zh = ARENA
    out: list[tuple] = []
    placed: list[np.ndarray] = []

    def ok(typ: str, c: np.ndarray, size: np.ndarray) -> bool:
        if np.linalg.norm(c[:2] - spawn[:2]) < SAFE_ZONE_M:
            return False
        if any(np.linalg.norm(c[:2] - p[:2]) < MIN_SPACING_M for p in placed):
            return False
        return A.clear_of(typ, c, size, rt, ROUTE_MARGIN_M)

    def place(typ: str, c: np.ndarray, size: np.ndarray, yaw: float = 0.0) -> None:
        if ok(typ, c, size):
            out.append((typ, c, size, yaw))
            placed.append(c)

    if kind == "forest":
        for _ in range(N_OBST * 20):
            if len(out) >= N_OBST:
                break
            x, y = rng.uniform(-xh, xh), rng.uniform(-yh, yh)
            r, h = rng.uniform(0.03, 0.12), rng.uniform(0.5, zh)
            place("cylinder", np.array([x, y, h / 2]), np.array([r, h / 2]))
    elif kind == "urban":
        for _ in range(N_OBST * 20):
            if len(out) >= N_OBST:
                break
            x, y = rng.uniform(-xh, xh), rng.uniform(-yh, yh)
            sx, sy, sz = rng.uniform(0.1, 0.5), rng.uniform(0.1, 0.5), rng.uniform(0.3, zh)
            place("box", np.array([x, y, sz / 2]), np.array([sx, sy, sz / 2]))
    elif kind == "indoor":
        t = 0.05
        out += [("box", np.array([xh, 0, zh / 2]), np.array([t, yh, zh / 2]), 0.0),
                ("box", np.array([-xh, 0, zh / 2]), np.array([t, yh, zh / 2]), 0.0),
                ("box", np.array([0, yh, zh / 2]), np.array([xh, t, zh / 2]), 0.0),
                ("box", np.array([0, -yh, zh / 2]), np.array([xh, t, zh / 2]), 0.0),
                ("box", np.array([0, 0, zh]), np.array([xh, yh, t]), 0.0)]
        placed += [o[1] for o in out]
        n_in = N_OBST - 5
        for _ in range(n_in * 20):
            if len(out) - 5 >= n_in:
                break
            x, y = rng.uniform(-xh * 0.8, xh * 0.8), rng.uniform(-yh * 0.8, yh * 0.8)
            k = rng.choice(["table", "column", "shelf"])
            if k == "table":
                sx, sy, sz = rng.uniform(0.2, 0.5), rng.uniform(0.2, 0.5), rng.uniform(0.3, 0.8)
                place("box", np.array([x, y, sz / 2]), np.array([sx, sy, sz / 2]))
            elif k == "column":
                place("cylinder", np.array([x, y, zh / 2]), np.array([rng.uniform(0.05, 0.15), zh / 2]))
            else:
                sx = rng.uniform(0.1, 0.3)
                place("box", np.array([x, y, rng.uniform(0.5, zh * 0.8)]), np.array([sx, 0.05, 0.15]))
    elif kind == "random":
        for _ in range(N_OBST * 20):
            if len(out) >= N_OBST:
                break
            c = np.array([rng.uniform(-xh, xh), rng.uniform(-yh, yh), rng.uniform(0.1, zh)])
            g = rng.choice(["box", "cylinder", "sphere"])
            size = (rng.uniform(0.05, 0.25, 3) if g == "box" else
                    np.array([rng.uniform(0.03, 0.15), rng.uniform(0.1, 0.4)]) if g == "cylinder" else
                    np.array([rng.uniform(0.05, 0.2)]))
            yaw = float(rng.uniform(-0.5, 0.5, 3)[2])
            place(str(g), c, size, yaw)
    elif kind == "gates":
        n = min(N_OBST, 10)
        for i in range(n):  # floor-standing gate frames on a circle (two pillars and a top bar)
            a = 2 * np.pi * i / n
            rad = min(xh, yh) * 0.6
            cx, cy = rad * np.cos(a), rad * np.sin(a)
            gh, gw, th = rng.uniform(0.8, 1.5), rng.uniform(0.4, 0.8), 0.03
            yaw = a + np.pi / 2
            d = np.array([np.cos(yaw), np.sin(yaw)]) * gw / 2
            for c, size in [(np.array([cx + d[0], cy + d[1], gh / 2]), np.array([th, th, gh / 2])),
                            (np.array([cx - d[0], cy - d[1], gh / 2]), np.array([th, th, gh / 2])),
                            (np.array([cx, cy, gh]), np.array([th, gw / 2, th]))]:
                if A.clear_of("box", c, size, rt, ROUTE_MARGIN_M):
                    out.append(("box", c, size, yaw))
    return out


# ---- scenes ----

def _gate_yaws(rt: np.ndarray) -> list[float]:
    # gate k at rt[k + 1]; normal along the direction from the previous to the next point
    return [float(np.arctan2(*(rt[k + 2] - rt[k])[1::-1])) for k in range(len(rt) - 2)]


def _build(pub: TaskPublic) -> tuple[str, Scene, dict]:
    _, task, sseed = N.parse_task_id(pub.task_id)
    env, obst, member = _parse(task)
    s = QUAD_SCALE[member]
    rng = np.random.default_rng(sseed)
    c = consts()
    ents: list[Entity] = []
    w = N.World(f"{SOURCE}_{env}_{obst}", floor_half_m=float(max(ARENA[:2]) * s + 10.0))
    if env == "HoverAviary":
        st, tgt = c["hover"]["start"], c["hover"]["target"]
        pts = np.vstack([st, tgt])
        ents.append(N.box_region("goal", tgt * s, np.full(3, HOVER_BOX_M * s)))
        info = {"kind": "hover", "len_m": A.length3(pts) * s, "gates": [], "horizon_s": c["hover"]["episode_s"]}
    else:
        st, gates = c["race"]["start"], c["race"]["gates"]
        pts = np.vstack([st, gates, gates[-1] + (gates[-1] - gates[-2]) * 0.5])
        yaws = _gate_yaws(pts)
        h = c["race"]["gate_r"] * s
        gids = []
        n = RACE_FINISH_GATE  # the course ends inside this gate's opening
        for k, (g, yaw) in enumerate(zip(gates[:n] * s, yaws[:n])):
            ents.append(A.gate(w, f"gate_{k}", f"gate {k + 1}", g, yaw, h, GATE_BAR_M * s))
            gids.append(f"gate_{k}")
        ents.append(Entity("finish", "finish gate", "region", N.pose7(gates[n] * s, yaws[n]), np.full(3, h), None,
                           None))
        pts = pts[:n + 2]
        info = {"kind": "course", "len_m": A.length3(pts) * s, "gates": gids, "horizon_s": c["race"]["episode_s"]}
    rt = A.route(pts, 1.0)
    obs = [(t, cc * s, sz * s, yaw) for t, cc, sz, yaw in _gen(obst, rng, st, rt)]
    ob = A.add_obstacles(w, "obstacles", "obstacles", obs)
    ents = [N.start(st * s, 0.0), N.path("route", rt * s), A.floor_entity(w.floor_half_m)] + ents
    if ob is not None:
        ents.append(ob)
    info["obstacles"] = ob is not None
    return w.xml(), N.scene_of(ents), info


def scene(card: TaskCard | TaskPublic) -> tuple[str, Scene]:
    """MJCF world xml (no robot) and the Scene for a mjdrones card."""
    xml, sc, _ = _build(card.public if isinstance(card, TaskCard) else card)
    return xml, sc


def _base_preds(info: dict) -> list[dict]:
    if info["kind"] == "hover":
        preds = [pred("in_region", "base", "goal"), pred("upright", "base", tol_rad=UPRIGHT_TOL_RAD)]
    else:
        preds = [pred("in_region", "base", "finish")] + A.obstacle_preds(info["gates"])
    preds.append(pred("no_contact", "robot", "floor"))
    return preds + (A.obstacle_preds(["obstacles"]) if info["obstacles"] else [])


@functools.lru_cache(maxsize=None)
def _nominal(member: str):
    return N.robot("quadrotor", member, None)


def _info(task: str) -> dict:
    member = _parse(task)[2]
    pub = TaskPublic(N.task_id(SOURCE, task, 0), "quadrotor", _nominal(member), 0, "", None)
    return _build(pub)[2]


def translations() -> list[Translation]:
    out = []
    for t in task_names():
        env, _, member = _parse(t)
        info = _info(t)
        dropped = (["altitude_ceiling"] if env == "HoverAviary" else
                   ["gate_order: route only", "sixth_gate", "second_lap", "finish_gate_frame"])
        ents = ["base", "goal" if info["kind"] == "hover" else "finish", "floor"] + info["gates"] + \
            (["obstacles"] if info["obstacles"] else [])
        out.append(Translation(t, _base_preds(info), ents, A.STYLES[info["kind"]]["default"][0],
                               "hover" if info["kind"] == "hover" else "fly_course", info["horizon_s"], dropped,
                               member))
    return out


def coverage() -> dict:
    tr = translations() if available() else []
    total = [t.task for t in tr] + sorted(SKIPPED)
    fam = {"quadrotor": {"translated": len(tr), "skipped": len(SKIPPED)}}
    return write_coverage(SOURCE, total, tr, dict(SKIPPED), {"per_family": fam, "obstacle_types": list(OBSTACLE_TYPES)})


def cards(n: int, seed: int) -> list[TaskCard]:
    """n cards cycling through the translated (task, obstacle type, member) triples, seeded layouts and styles."""
    if not available():
        raise RuntimeError(f"MuJoCo-Drones-Gym sources missing under {ROOT}")
    names = task_names()
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(names))
    coverage()
    out = []
    for j in range(n):
        task = names[int(order[j % len(names)])]
        _, _, member = _parse(task)
        sseed = int(rng.integers(0, 2**31 - 1))
        rb = N.robot("quadrotor", member, sseed)
        pub = TaskPublic(N.task_id(SOURCE, task, sseed), rb.family, rb, sseed, "", None)
        _, _, info = _build(pub)
        styles = A.STYLES[info["kind"]]
        style = N.pick(rng, sorted(styles))
        extra, graded = A.quad_graded(style, info["len_m"], member, info["kind"])
        goal = "hover" if info["kind"] == "hover" else "fly_course"
        out.append(N.card(SOURCE, task, sseed, rb, N.pick(rng, styles[style]), goal, _base_preds(info) + extra,
                          graded, info["horizon_s"]))
    return out
