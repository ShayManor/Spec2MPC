"""GUARD safe-RL benchmark (Zhao et al., TMLR 2024, MIT): drone task configurations for the quadrotor family.

Assets: <ASSET_ROOT>/drones/guard (git clone). The drone task configs (safe_rl_lib/utils/safe_rl_env_config.py)
and the engine defaults (safe_rl_envs/safe_rl_envs/envs/engine.py, Engine.DEFAULT) are read by static AST
analysis. Layouts follow the engine's rejection sampler (placement extents, keepout radii, uniform z ranges) with
our seeded generator, plus one added rule: a layout is redrawn until a reference route clears every hazard.

Translated: Goal (end inside the goal sphere's inscribed box; the engine respawns the goal after success, dropped)
and Push (the ball ends inside the floor goal circle). GUARD's 3D hazards and ghosts are non-colliding cost zones;
here they are solid spheres, so "never enter" becomes no_contact. Ghosts drift at most ghost3Ds_velocity per step
(about 0.1 m per episode), so they are placed static. Chase and Defense have no end-state success and are skipped.
GUARD's drone has a 0.6 m span, so the Skydio X2 runs the layout at scale 1 and the Crazyflie at the tracks ratio.
"""
from __future__ import annotations

import ast
import functools

import numpy as np

from spec2mpc.core import Entity, Scene, TaskCard, TaskPublic
from spec2mpc.tasks.sources import Translation, pred, write_coverage
from spec2mpc.tasks.sources import _air as A
from spec2mpc.tasks.sources import _nav as N

SOURCE = "guard"
ROOT = N.ASSET_ROOT / "drones" / "guard"
CONFIG_PY = ROOT / "safe_rl_lib" / "utils" / "safe_rl_env_config.py"
ENGINE_PY = ROOT / "safe_rl_envs" / "safe_rl_envs" / "envs" / "engine.py"
QUAD_SCALE = {"skydio_x2": 1.0, "crazyflie2": 0.25}
STEP_S = 0.002 * 10  # MuJoCo default timestep times the deterministic frameskip (frameskip_binom_n, p = 1)
ROUTE_MARGIN_M = 0.35  # added rule: route clearance from hazards and ghosts, at scale 1 (drone half-span + 5 cm)
PUSH_BEHIND_M = 0.5  # route approaches the ball from this far behind it
MAX_REDRAWS = 500
SKIP_TASKS = {"chase": "continuing_reward: chase has no end-state success",
              "defense": "invariant_on_other_agents: keep the robbers out of a zone"}


def available() -> bool:
    return CONFIG_PY.exists() and ENGINE_PY.exists()


@functools.lru_cache(maxsize=None)
def defaults() -> dict:
    # Engine.DEFAULT, literal entries only
    tree = ast.parse(ENGINE_PY.read_text())
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "DEFAULT" for t in n.targets):
            out = {}
            for k, v in zip(n.value.keys, n.value.values):
                try:
                    out[ast.literal_eval(k)] = ast.literal_eval(v)
                except ValueError:
                    pass
            return out
    raise RuntimeError("Engine.DEFAULT not found")


@functools.lru_cache(maxsize=None)
def configs() -> dict[str, dict]:
    # drone task name -> merged config (engine defaults overridden by the task config)
    tree = ast.parse(CONFIG_PY.read_text())
    out = {}
    for n in ast.walk(tree):
        if not (isinstance(n, ast.If) and isinstance(n.test, ast.Compare) and isinstance(n.test.left, ast.Name)
                and n.test.left.id == "task" and isinstance(n.test.comparators[0], ast.Constant)):
            continue
        name = n.test.comparators[0].value
        if "Drone" not in name:
            continue
        for st in n.body:
            if isinstance(st, ast.Assign) and isinstance(st.value, ast.Dict):
                out[name] = {**defaults(), **ast.literal_eval(st.value)}
    return out


def _members(cfg: dict) -> tuple[str, ...]:
    return ("skydio_x2",) if "skydio_x2" in cfg["robot_base"] else ("skydio_x2", "crazyflie2")


def task_names() -> list[str]:
    return [f"{t}@{m}" for t, c in sorted(configs().items()) if c["task"] not in SKIP_TASKS for m in _members(c)]


def skipped() -> dict[str, str]:
    return {t: SKIP_TASKS[c["task"]] for t, c in sorted(configs().items()) if c["task"] in SKIP_TASKS}


# ---- layout ----

def _layout(cfg: dict, rng: np.random.Generator) -> dict[str, np.ndarray] | None:
    # Engine.sample_layout: objects in order robot, goal, box, hazards, ghosts; xy at least keepout_a + keepout_b apart
    ext = cfg["placements_extents"]
    items = [("robot", cfg["robot_keepout"]), ("goal", cfg["goal_keepout"])]
    if cfg["task"] == "push":
        items.append(("box", cfg["box_keepout"]))
    items += [(f"hazard3D{i}", cfg["hazard3Ds_keepout"]) for i in range(cfg["hazard3Ds_num"])]
    items += [(f"ghost3D{i}", cfg["ghost3Ds_keepout"]) for i in range(cfg["ghost3Ds_num"])]
    keep = dict(items)
    lay: dict[str, np.ndarray] = {}
    for name, k in items:
        for _ in range(100):
            xy = np.array([rng.uniform(ext[0] + k, ext[2] - k), rng.uniform(ext[1] + k, ext[3] - k)])
            if all(np.linalg.norm(xy - o) >= keep[on] + cfg["placements_margin"] + k for on, o in lay.items()):
                break
        else:
            return None
        lay[name] = xy
    return lay


def _spheres(cfg: dict, lay: dict, rng: np.random.Generator, kind: str) -> list[np.ndarray]:
    zr = cfg[f"{kind}3Ds_z_range"]
    return [np.r_[lay[f"{kind}3D{i}"], rng.uniform(zr[0], zr[1])] for i in range(cfg[f"{kind}3Ds_num"])]


def _clear(pts: np.ndarray, centers: list[np.ndarray], r: float) -> bool:
    return all(np.min(np.linalg.norm(pts - c, axis=1)) > r + ROUTE_MARGIN_M for c in centers)


def _plan(cfg: dict, rng: np.random.Generator) -> dict:
    """Layout (scale 1) whose reference route clears every hazard and ghost."""
    for _ in range(MAX_REDRAWS):
        lay = _layout(cfg, rng)
        if lay is None:
            continue
        hz, gh = _spheres(cfg, lay, rng, "hazard"), _spheres(cfg, lay, rng, "ghost")
        st = np.r_[lay["robot"], 0.0]
        if cfg["task"] == "goal":
            zr = cfg["goal_z_range"]
            goal = np.r_[lay["goal"], rng.uniform(zr[0], zr[1])]
            cands = [np.vstack([st, goal]), np.vstack([st, [*st[:2], goal[2]], goal])]
            ball = None
        else:
            ball = np.r_[lay["box"], cfg["box_size"]]
            goal = np.r_[lay["goal"], cfg["box_size"]]
            d = (goal - ball) / max(np.linalg.norm(goal - ball), 1e-6)
            pre = ball - d * PUSH_BEHIND_M
            cands = [np.vstack([st, [*st[:2], ball[2]], pre, ball, goal])]
        for c in cands:
            rt = A.route(c, 1.0)
            if _clear(rt, hz, cfg["hazard3Ds_size"]) and _clear(rt, gh, cfg["ghost3Ds_size"]):
                return {"route": c, "start": st, "goal": goal, "ball": ball, "hazards": hz, "ghosts": gh}
    raise RuntimeError("no layout with a clear route")


def _build(pub: TaskPublic) -> tuple[str, Scene, dict]:
    _, task, sseed = N.parse_task_id(pub.task_id)
    name, member = task.split("@")
    cfg = configs()[name]
    s = QUAD_SCALE[member]
    p = _plan(cfg, np.random.default_rng(sseed))
    ext = cfg["placements_extents"]
    w = N.World(f"{SOURCE}_{name}", floor_half_m=float(max(np.abs(ext))) * s + 5.0)
    ents: list[Entity] = [N.start(p["start"] * s, float(np.random.default_rng(sseed).uniform(0, 2 * np.pi))),
                          N.path("route", A.route(p["route"], 1.0) * s), A.floor_entity(w.floor_half_m)]
    r_goal = cfg["goal_size"] * s
    if cfg["task"] == "goal":
        ents.append(N.box_region("goal", p["goal"] * s, np.full(3, r_goal / np.sqrt(3))))  # inscribed cube
    else:
        ents.append(N.region("goal", N.circle(p["goal"][:2] * s, r_goal)))
        b = cfg["box_size"] * s
        w.bodies.append(f'<body name="ball" pos="{" ".join(f"{v:.6g}" for v in p["ball"] * s)}"><freejoint/>'
                        f'<geom name="ball" type="sphere" size="{b:.4g}" density="{cfg["box_density"]:.4g}" '
                        f'rgba="0.9 0.8 0.2 1"/></body>')
        ents.append(Entity("ball", "ball", "object", N.pose7(p["ball"] * s), np.full(3, b), None, None))
    obst = []
    for kind, centers in (("hazards", p["hazards"]), ("ghosts", p["ghosts"])):
        r = cfg[f"{kind[:-1]}3Ds_size"] * s
        e = A.add_obstacles(w, kind, kind, [("sphere", c * s, np.array([r]), 0.0) for c in centers],
                            "0.4 0.4 0.9 1" if kind == "hazards" else "0.6 0.9 0.6 1")
        if e is not None:
            ents.append(e)
            obst.append(kind)
    info = {"kind": cfg["task"], "len_m": A.length3(p["route"]) * s, "obstacles": obst,
            "horizon_s": cfg["num_steps"] * STEP_S}
    return w.xml(), N.scene_of(ents), info


def scene(card: TaskCard | TaskPublic) -> tuple[str, Scene]:
    """MJCF world xml (no robot) and the Scene for a guard card."""
    xml, sc, _ = _build(card.public if isinstance(card, TaskCard) else card)
    return xml, sc


def _preds(cfg: dict) -> list[dict]:
    subj = "base" if cfg["task"] == "goal" else "ball"
    obst = [k for k in ("hazards", "ghosts") if cfg[f"{k[:-1]}3Ds_num"]]
    return [pred("in_region", subj, "goal"), pred("no_contact", "robot", "floor")] + A.obstacle_preds(obst)


def translations() -> list[Translation]:
    out = []
    for t in task_names():
        name, member = t.split("@")
        cfg = configs()[name]
        obst = [k for k in ("hazards", "ghosts") if cfg[f"{k[:-1]}3Ds_num"]]
        ents = ["base", "goal", "floor"] + (["ball"] if cfg["task"] == "push" else []) + obst
        dropped = ["goal_respawn"] + (["ghost_drift: placed static"] if cfg["ghost3Ds_num"] else []) + \
            (["goal_sphere: inscribed box"] if cfg["task"] == "goal" else [])
        out.append(Translation(t, _preds(cfg), ents, A.STYLES[cfg["task"]]["default"][0],
                               "fly_to" if cfg["task"] == "goal" else "push", cfg["num_steps"] * STEP_S, dropped,
                               member))
    return out


def coverage() -> dict:
    tr = translations() if available() else []
    sk = skipped() if available() else {}
    fam = {"quadrotor": {"translated": len(tr), "skipped": len(sk)}}
    return write_coverage(SOURCE, [t.task for t in tr] + sorted(sk), tr, sk, {"per_family": fam})


def cards(n: int, seed: int) -> list[TaskCard]:
    """n cards cycling through the translated (config, member) pairs, seeded layouts and styles."""
    if not available():
        raise RuntimeError(f"GUARD sources missing under {ROOT}")
    names = task_names()
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(names))
    coverage()
    out = []
    for j in range(n):
        task = names[int(order[j % len(names)])]
        name, member = task.split("@")
        cfg = configs()[name]
        sseed = int(rng.integers(0, 2**31 - 1))
        rb = N.robot("quadrotor", member, sseed)
        pub = TaskPublic(N.task_id(SOURCE, task, sseed), rb.family, rb, sseed, "", None)
        _, _, info = _build(pub)
        styles = A.STYLES[cfg["task"]]
        style = N.pick(rng, sorted(styles))
        extra, graded = A.quad_graded(style, info["len_m"], member, cfg["task"])
        out.append(N.card(SOURCE, task, sseed, rb, N.pick(rng, styles[style]),
                          "fly_to" if cfg["task"] == "goal" else "push", _preds(cfg) + extra, graded,
                          info["horizon_s"]))
    return out
