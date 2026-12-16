"""dm_control suite and dm_control locomotion legged tasks (humanoid and quadruped families).

Source: <ASSET_ROOT>/src/dm_control (github google-deepmind/dm_control, Apache-2.0); never imported. The task
constants below are quoted from suite/{humanoid,humanoid_CMU,quadruped,dog}.py, locomotion/examples/
basic_{cmu_2019,rodent_2020}.py and locomotion/arenas/{corridors,bowl,floors}.py, and the scenes are rebuilt here
with the registry robot at the origin facing +x (source spawn offsets are applied to the scene instead).
Task names are <domain>_<task> for the suite and the example function names for locomotion.
Translations, all with not_fallen(robot):
  stand         stay in a home circle with the torso (humanoid) or base (quadruped) upright for the time limit
  walk/run/trot reach a goal at speed * window, the source speed capped at RUN_FACTOR * family nominal speed;
                straight ahead for quadrupeds (forward torso velocity), any heading for humanoids (centre-of-mass
                speed); run-speed tasks carry a time limit
  escape        leave the bowl heightfield: base in the ring past the heightfield half-size (escape reward bound)
  fetch         ball in the target circle (dog: the carry-in-mouth reward is dropped)
  run_walls     corridor with walls alternating sides; reach the finish band; route through the openings
  run_gaps      corridor of platforms over a pit; reach the finish band
  go_to_target  reach the target within the source's distance tolerance
Corridors are cut at a finish band GOAL_FRAC of the source length. The heightfield bumps are upsampled
bilinearly (the source uses a spline zoom).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from spec2mpc.core import Entity, TaskCard, TaskPublic
from spec2mpc.tasks.sources import Translation, pred, write_coverage
from spec2mpc.tasks.sources import _legged as L
from spec2mpc.tasks.sources import _nav as N

SOURCE = "dmcontrol"
ROOT = N.ASSET_ROOT / "src" / "dm_control" / "dm_control"
LICENSES = {"code": "Apache-2.0"}
RUN_FACTOR = 2.0
WINDOW_S = (4.0, 8.0)
GOAL_FRAC = (0.15, 0.3)  # finish band position as a fraction of the source corridor length
FINISH_BAND_M = 2.0
SIDE_WALL_H_M, WALL_THICK_M = 4.0, 0.16  # corridors.py _SIDE_WALL_HEIGHT, _WALL_THICKNESS
FIRST_PLATFORM_M = 6.0  # corridors.py: 3 * _CORRIDOR_X_PADDING
PIT_Z_M = -10.0  # gaps corridor: ground plane moved down
ESCAPE_RING_M = 10.0  # outer radius of the escape ring past the bowl
HFIELD_RES = 201
GOTO_HALF_M, GOTO_TOL_M, GOTO_MIN_M = 4.0, 1.0, 1.5  # floors.Floor size (8, 8) / 2, distance tolerance


@dataclass(frozen=True)
class Task:
    family: str
    kind: str  # source vocabulary: stand, walk, run, escape, fetch, corridor, gaps, go_to
    horizon_s: float  # source time limit
    speed_mps: float = 0.0  # move tasks
    params: tuple = ()  # task-specific constants (see _build)


TASKS: dict[str, Task] = {
    # suite/humanoid.py: _STAND_HEIGHT 1.4, _WALK_SPEED 1, _RUN_SPEED 10, time limit 25 s
    "humanoid_stand": Task("humanoid", "stand", 25.0),
    "humanoid_walk": Task("humanoid", "walk", 25.0, 1.0),
    "humanoid_run": Task("humanoid", "run", 25.0, 10.0),
    # suite/quadruped.py: _WALK_SPEED 0.5, _RUN_SPEED 5, time limit 20 s
    "quadruped_walk": Task("quadruped", "walk", 20.0, 0.5),
    "quadruped_run": Task("quadruped", "run", 20.0, 5.0),
    # escape: hfield size 30 30 5, bump scale 2 m, smoothness 0.15, radius clip 0.04
    "quadruped_escape": Task("quadruped", "escape", 20.0, params=(30.0, 5.0, 2.0, 0.15, 0.04)),
    # fetch: floor 15 m, spawns within 0.9 * floor, ball radius 0.15, target radius 0.4 at the arena centre
    "quadruped_fetch": Task("quadruped", "fetch", 20.0, params=(15.0, 0.15, 0.4, "robot_random")),
    # suite/dog.py: walk 1, trot 3, run 9 m/s, time limit 15 s; fetch ball 0.03 m from 0.75 * floor 10 m
    "dog_stand": Task("quadruped", "stand", 15.0),
    "dog_walk": Task("quadruped", "walk", 15.0, 1.0),
    "dog_trot": Task("quadruped", "run", 15.0, 3.0),
    "dog_run": Task("quadruped", "run", 15.0, 9.0),
    "dog_fetch": Task("quadruped", "fetch", 15.0, params=(10.0, 0.03, 0.1, "robot_at_target")),
    # basic_cmu_2019.py: corridor width 10, length 100, spawn x 0.5, target velocity 3 m/s, time limit 30 s
    "cmu_humanoid_run_walls": Task("humanoid", "corridor", 30.0, 3.0,
                                   params=(10.0, 100.0, 0.5, "walls", 4.0, (1.0, 7.0), 3.0)),
    "cmu_humanoid_run_gaps": Task("humanoid", "gaps", 30.0, 3.0,
                                  params=(10.0, 100.0, 0.5, "gaps", (0.3, 2.5), (0.5, 1.25))),
    "cmu_humanoid_go_to_target": Task("humanoid", "go_to", 30.0),
    # basic_rodent_2020.py: bowl hfield 6 6 0.5 (bump 0.2 m, smoothness 0.5, radius clip 0.1), time limit 20 s;
    # gaps corridor width 2, length 40, platforms 0.4-0.8 m, gaps 0.05-0.2 m, spawn x 5, 1 m/s, 30 s
    "rodent_escape_bowl": Task("quadruped", "escape", 20.0, params=(6.0, 0.5, 0.2, 0.5, 0.1)),
    "rodent_run_gaps": Task("quadruped", "gaps", 30.0, 1.0, params=(2.0, 40.0, 5.0, "gaps", (0.4, 0.8), (0.05, 0.2))),
}
KINDS = {"stand": "stand", "walk": "walk", "run": "run", "escape": "escape", "fetch": "fetch", "corridor": "run",
         "gaps": "run", "go_to": "walk"}  # HumanoidBench-rule kind of each translation
SKIPPED: dict[str, str] = {
    "humanoid_run_pure_state": "duplicate_variant: humanoid_run with state observations",
    "humanoid_CMU_stand": "duplicate_variant: humanoid_stand on the CMU body",
    "humanoid_CMU_walk": "duplicate_variant: humanoid_walk on the CMU body",
    "humanoid_CMU_run": "duplicate_variant: humanoid_run on the CMU body",
    "cmu_humanoid_maze_forage": "no_predicate: collect every target in a maze (no visit-all predicate)",
    "cmu_humanoid_heterogeneous_forage": "no_predicate: collect targets of one type (no visit-all predicate)",
    "cmu_humanoid_tracking": "no_predicate: whole-body mocap pose tracking",
    "rodent_maze_forage": "no_predicate: collect every target in a maze (no visit-all predicate)",
    "rodent_two_touch": "no_predicate: touch two targets in order (no sequence predicate)",
    "soccer": "multi_agent: team soccer",
}
COMMANDS = {"stand": "stand", "walk": "goal", "run": "run", "escape": "escape", "fetch": "fetch",
            "corridor": "corridor", "gaps": "gaps", "go_to": "goal"}
GOALS = {"stand": "stand", "walk": "walk_to", "run": "walk_to", "escape": "walk_to", "fetch": "push",
         "corridor": "walk_to", "gaps": "walk_to", "go_to": "walk_to"}
DROPPED = {
    "stand": ("stand_height: approximated by not_fallen and an upright torso",),
    "walk": ("move_speed_reward: approximated by reaching a goal at speed * window",),
    "run": ("move_speed_reward: approximated by a goal at capped speed * window and a time limit",),
    "escape": ("random_initial_orientation: the robot starts upright",),
    "fetch": ("reach_then_fetch shaping: only the ball on the target is checked",),
    "corridor": ("target_velocity_reward: approximated by reaching the finish band with a time limit",),
    "gaps": ("target_velocity_reward: approximated by reaching the finish band",),
    "go_to": (),
}


def available() -> bool:
    return ROOT.exists()


def _spec(name: str, t: Task) -> L.Spec:
    dropped = DROPPED[t.kind] + (("carry_in_mouth: the ball only has to reach the target",)
                                 if name == "dog_fetch" else ())
    return L.Spec(t.family, L.members_for(t.family, KINDS[t.kind]), KINDS[t.kind], GOALS[t.kind],
                  COMMANDS[t.kind], dropped)


SPECS: dict[str, L.Spec] = {k: _spec(k, t) for k, t in TASKS.items()}


def _bowl(rng: np.random.Generator, half_m: float, height_m: float, bump_m: float, smooth: float,
          r_clip: float) -> np.ndarray:
    # suite/quadruped.py Escape and locomotion/arenas/bowl.py: sinusoidal bowl times smooth random bumps, m
    g = np.linspace(-1, 1, HFIELD_RES)
    radius = np.clip(np.hypot(*np.meshgrid(g, g)), r_clip, 1)
    bowl = 0.5 - np.cos(2 * np.pi * radius) / 2
    n = int(2 * half_m / bump_m)
    return height_m * bowl * L.upsample(rng.uniform(smooth, 1, (n, n)), HFIELD_RES)


def _move(t: Task, fam: str, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    # goal xy and distance for a move task
    v = min(t.speed_mps, RUN_FACTOR * L.v_nom_mps(fam))
    d = v * rng.uniform(*WINDOW_S)
    a = 0.0 if fam == "quadruped" else rng.uniform(-np.pi, np.pi)
    return d * np.array([np.cos(a), np.sin(a)]), float(d)


def _box(w: N.World, ents: list[Entity], eid: str, label: str, size: list[float], pos: list[float],
         rgba: str = "0.6 0.6 0.6 1") -> None:
    # Task 27: one fixture entity per box geom ("<entity>:0"), so no solid box around a whole arena encloses the robot
    w.geom(f"{eid}:0", "box", size, pos, rgba=rgba)
    ents.append(Entity(eid, label, "fixture", N.pose7(pos), np.array(size, np.float64), None, None))


def _corridor(w: N.World, t: Task, rng: np.random.Generator, ents: list[Entity]) -> tuple[np.ndarray, float]:
    # walls or gaps corridor shifted so the source spawn is at the origin -> (route [M, 3], finish x)
    width, length, spawn_x, kind = t.params[:4]
    x_goal = rng.uniform(*GOAL_FRAC) * length - spawn_x
    x_end = x_goal + FINISH_BAND_M + 2.0
    for k, y in enumerate((width / 2, -width / 2)):  # side walls
        _box(w, ents, f"sides_{k}", "corridor wall", [(x_end + spawn_x) / 2 + 1, WALL_THICK_M / 2, SIDE_WALL_H_M / 2],
             [(x_end - spawn_x) / 2, y, SIDE_WALL_H_M / 2])
    route = [[0.0, 0.0]]
    if kind == "walls":
        gap, w_rng, h = t.params[4:]
        x, side, k = gap - 2.0 - spawn_x, 0, 0  # include_initial_padding False: first wall at gap - padding
        while x < x_goal:
            ww = rng.uniform(*w_rng)
            side = 1 - side  # swap_wall_side
            yc = (2 * side - 1) * (width - ww) / 2
            _box(w, ents, f"walls_{k}", "wall", [WALL_THICK_M / 2, ww / 2, h / 2], [x, yc, h / 2], "0.7 0.5 0.3 1")
            route.append([x, -(2 * side - 1) * ww / 2])  # centre of the opening
            x += gap
            k += 1
    else:
        plat_rng, gap_rng = t.params[4:]
        x, k = FIRST_PLATFORM_M, 0
        # start platform [0, 6] m in the source frame, padded 4 m behind the spawn. Task 27: platforms are ground
        # (no entity, no ":" in the name, so contacts log as "world"); only the side walls are obstacles
        w.geom("platforms_0", "box", [x / 2 + 2.0, width / 2, WALL_THICK_M], [x / 2 - 2.0 - spawn_x, 0, -WALL_THICK_M])
        while x < x_end + spawn_x:
            pl = rng.uniform(*plat_rng)
            k += 1
            w.geom(f"platforms_{k}", "box", [pl / 2, width / 2, WALL_THICK_M], [x + pl / 2 - spawn_x, 0, -WALL_THICK_M])
            x += pl + rng.uniform(*gap_rng)
    route.append([x_goal + FINISH_BAND_M / 2, 0.0])
    r = np.asarray(route)
    return np.c_[r, np.zeros(len(r))], float(x_goal)


def _build(pub: TaskPublic) -> L.Built:
    _, task, sseed = N.parse_task_id(pub.task_id)
    t = TASKS[task]
    fam = pub.family
    rng = np.random.default_rng(sseed)
    v = L.v_nom_mps(fam)
    w = N.World(f"{SOURCE}_{task}", floor_half_m=60.0)
    floor = None
    ents: list[Entity] = [N.start([0, 0, 0], 0.0)]
    preds = [pred("not_fallen", "robot")]
    hz = L.stand_height_m(fam, pub.robot.name)  # goal regions sit at the standing base height (3D UNTIL dist_below)
    if t.kind == "stand":
        ents.append(N.region("home", N.circle(np.zeros(2), L.GOAL_R_M), z=hz))
        up = "torso" if fam == "humanoid" else "base"
        preds = [pred("in_region", "base", "home"), pred("upright", up, tol_rad=L.TILT_TOL_RAD)] + preds
        return L.Built(w.xml(), N.scene_of(ents), preds, t.horizon_s)
    if t.kind in ("walk", "run", "go_to"):
        if t.kind == "go_to":
            for _ in range(100):
                g = rng.uniform(-GOTO_HALF_M, GOTO_HALF_M, 2) - rng.uniform(-GOTO_HALF_M, GOTO_HALF_M, 2)
                if np.hypot(*g) >= GOTO_MIN_M:
                    break
            goal, d, r = g, float(np.hypot(*g)), GOTO_TOL_M
        else:
            (goal, d), r = _move(t, fam, rng), L.GOAL_R_M
        pts = np.c_[np.linspace([0, 0], goal, 10), np.zeros(10)]
        ents += [N.region("goal", N.circle(goal, r), z=hz), N.path("route", pts)]
        return L.Built(w.xml(), N.scene_of(ents), [pred("in_region", "base", "goal")] + preds, d / v)
    if t.kind == "escape":
        half, height, bump, smooth, r_clip = t.params
        elev = _bowl(rng, half, height, bump, smooth, r_clip)
        c = float(elev[HFIELD_RES // 2, HFIELD_RES // 2])
        floor = (L.hfield_floor(w, elev, half, -c) +
                 w._g("ground", "plane", [half + ESCAPE_RING_M + 5, half + ESCAPE_RING_M + 5, 0.1], [0, 0, -c]))
        ents.append(Entity("floor", "bowl terrain", "fixture", N.pose7([0, 0, 0]),
                           np.array([half, half, height]), None, None))
        a = rng.uniform(-np.pi, np.pi)
        u = np.array([np.cos(a), np.sin(a)])
        pts = np.c_[np.linspace([0, 0], (half + 1.0) * u, 12), np.zeros(12)]
        ring = Entity("goal", "goal", "region", N.pose7([0, 0, hz]), np.array([half + ESCAPE_RING_M] * 2 + [0.5]),
                      L.annulus(half, half + ESCAPE_RING_M), None)
        ents += [ring, N.path("route", pts)]
        return L.Built(w.xml(floor), N.scene_of(ents), [pred("in_region", "base", "goal")] + preds,
                       (half + 1.0) / v)
    if t.kind == "fetch":
        arena, ball_r, target_r, mode = t.params
        if mode == "robot_random":  # robot and ball uniform within 0.9 * floor, target at the arena centre
            centre = -rng.uniform(-0.9 * arena, 0.9 * arena, 2)
            ball = centre + rng.uniform(-0.9 * arena, 0.9 * arena, 2)
        else:  # dog: target under the robot, ball rolled in from 0.75 * floor
            a = rng.uniform(0, 2 * np.pi)
            centre, ball = np.zeros(2), 0.75 * arena * np.array([np.sin(a), np.cos(a)])
        walls: list[Entity] = []
        for k, (dx, dy, hx, hy) in enumerate([(1, 0, 0.5, arena), (-1, 0, 0.5, arena), (0, 1, arena, 0.5),
                                              (0, -1, arena, 0.5)]):
            _box(w, walls, f"arena_walls_{k}", "arena wall", [hx, hy, 0.5],
                 [centre[0] + dx * (arena + 0.5), centre[1] + dy * (arena + 0.5), 0.5])
        w.bodies.append(f'<body name="ball" pos="{ball[0]:.6g} {ball[1]:.6g} {ball_r:.4g}"><freejoint/>'
                        f'<geom name="ball" type="sphere" size="{ball_r:.4g}" mass="0.2" rgba="0.9 0.9 0.2 1"/>'
                        f'</body>')
        ents += [Entity("ball", "ball", "object", N.pose7([ball[0], ball[1], ball_r]), np.full(3, ball_r), None,
                        None),
                 N.region("target", N.circle(centre, target_r))]
        ents += walls
        pts = np.array([[0, 0, 0], [ball[0], ball[1], 0], [centre[0], centre[1], 0]], np.float64)
        ents.append(N.path("route", pts))
        return L.Built(w.xml(), N.scene_of(ents), [pred("in_region", "ball", "target")] + preds,
                       N.arclen(pts) / v)
    # corridors
    pts, x_goal = _corridor(w, t, rng, ents)
    width = t.params[0]
    if t.kind == "gaps":
        floor = w._g("floor", "plane", [200, 200, 0.1], [0, 0, PIT_Z_M], rgba="0.2 0.2 0.2 1")
    ents += [N.region("goal", N.rect(np.array([x_goal + FINISH_BAND_M / 2, 0.0]), FINISH_BAND_M / 2, width / 2,
                                     0.0), z=hz), N.path("route", pts)]
    return L.Built(w.xml(floor), N.scene_of(ents), [pred("in_region", "base", "goal")] + preds,
                   N.arclen(pts) / v)


def scene(card: TaskCard | TaskPublic):
    """MJCF world xml (no robot) and the Scene for a dmcontrol card."""
    b = _build(card.public if isinstance(card, TaskCard) else card)
    return b.xml, b.scene


def translations() -> list[Translation]:
    out = []
    for k, t in sorted(TASKS.items()):
        sp = SPECS[k]
        if t.kind == "stand":
            up = "torso" if t.family == "humanoid" else "base"
            preds, ents = [pred("in_region", "base", "home"), pred("upright", up, tol_rad=L.TILT_TOL_RAD)], \
                ["base", "home", up]
        elif t.kind == "fetch":
            preds, ents = [pred("in_region", "ball", "target")], ["ball", "target"]
        else:
            preds, ents = [pred("in_region", "base", "goal")], ["base", "goal"]
        out.append(Translation(k, preds + [pred("not_fallen", "robot")], ents, L.first_command(sp.command), sp.goal,
                               L.SLACK * t.horizon_s + 5.0, list(sp.dropped), sp.members[0]))
    return out


def coverage() -> dict:
    return write_coverage(SOURCE, sorted(TASKS) + sorted(SKIPPED), translations(), SKIPPED, {
        "licenses": LICENSES, "families": L.family_counts(SPECS),
        "members": {k: list(sp.members) for k, sp in sorted(SPECS.items())}})


def cards(n: int, seed: int) -> list[TaskCard]:
    """n cards cycling through the translated dm_control tasks, scenes sampled per card."""
    if not available():
        raise RuntimeError(f"dm_control source missing under {ROOT}")
    coverage()
    return L.legged_cards(SOURCE, SPECS, _build, n, seed)
