"""Demonstrations for the VLA baseline: replay successful oracle programs (train split only) in MuJoCo with the
eval MPC (MjSimEnv / make_solver) and record, at dataset.VLA_HZ, a camera image, the robot qpos, the actuator command
the MPC applied, and the prompt. After the program ends, the MPC's own stop command (arms latch their servo
targets, legged robots plan the hold stage) runs for HOLD_S more and those frames are recorded too, so the demos
show the robot staying at the goal (state predicates are judged at the last step).

Data tooling: it reads oracle outputs (JSON files, no oracle import) and the cards. Output, one pair per (card, seed):
  <out>/episodes/<task_id with / as __>__s<seed>.json   meta, written last (its presence marks the pair done)
  <out>/episodes/<...>.npz                              images [T, IMG_PX, IMG_PX, 3] uint8, state [T, nq], actions [T, nu]
A replay rejected by `keep` gets a meta with kept=false and no npz. Resumable: finished pairs are skipped.

The image is a free camera per family (arms: over the shoulder at the table; ground robots: a chase camera along the
heading) with the perceived scene's paths drawn in, the same image CameraEnv gives the VLA at test time.

Usage (MUJOCO_GL=egl or osmesa):
  python -m spec2mpc.baselines.vla_v2.record --oracle-dir DIR --out DIR [--cards-dir data/v2/cards/train]
      [--n-per-card 2] [--shard i/n] [--keep-fn module:attr] [--exclude-ids FILE ...]
--keep-fn names a function (test, trace) -> dict with "success" (or bool) that a replay must pass; the caller picks
it (the data-side scorer), this module does not import one. --exclude-ids files list task ids (one per line) whose
oracle results are stale, e.g. cards regenerated after the oracle ran.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from spec2mpc.core import Entity, Episode, Program, RobotSpec, Scene, TaskCard, load_json
from spec2mpc.baselines.vla_v2.dataset import IMG_PX, embodiment, hold_steps, prompt_text
from spec2mpc.mpc.sampling.env import MjSimEnv
from spec2mpc.mpc.sampling.solver import TERMINAL

NONCOMMERCIAL = ("locomujoco", "scenarionet")  # never recorded (their demos must not reach HF)
GROUND = ("rover2d", "mobile_base", "mobile_manipulator", "kart", "quadruped", "humanoid")
# free camera per family: lookat offset in the base yaw frame (m), distance (m), elevation (deg), azimuth relative to
# the base heading (deg; 0 looks along the heading from behind)
CAMERA = {"arm": ((0.5, -0.15, 0.4), 1.5, -45.0, 195.0), "quadrotor": ((1.5, 0.0, 0.0), 4.0, -35.0, 0.0)}
CAMERA.update({f: ((2.5, 0.0, 0.0), 9.0, -70.0, 0.0) for f in GROUND})
CAMERA["mobile_manipulator"] = ((0.6, 0.0, 0.6), 3.5, -30.0, 210.0)  # close enough to see the arm and the objects
MAX_GEOM = 4000
HOLD_S = 2.0  # stop-and-hold padding after the program ends, s: four VLA chunks (HORIZON / VLA_HZ = 0.5 s each)

ReplayFn = Callable[[TaskCard, Program, int], tuple[Episode, dict]]


def _yaw(q: np.ndarray) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _draw(scn, entities: Iterable[Entity], ground: bool) -> None:
    # paths as green dots (sub-sampled) into the renderer's mjvScene; regions show as their scene sites
    import mujoco
    eye = np.eye(3).flatten()
    for e in entities:
        if e.kind == "path" and e.points is not None:
            pts = np.asarray(e.points)[:: max(1, len(e.points) // 40)]
            r = 0.06 if ground else 0.008
            items = [(mujoco.mjtGeom.mjGEOM_SPHERE, np.array([r, r, r]), p, np.array([0.1, 0.9, 0.2, 0.8], np.float32))
                     for p in pts]
        else:
            continue
        for typ, size, pos, rgba in items:
            if scn.ngeom >= scn.maxgeom:
                return
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], int(typ), size, np.asarray(pos, np.float64), eye, rgba)
            scn.ngeom += 1


class CameraEnv(MjSimEnv):
    """MjSimEnv whose observed scenes carry the VLA camera image (Scene.image [IMG_PX, IMG_PX, 3] uint8)."""

    _renderer = None
    _render_model = None

    def render(self, entities: Iterable[Entity] | None = None) -> np.ndarray:
        import mujoco
        if self._render_model is not self.m:
            # one renderer per process, freed in its own GL context: a renderer left to the garbage collector frees its
            # GL objects in whichever context is current and corrupts the live renderer's frames
            if CameraEnv._renderer is not None:
                if CameraEnv._renderer._gl_context:
                    CameraEnv._renderer._gl_context.make_current()
                CameraEnv._renderer.close()
            CameraEnv._renderer = mujoco.Renderer(self.m, IMG_PX, IMG_PX, max_geom=MAX_GEOM)
            CameraEnv._render_model = self.m
        base = next((e.pose for e in self.robot_frames() if e.id == "base"), np.r_[0, 0, 0, 1.0, 0, 0, 0])
        off, dist, elev, az = CAMERA[self.robot.family]
        yaw = _yaw(base[3:7])
        c, s = math.cos(yaw), math.sin(yaw)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = base[:3] + np.array([c * off[0] - s * off[1], s * off[0] + c * off[1], off[2]])
        cam.distance, cam.elevation, cam.azimuth = dist, elev, math.degrees(yaw) + az
        self._renderer.update_scene(self.d, camera=cam)
        ents = list(entities) if entities is not None else list(self._static)
        _draw(self._renderer.scene, ents, self.robot.family in GROUND)
        return self._renderer.render().copy()

    def observe(self) -> Scene:
        sc = super().observe()
        return Scene(sc.entities, self.render([e for e in sc.entities if e.kind in ("region", "path")]), sc.t_s)


class _Recorder:
    """Wraps the env's MPC: every `hold` control steps it records (image, qpos, command)."""

    def __init__(self, mpc, env: CameraEnv, hold: int):
        self._mpc, self._env, self._hold, self._k = mpc, env, hold, 0
        self.holding = False  # set for the stop-and-hold segment, which runs on the MPC's stop command
        self.images: list[np.ndarray] = []
        self.state: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []

    def __getattr__(self, name: str):
        return getattr(self._mpc, name)

    def step(self, qpos: np.ndarray, qvel: np.ndarray, scene: Scene) -> np.ndarray:
        u = self._mpc.step(qpos, qvel, scene)
        if (self.holding or self._mpc.status not in TERMINAL) and self._k % self._hold == 0:
            self.images.append(self._env.render())
            self.state.append(np.asarray(qpos, np.float32).copy())
            self.actions.append(np.asarray(u, np.float32).copy())
        self._k += 1
        return u


def _cat(a: dict, b: dict) -> dict:
    # trace a, then trace b that continues it on the same env: static entries from a, cumulative counters carried on
    out = dict(a)
    for k, v in b.items():
        if k.startswith(("entity_extent/", "entity_points/")):
            continue
        if k in ("energy_J", "floor_clips") and len(a[k]):
            v = v + a[k][-1]
        out[k] = np.concatenate([a[k], v])
    return out


def replay(card: TaskCard, program: Program, seed: int, hold_s: float = HOLD_S, mpc=None) -> tuple[Episode, dict]:
    # one closed loop of the eval MPC (or the given mpc, e.g. the one the oracle searched with) on the card's world,
    # then hold_s of its stop command once the program has finished
    # -> (episode with the trace through the hold, frames {images, state, actions, hold_from})
    pub = card.public
    env = CameraEnv(pub.robot, seed=seed)
    env.mpc = mpc
    env.reset(pub, seed)
    env.mpc = rec = _Recorder(env.mpc, env, hold_steps(pub.robot))
    ep = env.run_program(program, float(card.test.horizon_s))
    hold_from = len(rec.actions)
    # program finished or the world stalled for good (not cut off by the horizon)
    if hold_s > 0 and (rec.status in ("done", "timeout") or ep.status == "stalled"):
        rec.holding = True
        held = env.run_actions(lambda sc: rec.step(env.qpos(), env.qvel(), sc), hold_s)
        ep = Episode(ep.task_id, ep.executor, ep.programs, _cat(ep.trace, held.trace), ep.status, ep.wall_s)
    nq, nu = len(env.qpos()), len(env.map.act)
    frames = {"images": np.stack(rec.images) if rec.images else np.zeros((0, IMG_PX, IMG_PX, 3), np.uint8),
              "state": np.asarray(rec.state, np.float32).reshape(-1, nq),
              "actions": np.asarray(rec.actions, np.float32).reshape(-1, nu),
              "hold_from": np.int64(hold_from)}
    return ep, frames


def oracle_programs(oracle_dir: str | Path) -> dict[str, Program]:
    # task_id -> best program, for oracle records that succeeded
    out = {}
    for p in sorted(Path(oracle_dir).glob("*.json")):
        try:
            r = json.loads(p.read_text())
        except json.JSONDecodeError:  # a file mid-write on a mirror
            continue
        # Task 27: duplicate_of: another style of the task kept this program (run_oracle.py distinct)
        if r.get("status") == "ok" and (r.get("best_score") or {}).get("success") and r.get("best_program_json") \
                and not r.get("duplicate_of"):
            out[r["task_id"]] = Program.from_json(r["best_program_json"])
    return out


def _stem(task_id: str, seed: int) -> str:
    return f"{task_id.replace('/', '__')}__s{seed}"


def _atomic(path: Path, write: Callable[[Path], None]) -> None:
    tmp = path.with_name(".tmp-" + path.name)
    write(tmp)
    os.replace(tmp, path)


def demos(oracle_dir: str | Path, cards: Iterable[TaskCard], n_per_card: int, *, out_dir: str | Path = "data/v2/vla/r0",
          replay: ReplayFn = replay, keep: Callable[[TaskCard, Episode], bool] | None = None,
          log: Callable[[str], None] = print) -> Path:
    """Record n_per_card replays (seeds 0..n-1) of every successful oracle program on a train-split card; -> out_dir."""
    out = Path(out_dir)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    progs = oracle_programs(oracle_dir)
    for card in cards:
        pub = card.public
        if card.split != "train" or card.source in NONCOMMERCIAL or pub.task_id not in progs:
            continue
        for seed in range(n_per_card):
            stem = out / "episodes" / _stem(pub.task_id, seed)
            if stem.with_suffix(".json").exists():
                continue
            t0 = time.time()
            ep, fr = replay(card, progs[pub.task_id], seed)
            ok = len(fr["actions"]) > 0 and (keep is None or keep(card, ep))
            meta = {"task_id": pub.task_id, "seed": seed, "family": pub.family, "robot": pub.robot.name,
                    "embodiment": embodiment(pub.robot), "source": card.source, "command": pub.command,
                    "prompt": prompt_text(pub.command, pub.robot), "hold": hold_steps(pub.robot),
                    "status": ep.status, "n_frames": int(len(fr["actions"])),
                    "hold_frames": int(len(fr["actions"]) - fr.get("hold_from", len(fr["actions"]))), "kept": bool(ok),
                    "wall_s": round(time.time() - t0, 1)}
            if ok:
                _atomic(stem.with_suffix(".npz"), lambda p: np.savez_compressed(open(p, "wb"), **fr))
            _atomic(stem.with_suffix(".json"), lambda p: p.write_text(json.dumps(meta)))
            log(f"{pub.task_id} s{seed} {ep.status} frames={meta['n_frames']} kept={ok} {meta['wall_s']}s")
    return out


def _keep_from(spec: str | None) -> Callable[[TaskCard, Episode], bool] | None:
    if not spec:
        return None
    mod, attr = spec.split(":")
    fn = getattr(importlib.import_module(mod), attr)

    def keep(card: TaskCard, ep: Episode) -> bool:
        r = fn(card.test, ep.trace)
        return bool(r["success"] if isinstance(r, dict) else r)

    return keep


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cards-dir", default="data/v2/cards/train")
    ap.add_argument("--n-per-card", type=int, default=2)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--keep-fn", default=None)
    ap.add_argument("--exclude-ids", action="append", default=[])
    a = ap.parse_args(argv)
    i, n = (int(x) for x in a.shard.split("/"))
    skip = {x.strip() for f in a.exclude_ids for x in Path(f).read_text().split() if x.strip()}
    ids = set(oracle_programs(a.oracle_dir)) - skip
    paths = [p for p in sorted(Path(a.cards_dir).glob("*.json")) if p.stem.replace("__", "/") in ids
             or p.stem in ids]
    cards = (load_json(p) for k, p in enumerate(paths) if k % n == i)
    demos(a.oracle_dir, cards, a.n_per_card, out_dir=a.out, keep=_keep_from(a.keep_fn),
          log=lambda s: print(time.strftime("%H:%M:%S"), s, flush=True))


if __name__ == "__main__":
    main()
