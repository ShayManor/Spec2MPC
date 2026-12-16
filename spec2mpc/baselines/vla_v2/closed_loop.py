"""VLA3: demos and closed-loop eval for the pi0.5 VLA baseline, on the release check's plant and episode rules.

record: replay an approved oracle program exactly as the release check does (replay_t24.py: spec2mpc.oracle.batch
run_episode with eval_plan's Batcher for non-legged robots; ctrep.py: HierMPC on the CPU for legged robots), in a
CameraEnv, and record every FRAME_S: the camera image, the robot qpos, the action, and a done flag (the program has
ended and the robot is in its stop segment). The settle after the program runs for HOLD_S (the check: settle_s) so
every demo whose program ends within the horizon ends on a stop segment. Actions: the actuator command the MPC
applied; legged robots with a joystick policy (hier.POLICIES): the base command (vx, vy, wz) the planner sent to it.
eval: the VLA in place of the program, in the same loop as run_episode: same CameraEnv plant, reset, seeds, control
period, perception latency, fall rule and horizon. Every FRAME_S the next chunk action is applied (a new chunk is
inferred every EXEC frames); when the VLA raises done the episode settles for settle_s under its own actions and
ends, as a program does. Legged: the VLA's base command drives the same joystick policy (HierMPC's low level).
Output per (card, seed): replay_t24.py files (<stem>_s<seed>.json / .npz), so the check's check.py (and
geomclr_mv.py) scores them unchanged.

Runs inside a code snapshot (cwd and PYTHONPATH = the snapshot), like the check scripts:
  python closed_loop.py record --ids F --out DIR [--seeds 1]      (F: "<stem> <split> <record json>" per line)
  python closed_loop.py eval --ids F --split SP --seeds N --out DIR --policy URL --stats norm.json [--exec 5]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

FRAME_S = 0.05  # 20 Hz (dataset.VLA_HZ)
HOLD_S = 2.0  # demo settle after the program ends (record.HOLD_S); eval settles for the env's settle_s
DONE_DIM = 31  # the done flag's slot in the padded action (dataset.ACTION_DIM - 1)
LEGGED = ("humanoid", "quadruped")
STATE_DIM = 32  # dataset.STATE_DIM: the state is the first 32 qpos (g1 has 36; its last 4 joints are left out)


def frame_every(dt: float) -> int:
    # control steps per VLA frame
    return max(1, round(FRAME_S / dt))


def legged_cmd(robot) -> bool:
    from spec2mpc.mpc.sampling.hier import has_policy
    return robot.family in LEGGED and has_policy(robot)


def _env_cls():
    from spec2mpc.baselines.vla_v2.record import CameraEnv
    from spec2mpc.mpc.sampling.solver import TERMINAL

    class RecEnv(CameraEnv):
        # CameraEnv that records (image, qpos, action, done) every frame_every(mpc.dt) control steps (record mode)
        recording = False

        def reset_world(self, *a, **k):
            sc = super().reset_world(*a, **k)
            self._every, self._k = frame_every(self.mpc.dt), 0
            self.frames = {"images": [], "state": [], "actions": [], "done": []}
            if RecEnv.recording:
                self.ecfg = {**self.ecfg, "settle_s": HOLD_S}
                RecEnv.last = self
            return sc

        def _apply(self, u):
            if RecEnv.recording and self._k % self._every == 0:
                f = self.frames
                f["images"].append(self.render())
                f["state"].append(np.asarray(self.qpos()[:STATE_DIM], np.float32))
                a = getattr(self.mpc, "cmd", None) if legged_cmd(self.robot) else u
                f["actions"].append(np.asarray(a, np.float32).copy())
                f["done"].append(self.mpc.status in TERMINAL)
            self._k += 1
            super()._apply(u)

    return RecEnv


def _card(split: str, stem: str):
    from spec2mpc.core import load_json
    from spec2mpc.oracle.search import localize_card
    return localize_card(load_json(Path("data/v2/cards") / split / f"{stem}.json"))


def _save(out: Path, stem: str, seed: int, tr: dict, r: dict) -> None:
    # replay_t24.py format: numeric trace arrays (dict entries flattened) + contacts_json; json with the score
    arr = {k: v for k, v in tr.items() if isinstance(v, np.ndarray) and v.dtype != object}
    arr.update({f"{k}/{e}": np.asarray(x) for k, v in tr.items() if isinstance(v, dict)
                for e, x in v.items() if isinstance(x, np.ndarray) and x.dtype != object})
    arr["contacts_json"] = np.array(json.dumps([[list(c) for c in step] for step in tr["contacts"]]))
    np.savez_compressed(out / f".tmp-{stem}_s{seed}.npz", **arr)
    os.replace(out / f".tmp-{stem}_s{seed}.npz", out / f"{stem}_s{seed}.npz")
    (out / f"{stem}_s{seed}.json").write_text(json.dumps(r, default=float))


def _score(card, tr: dict, status: str) -> dict:
    # replay_t24.py's row; legged also ctrep.py's success rule (no obstacle contact for NAV families)
    from spec2mpc.oracle.search import NAV_FAMILIES, obstacle_contact_steps
    from spec2mpc.rubric.v2 import score
    s = score(card.test, tr)
    fam = card.public.family
    hits = obstacle_contact_steps(tr)
    ok = bool(s["success"]) and not (hits and fam in NAV_FAMILIES) if fam in LEGGED else bool(s["success"])
    cs = [[[c[0], c[1]] for c in step if not (c[0].startswith("robot:") and c[1].startswith("robot:"))]
          for step in tr["contacts"]]
    return {"success": ok, "rubric_success": bool(s["success"]), "score": float(s["score"]),
            "progress": float(s.get("progress", 0.0)), "status": status, "obstacle_contacts": int(hits),
            "min_clearance_m": float(np.min(tr["min_clearance_m"])),
            "graded": {k: float(v) for k, v in s.get("graded", {}).items()},
            "penalties": {k: float(v) for k, v in s.get("penalties", {}).items()},
            "per_predicate": {k: bool(v) for k, v in s.get("per_predicate", {}).items()}, "contacts": cs}


# ---- record ----

def record_one(card, program, seed: int):
    # -> (trace, status, frames {images [T,H,W,3] uint8, state [T,nq], actions [T,na], done [T]})
    import importlib
    import spec2mpc.mpc.sampling.env as E
    B = importlib.import_module("spec2mpc.oracle.batch")
    SE = importlib.import_module("spec2mpc.oracle.search")  # spec2mpc.oracle.search is also a function name
    pub, test = card.public_view(), card.test
    RecEnv = _env_cls()
    real_env, real_mpc = E.MjSimEnv, B.OracleMPC
    ep = SE.eval_plan(pub.robot)
    backend = os.environ.get("T52_BACKEND") or ep["backend"]
    if pub.family in LEGGED:  # ctrep.py: HierMPC for robots with a joystick policy, CPU planner
        from spec2mpc.mpc.sampling.hier import HierMPC, has_policy
        backend = "cpu"
        B.OracleMPC = lambda robot, batcher, replan_every=1, seed=0, **kw: (
            HierMPC(robot, seed=seed) if has_policy(robot) else real_mpc(robot, batcher, replan_every=replan_every,
                                                                         seed=seed, **kw))
    E.MjSimEnv, RecEnv.recording = RecEnv, True
    try:
        b = B.Batcher(pub.robot, plan_coarse=ep["plan_coarse"], plan_dt=ep["plan_dt"], backend=backend)
        tr, status, _ = B.run_episode(pub, program, seed, test.horizon_s, b, replan_every=ep["replan_every"],
                                      stall_s=0.0, fall=B.fall_rule(test, pub.family))
    finally:
        E.MjSimEnv, B.OracleMPC, RecEnv.recording = real_env, real_mpc, False
    f = RecEnv.last.frames
    fr = {"images": np.stack(f["images"]).astype(np.uint8), "state": np.stack(f["state"]),
          "actions": np.stack(f["actions"]), "done": np.asarray(f["done"], bool),
          "dt": np.float64(RecEnv.last.mpc.dt), "every": np.int64(RecEnv.last._every)}
    return tr, status, fr


def cmd_record(a: argparse.Namespace) -> None:
    from spec2mpc.baselines.vla_v2.dataset import embodiment, prompt_text
    from spec2mpc.core import Program
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ln in Path(a.ids).read_text().splitlines():  # "<stem> <split> <record json>" per line
        if not ln.strip():
            continue
        st, split, recf = ln.split()
        for seed in range(a.seeds):
            name = f"{st}__s{seed}"
            if (out / f"{name}.json").exists():
                continue
            t0 = time.time()
            card = _card(split, st)
            pub = card.public_view()
            rec = json.loads(Path(recf).read_text())
            try:
                tr, status, fr = record_one(card, Program.from_json(rec["best_program_json"]), seed)
                r = _score(card, tr, status)
                err = None
            except Exception as e:  # noqa: BLE001 (a replay that crashes is not kept)
                r, fr, err = {"success": False}, None, repr(e)[:300]
            ok = bool(r["success"]) and fr is not None  # a program still running at the horizon: no done frames
            meta = {"task_id": pub.task_id, "stem": st, "seed": seed, "family": pub.family, "robot": pub.robot.name,
                    "embodiment": embodiment(pub.robot), "command": pub.command,
                    "prompt": prompt_text(pub.command, pub.robot), "legged_cmd": legged_cmd(pub.robot),
                    "status": r.get("status"), "success": bool(r["success"]), "score": r.get("score"), "error": err,
                    "n_frames": 0 if fr is None else int(len(fr["actions"])),
                    "done_frames": 0 if fr is None else int(fr["done"].sum()),
                    "every": None if fr is None else int(fr["every"]), "dt": None if fr is None else float(fr["dt"]),
                    "kept": ok, "wall_s": round(time.time() - t0, 1)}
            if ok:
                np.save(out / f".tmp-{name}.img.npy", fr.pop("images"))
                os.replace(out / f".tmp-{name}.img.npy", out / f"{name}.img.npy")
                np.savez(out / f".tmp-{name}.npz", **fr)
                os.replace(out / f".tmp-{name}.npz", out / f"{name}.npz")
            (out / f"{name}.json").write_text(json.dumps(meta))
            print(time.strftime("%T"), st, seed, meta["status"], meta["success"], meta["n_frames"], meta["done_frames"],
                  f"kept={ok}", f"{meta['wall_s']}s", err or "", flush=True)


# ---- eval ----

class _Direct:
    # non-legged: the VLA action is the actuator command; control period as the check's OracleMPC (SamplingMPC.__init__)
    def __init__(self, robot, seed: int):
        from spec2mpc.mpc.sampling.solver import load_cfg, planning_model
        cfg, ts = load_cfg(robot.family), float(planning_model(robot).opt.timestep)
        n_sub = max(1, round(1.0 / (float(robot.runtime.get("control_rate_hz", cfg["control_rate_hz"])) * ts)))
        self.dt, self.info, self.status = ts if cfg.get("pd") else n_sub * ts, {}, "running"

    def reset(self, *_):
        pass

    def step(self, qpos, qvel, a):
        return np.asarray(a, np.float64)


class _Joystick:
    # legged: the VLA's base command into HierMPC's joystick policy (its low level, same rates and PD), clipped to the
    # command range HierMPC plans in
    def __init__(self, robot, seed: int):
        from spec2mpc.mpc.sampling.hier import CALIB, HierMPC
        self.h = h = HierMPC(robot, seed=seed)
        self.dt, self.info, self.status = h.dt, {}, "running"
        lim = h.phys["base_speed_mps"] * h.cfg["safety_margin"]  # no program: speed fraction 1 (set_terms default)
        cal = CALIB[robot.name]
        self.hi = np.minimum(cal["hi"], [lim, lim, np.inf])
        self.lo = np.maximum(cal["lo"], [-lim, -lim, -np.inf])

    def reset(self, *_):
        self.h.ll.reset()
        self.h._k, self.h.cmd = 0, np.zeros(3)

    def step(self, qpos, qvel, a):
        import mujoco
        h = self.h
        h.d.qpos[:], h.d.qvel[:] = qpos, qvel
        h.d.time = h.t_s
        if h._k % h._pol_every == 0:
            h.cmd = np.clip(np.asarray(a, np.float64), self.lo, self.hi)
            mujoco.mj_forward(h.m, h.d)
            h.ll.policy_step(h.d, h.cmd)
        h._k += 1
        u = np.zeros(h.m.nu)
        u[h.ll.act] = h.ll.ctrl(h.d)
        h.t_s += h.dt
        return u


class _Chunks:
    # VLA chunk source: one inference per EXEC frames -> (action [na], done)
    ignore_done = False  # eval --ignore-done: run to the horizon whatever the done dim says (untuned pi0.5)
    def __init__(self, policy, stats: dict, robot, command: str, n_exec: int):
        from spec2mpc.baselines.vla_v2.dataset import embodiment, normalize_state, prompt_text
        self.policy, self.st = policy, stats[embodiment(robot)]
        self.emb, self.prompt, self.n_exec = embodiment(robot), prompt_text(command, robot), n_exec
        self._norm, self._stats, self.q, self.n_infer = normalize_state, stats, [], 0

    def next(self, image: np.ndarray, qpos: np.ndarray):
        if not self.q:
            obs = {"observation/image": np.asarray(image, np.uint8),
                   "observation/state": self._norm(self._stats, self.emb, qpos), "prompt": self.prompt}
            a = np.asarray(self.policy.infer(obs)["actions"], np.float64)  # [H, ACTION_DIM]
            nu = self.st["nu"]
            act = a[:, :nu] * np.asarray(self.st["act_std"]) + np.asarray(self.st["act_mean"])
            self.q = [(act[i], bool(a[i, DONE_DIM] > 0.5) and not self.ignore_done)
                      for i in range(min(self.n_exec, len(a)))]
            self.n_infer += 1
        return self.q.pop(0)


def vla_episode(card, seed: int, policy, stats: dict, n_exec: int):
    # run_episode with the VLA in place of the program -> (trace, status, info)
    from spec2mpc.oracle.batch import _fallen, fall_rule, min_clearance
    pub, test = card.public_view(), card.test
    ctl = (_Joystick if legged_cmd(pub.robot) else _Direct)(pub.robot, seed)
    env = _env_cls()(pub.robot, seed=seed)
    env.mpc = ctl  # sets the control period (n_sub, perc_every) in reset, as the check's MPC does
    env.reset(pub, seed)
    ctl.reset()
    src = _Chunks(policy, stats, pub.robot, pub.command, n_exec)
    fall = fall_rule(test, pub.family)
    every = frame_every(ctl.dt)
    log, k = env._log_init(), 0
    t_end = env.d.time + float(test.horizon_s)
    status, t_stop, a = "running", None, None
    while True:
        if k % every == 0:
            a, done = src.next(env.render(), env.qpos()[:STATE_DIM])
            if done and t_stop is None:  # the VLA says done: settle for settle_s, as a finished program does
                status, t_stop = "done", float(env.d.time)
        if t_stop is not None and env.d.time >= t_stop + float(env.ecfg["settle_s"]) - 1e-9:
            break
        env._apply(ctl.step(env.qpos(), env.qvel(), a))
        env._log(log)
        k += 1
        if fall and _fallen(log, fall):
            status = "fell"
            break
        if env.d.time >= t_end - 1e-9:
            status = "timeout" if t_stop is None else status
            break
    tr = env._log_done(log, {})
    if t_stop is not None:
        tr["settle_from_s"] = np.asarray(t_stop, np.float64)
    if "min_clearance_m" not in tr:
        tr["min_clearance_m"] = min_clearance(tr, pub.robot, env.gt0)
    return tr, status, {"n_infer": src.n_infer, "sim_s": float(env.d.time), "t_stop": t_stop}


def cmd_eval(a: argparse.Namespace) -> None:
    from spec2mpc.baselines.vla_v2.executor import RemotePolicy
    stats = json.loads(Path(a.stats).read_text())
    _Chunks.ignore_done = a.ignore_done
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pol = RemotePolicy(a.policy, timeout_s=600.0)
    for st in Path(a.ids).read_text().split():
        card = None
        for seed in range(a.seeds):
            if (out / f"{st}_s{seed}.json").exists():
                continue
            card = card or _card(a.split, st)
            t0 = time.time()
            try:
                tr, status, info = vla_episode(card, seed, pol, stats, a.exec)
                r = {**_score(card, tr, status), **info}
                _save(out, st, seed, tr, {**r, "task_id": st, "seed": seed, "wall_s": time.time() - t0})
            except Exception as e:  # noqa: BLE001 (logged as an error row: the check counts it as a failure)
                if isinstance(e, (ConnectionError, OSError)) and not isinstance(e, FileNotFoundError):
                    raise  # policy server gone: let the item retry instead of writing failures
                r = {"success": False, "score": 0.0, "status": "error", "error": repr(e)[:300], "task_id": st,
                     "seed": seed, "per_predicate": {}, "min_clearance_m": float("nan")}
                (out / f"{st}_s{seed}.json").write_text(json.dumps(r))
            print(time.strftime("%T"), st, seed, r["status"], r["success"], round(float(r["score"]), 3),
                  r.get("n_infer"), f"{time.time() - t0:.0f}s", r.get("error", ""), flush=True)


def main(argv: list[str] | None = None) -> None:
    sys.path.insert(0, os.getcwd())
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("record")
    s.add_argument("--ids", required=True); s.add_argument("--out", required=True)
    s.add_argument("--seeds", type=int, default=1)
    s.set_defaults(fn=cmd_record)
    s = sub.add_parser("eval")
    s.add_argument("--ids", required=True); s.add_argument("--out", required=True); s.add_argument("--split", required=True)
    s.add_argument("--seeds", type=int, required=True); s.add_argument("--policy", required=True)
    s.add_argument("--stats", required=True); s.add_argument("--exec", type=int, default=5)
    s.add_argument("--ignore-done", action="store_true")
    s.set_defaults(fn=cmd_eval)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
