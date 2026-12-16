"""LaMPilot-Bench with the full system: orchestrator (OpenAI agent) -> executor server -> kart MPC -> LaMPilot's
highway-env plant and evaluator (spec2mpc/bench/lampilot.py, envs/lampilot/worker.py). Runs in the project venv.

Thin layer above Spec2MPC: the orchestrator's goal is LaMPilot's command plus LaMPilot's own context string (what
its LLM baselines receive) and the kart speed scale; nothing else is added.
One episode per scene, resumable: scenes already in <run-dir>/lampilot/<executor>.jsonl are skipped. Per scene it
writes <run-dir>/trace/<scene>.json (commands, programs, statuses, ego and plant-action trace).
usage:
  python envs/lampilot/run_bench.py --scenes envs/lampilot/scenes.json --run-dir R --executor-url URL --ledger L
  python envs/lampilot/run_bench.py --scenes ... --run-dir R --ledger L --programs P.json   (replay, no executor)
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

from spec2mpc.bench.client import BenchSimEnv, run_episode
from spec2mpc.bench.lampilot import BENCH, LaMPilotEnv, LaMPilotWorker
from spec2mpc.core import Program
from spec2mpc.orchestrator.agent import SYSTEM, OpenAIAgent

_spec = importlib.util.spec_from_file_location("robolab_run", Path(__file__).parent.parent / "robolab/run_bench.py")
_rl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rl)
CapReached, CostLedger, FixedAgent, USD_IN, USD_OUT = _rl.CapReached, _rl.CostLedger, _rl.FixedAgent, _rl.USD_IN, \
    _rl.USD_OUT

SYSTEM_BENCH = SYSTEM + """
The robot drives a car on a road among other cars. The goal is a driver's instruction followed by the car's situation. \
Lanes are named paths in the scene (current_lane, left_lane, right_lane, emergency_lane; at an intersection \
route_left, route_straight, route_right), and other cars are objects labelled car. Every speed you send must already \
be in the robot's scale given in the goal."""


class Trace:
    """Per-scene trace: ego state and plant action at every plant step, commands and programs."""

    def __init__(self, env: LaMPilotEnv):
        self.env, self.rows, self.cmds = env, [], []
        step = env._plant_step

        def logged():
            step()
            e = env.state["ego"]
            self.rows.append([env.state["t_s"], *e["xy"], e["heading"], e["speed"], *env.last_action.tolist(),
                              int(env.state["collision"])])
        env._plant_step = logged

    def add(self, cmd, prog, status=None):
        self.cmds.append({"command": cmd, "program": prog, "status": status})

    def post(self, url: str, payload: dict):
        # the executor is text only (as Recorder.post on RoboLab): the image stays with the orchestrator
        from spec2mpc.orchestrator.loop import _urllib_post

        payload["scene"] = dict(payload["scene"], image=None)
        code, body = _urllib_post(url, payload)
        self.add(payload.get("command"), body.get("program"), body.get("error"))
        return code, body


def make_robot(rate_hz: float):
    from spec2mpc.robots.v2 import load_robot

    r = load_robot("kart", "kart", None)
    return dataclasses.replace(r, runtime={**r.runtime, "control_rate_hz": rate_hz})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", required=True, help="JSON list of DbLv1 item ids")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--executor-url", default="http://127.0.0.1:8700")
    p.add_argument("--executor-name", default="spec2mpc")
    p.add_argument("--ledger", required=True)
    p.add_argument("--cap-usd", type=float, default=11.632964)
    p.add_argument("--effort", default="high")
    p.add_argument("--max-commands", type=int, default=6)
    p.add_argument("--max-command-s", type=float, default=60.0, help="kart seconds per command")
    p.add_argument("--rate-hz", type=float, default=20.0, help="kart MPC control rate")
    p.add_argument("--commands", help="JSON {scene: [command, ...]}: replay these instead of calling OpenAI")
    p.add_argument("--programs", help="JSON {scene: [program text, ...]}: run these on the MPC, no executor")
    p.add_argument("--max-plant-s", type=float, default=120.0)
    a = p.parse_args()

    from spec2mpc.oracle.batch import eval_solver

    run_dir = Path(a.run_dir)
    rows = run_dir / BENCH / f"{a.executor_name}.jsonl"
    done = {json.loads(x)["task"] for x in rows.read_text().splitlines() if x.strip()} if rows.exists() else set()
    scenes = [s for s in json.loads(Path(a.scenes).read_text()) if s not in done]
    print(f"{len(done)} done, {len(scenes)} to run", flush=True)
    robot = make_robot(a.rate_hz)
    mpc = eval_solver(robot, seed=0)  # one planner for every command, as MjSimEnv
    current = [""]
    ledger = CostLedger(Path(a.ledger), a.cap_usd, worst_usd=16000 * USD_OUT + 20000 * USD_IN)
    programs = json.loads(Path(a.programs).read_text()) if a.programs else None
    commands = json.loads(Path(a.commands).read_text()) if a.commands else None
    if programs is None and commands is None:
        from openai import OpenAI
        client = ledger.wrap(OpenAI(max_retries=0), current)
    worker = LaMPilotWorker()
    (run_dir / "trace").mkdir(parents=True, exist_ok=True)
    for sid in scenes:
        current[0] = sid
        t0 = time.time()
        env = LaMPilotEnv(worker, sid, robot, max_plant_s=a.max_plant_s)
        tr = Trace(env)
        perceive = lambda obs, r: env.scene(image=True)  # noqa: E731
        try:
            if programs is not None:
                sim = BenchSimEnv(env, perceive, lambda r: mpc, perceive_every=1)
                sim.reset(0)
                for text in programs[sid]:
                    prog = Program.from_text(text)
                    ep = sim.run_program(prog, a.max_command_s)
                    tr.add(text, prog.to_json(), ep.status)
                res = env.result()
                out = {"success": res["success"], "score": res["score"],
                       "info": {**res["info"], "statuses": [c["status"] for c in tr.cmds], "bench_steps": sim.n_steps}}
                rows.parent.mkdir(parents=True, exist_ok=True)
                with rows.open("a") as f:
                    f.write(json.dumps({"task": sid, "executor": "replay", **out}) + "\n")
            else:
                env.reset(0)  # for the command and context; run_episode resets the same item again
                goal = f"{env.command}\nSituation: {env.scene_note()}"
                agent = FixedAgent(commands[sid]) if commands else OpenAIAgent(client=client, effort=a.effort,
                                                                                system=SYSTEM_BENCH)
                out = run_episode(env, a.executor_url, a.executor_name, goal, bench=BENCH, seed=0,
                                  perceive=perceive, make_controller=lambda r: mpc, agent=agent,
                                  max_commands=a.max_commands, max_command_s=a.max_command_s,
                                  perceive_every=env.n_sub, post=tr.post, results_dir=run_dir)
        except CapReached as e:
            print(f"STOP {e}", flush=True)
            break
        trace = {"scene": sid, "result": out, "wall_s": time.time() - t0, "k": env.k, "n_sub": env.n_sub,
                 "commands": tr.cmds, "ego": tr.rows, "info": env.info, "usd_total": round(ledger.spent, 4)}
        (run_dir / "trace" / f"{sid}.json").write_text(json.dumps(trace, default=float))
        print(f"SCENE {sid} success={out['success']} coll={out['info'].get('collision')} "
              f"ttc={out['info'].get('ttc_score')} plant_s={out['info'].get('t_s')} "
              f"wall={time.time() - t0:.0f}s usd={ledger.spent:.2f}", flush=True)
    worker.close()


if __name__ == "__main__":
    sys.exit(main())
