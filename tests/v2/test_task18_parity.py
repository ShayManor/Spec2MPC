"""Task 18: an env that builds its own controller (MjSimEnv, the eval path) runs the oracle's planner."""
from __future__ import annotations

import pytest

from spec2mpc.robots.v2 import load_robot


def test_eval_solver_matches_oracle_settings():
    from spec2mpc.oracle.batch import EVAL_PLAN_DT, EVAL_PLAN_HZ, OracleMPC, eval_solver
    panda = load_robot("arm", "panda", 0)
    rate = float(panda.runtime["control_rate_hz"])
    mpc = eval_solver(panda)
    assert isinstance(mpc, OracleMPC) and mpc.batcher.backend == "mjx"
    assert mpc.replan_every == max(1, round(rate / EVAL_PLAN_HZ))
    assert mpc.batcher.k == max(1, round(EVAL_PLAN_DT / mpc.dt))  # dt: the control period on the plant's grid
    vx = eval_solver(load_robot("arm", "vx300s", 0))  # MJX cannot hold it: control-period rollouts on CPU
    assert isinstance(vx, OracleMPC) and vx.batcher.backend == "cpu" and vx.batcher.k == 1
    go2 = eval_solver(load_robot("quadruped", "go2", 0), horizon_steps=8, n_samples=8)  # legged: make_solver
    from spec2mpc.mpc.sampling.hier import HierMPC
    assert type(go2) is HierMPC  # Task 21: legged_solver hier for robots with policy weights
    spot = eval_solver(load_robot("quadruped", "spot", 0), horizon_steps=8, n_samples=8)
    assert type(spot) is HierMPC  # Task 22: spot has policy weights


@pytest.mark.slow
def test_eval_env_solves_oracle_record():
    # an r0b4c MJX arm record (coarse plan at 50 Hz, 0.02 s rollouts) solved by MjSimEnv with no controller given
    import json
    from pathlib import Path

    from spec2mpc.core import Program, load_json
    from spec2mpc.mpc.sampling.env import MjSimEnv
    from spec2mpc.oracle.search import localize_card
    from spec2mpc.rubric.v2 import score
    root = Path(__file__).resolve().parents[2] / "data" / "v2"
    rec_f = root / "oracle" / "r0b4c" / "push-fast-panda-5ada3a-s0.json"
    if not rec_f.exists():
        pytest.skip("r0b4c records not present")
    rec = json.loads(rec_f.read_text())
    card = localize_card(load_json(root / "cards" / rec["split"] / f"{rec['task_id']}.json"))
    pub, test = card.public_view(), card.test
    env = MjSimEnv(pub.robot, seed=0)
    env.reset(pub, 0)
    ep = env.run_program(Program.from_json(rec["best_program_json"]), test.horizon_s)
    assert score(test, ep.trace)["success"]
