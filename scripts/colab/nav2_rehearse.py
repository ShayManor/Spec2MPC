"""Rehearse the nav_stack baseline: one go-to and one lap val problem, nominal conditions, Nav2 driving.

Usage: python scripts/colab/nav2_rehearse.py ORACLE_ROOT DEVICE [TIMEOUT_CAP_S] [nav_stack.key=value ...]
Prints per-episode completion, time, boundary violations and wall time.
"""
import sys
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf

from spec2mpc.baselines.nav_stack import nav_stack_factory
from spec2mpc.mpc.theta import default_theta
from spec2mpc.sim.conditions import Conditions
from spec2mpc.sim.evaluate import rollout_metrics
from spec2mpc.sim.problems import load_oracle_problems


def main() -> None:
    root, dev = Path(sys.argv[1]), torch.device(sys.argv[2])
    problems, rcfg = load_oracle_problems(root / "val")
    if len(sys.argv) > 3:
        rcfg.sim.episode.timeout_cap_lap_s = rcfg.sim.episode.timeout_cap_goto_s = float(sys.argv[3])
    ncfg = OmegaConf.merge(OmegaConf.load("configs/eval.yaml"), OmegaConf.from_dotlist(sys.argv[4:])).nav_stack
    idx = torch.tensor([problems.task.index("goto"), problems.task.index("lap")])
    robot, scene = problems.expand(idx)
    one, zero = torch.ones(2), torch.zeros(2)
    cond = Conditions(friction_scale=one, mass_scale=one, latency_s=zero, init_offset=torch.zeros(2, 3),
                      seed=torch.zeros(2, dtype=torch.int64))
    make = nav_stack_factory(rcfg, ncfg)
    t0 = time.time()
    out = rollout_metrics(robot, scene, default_theta(2, rcfg.mpc), cond, rcfg, torch.Generator().manual_seed(0), dev,
                          lambda r, s, c: make(r, s, c, torch.arange(2)))
    wall = time.time() - t0
    m = out.metrics
    for i, task in enumerate(("goto", "lap")):
        print(task, {k: round(float(m[k][i]), 3) for k in sorted(m)})
    tr = out.traj
    print("steps", tr.x.shape[1], "wall_s", round(wall, 1), "max_speed", float(tr.x[:, :, 3].max()))


if __name__ == "__main__":
    main()
