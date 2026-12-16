"""VLA demonstrations: re-roll the train go-to oracle theta* (n_xi global-prior draws per record) with the MPC wrapped
as a recording controller, and write a LeRobot dataset for openpi: per control step the egocentric render, the VLA
state, the MPC's actuator targets as actions, and one train statement of the record's card as the task prompt.

Usage: python scripts/gen_vla_data.py ORACLE_DIR REPO_ID [n_xi] [device]
ORACLE_DIR holds oracle.parquet, problems.pt and config.yaml of the train oracle run. The recorded rollouts are saved to
$VLA_REC (default vla_rec.pt) and reused when present, so the rollouts can run in any python with spec2mpc (where
torch.compile is fast) and the dataset write in the openpi venv; without lerobot the script stops after the rollouts.
"""
import io
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from omegaconf import OmegaConf

from spec2mpc.baselines.vla import D_ACTION, D_STATE, render, targets_to_actions, vla_state
from spec2mpc.model.data import load_theta_star
from spec2mpc.mpc.adapter import adapt
from spec2mpc.mpc.mpcc import MPCC, MPCCState
from spec2mpc.mpc.theta import ThetaBatch
from spec2mpc.rubric.splits import statement_records
from spec2mpc.sim.conditions import sample_conditions
from spec2mpc.sim.evaluate import rollout_metrics
from spec2mpc.sim.occupancy import GridSpec
from spec2mpc.sim.paths import project_global, project_to_path
from spec2mpc.sim.problems import load_oracle_problems, stable_seed
from spec2mpc.sim.rollout import _initial_state


def png(a: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


class RecordingMPC:
    # the MPC with fixed theta as a rollout Controller; records render, state and actuator targets every step
    def __init__(self, robot, scene, cond, theta, rcfg, vcfg):
        self.p, self.path, self.rt = robot.params, scene.path, robot.runtime
        self.mpc = MPCC(rcfg.mpc, rcfg.robots.tire_model)
        self.w = adapt(theta, self.p, rcfg.mpc)
        B = theta.batch_size
        self.state = MPCCState.init(B, self.mpc.N, theta.values.device)
        x0 = _initial_state(scene, cond)
        self.s = project_global(self.path, x0[:, None, :2])[:, 0]
        self.state.s = self.s.clone()
        self.spec = GridSpec.from_cfg(rcfg.sim.grid)
        self.dt = 1.0 / float(self.rt.control_rate_hz)
        assert math.isclose(self.dt, float(rcfg.mpc.dt_s)), "recording assumes one MPC stage per control step"
        self.vcfg = vcfg
        self.last_sdf, self.t_sdf = None, 0.0
        self.frames, self.states, self.actions = [], [], []

    def __call__(self, x_hat, sdf, origin, t):
        if sdf is not self.last_sdf:
            self.last_sdf, self.t_sdf = sdf, t
        self.s = project_to_path(self.path, x_hat[:, :2], self.s, 5.0)
        res = self.mpc.solve(x_hat, self.state, self.w, self.p, self.path, sdf, origin, t - self.t_sdf, self.spec,
                             self.rt.solver_iters)
        steer = x_hat[:, 6] + res.u0[:, 0] * self.dt
        force = x_hat[:, 7] + res.u0[:, 1] * self.dt
        img = render(sdf, origin, x_hat, self.path, self.s, self.spec, int(self.vcfg.px), float(self.vcfg.view_m),
                     min(int(self.vcfg.pred_frame), sdf.shape[1] - 1))
        self.frames.append([png(f) for f in img.cpu().numpy()])  # PNG bytes keep RAM small
        self.states.append(vla_state(x_hat, self.s, self.path, self.p).cpu().numpy())
        self.actions.append(targets_to_actions(steer, force, self.p).cpu().numpy())
        return res.u0, res.ok


def main() -> None:
    odir, repo_id = Path(sys.argv[1]), sys.argv[2]
    n_xi = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    dev = torch.device(sys.argv[4] if len(sys.argv) > 4 else "cuda")
    vcfg = OmegaConf.load("configs/eval.yaml").vla
    problems, rcfg = load_oracle_problems(odir)
    pid, cid, task, theta = load_theta_star(odir / "oracle.parquet")
    rows = [i for i, t in enumerate(task) if t == "goto"]
    statements = {}
    for r in statement_records(OmegaConf.load("configs/splits/kart.yaml")):
        if r.role == "train":
            statements.setdefault(r.card_id, []).append(r.text)
    p_idx = torch.tensor([problems.problem_id.index(pid[i]) for i in rows]).repeat_interleave(n_xi)
    th = theta[rows].repeat_interleave(n_xi, dim=0)
    f_rec = Path(os.environ.get("VLA_REC", "vla_rec.pt"))
    if f_rec.exists():
        r = torch.load(f_rec, weights_only=False)
    else:
        robot, scene = problems.expand(p_idx)
        cond = sample_conditions(len(p_idx), rcfg.sim, torch.Generator().manual_seed(stable_seed(0, "vla_data")))
        rec = []
        t0 = time.time()
        out = rollout_metrics(robot, scene, ThetaBatch(values=th), cond, rcfg, torch.Generator().manual_seed(1), dev,
                              lambda r, s, c: rec.append(RecordingMPC(r, s, c, ThetaBatch(values=th.to(dev)), rcfg,
                                                                      vcfg)) or rec[0])
        print(f"rollouts {len(p_idx)} episodes in {time.time() - t0:.0f}s; completion "
              f"{float(out.metrics['completion'].float().mean()):.2f}", flush=True)
        R = rec[0]
        r = {"frames": R.frames, "states": np.stack(R.states, 1), "actions": np.stack(R.actions, 1),  # [B, T, ...]
             "valid": out.traj.valid.cpu().numpy(), "dt": R.dt}  # valid [B, T]
        torch.save(r, f_rec.with_suffix(".tmp"))
        f_rec.with_suffix(".tmp").rename(f_rec)
    try:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        print(f"saved {f_rec}; lerobot missing, write the dataset from the openpi venv", flush=True)
        return
    valid, states, actions = r["valid"], r["states"], r["actions"]
    ds = LeRobotDataset.create(repo_id=repo_id, robot_type="kart", fps=int(round(1.0 / r["dt"])), features={
        "image": {"dtype": "image", "shape": (int(vcfg.px), int(vcfg.px), 3), "names": ["height", "width", "channel"]},
        "state": {"dtype": "float32", "shape": (D_STATE,), "names": ["state"]},
        "actions": {"dtype": "float32", "shape": (D_ACTION,), "names": ["actions"]}},
        image_writer_threads=8, image_writer_processes=4)
    n_frames = 0
    for b in range(len(p_idx)):
        card = cid[rows[b // n_xi]]
        prompt = statements[card][(b % n_xi) % len(statements[card])]
        T = int(valid[b].sum())
        for k in range(T):
            img = np.asarray(Image.open(io.BytesIO(r["frames"][k][b])))
            ds.add_frame({"image": img, "state": states[b, k], "actions": actions[b, k], "task": prompt})
        ds.save_episode()
        n_frames += T
    print(f"wrote {len(p_idx)} episodes, {n_frames} frames to {repo_id}", flush=True)


if __name__ == "__main__":
    main()
