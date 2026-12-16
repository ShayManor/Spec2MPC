"""VLA end-to-end baseline (CLAUDE.md §8.1 item 7): pi0 fine-tuned with LoRA on oracle go-to demonstrations, driving the
kart from the statement, an egocentric top-down render of the perceived scene, and a low-dimensional state.

The render is the "simple rendered sim": a view_m x view_m window around the perceived pose, kart heading up, red =
occupied in the current perceived frame, blue = occupied in the perceived frame predicted pred_offset_s ahead, green =
the reference path. Actions are actuator targets (steer / max_steer, force / max_drive_force), turned into rate
inputs by controllers.targets_to_rates. No rubric content reaches the VLA.
"""
import math
import sys
from pathlib import Path
from typing import Callable, List, Tuple

import numpy as np
import torch
from omegaconf import DictConfig
from torch import Tensor

from spec2mpc.baselines.controllers import targets_to_rates
from spec2mpc.robots.kart import KartParams, Robot
from spec2mpc.sim.conditions import Conditions
from spec2mpc.sim.occupancy import GridSpec, sdf_lookup
from spec2mpc.sim.paths import RefPath, path_lookup, project_global, project_to_path
from spec2mpc.sim.rollout import _initial_state
from spec2mpc.sim.scenes import Scene

D_STATE = 8
D_ACTION = 2


def render(sdf: Tensor, origin: Tensor, x_hat: Tensor, path: RefPath, s_now: Tensor, spec: GridSpec, px: int,
           view_m: float, pred_frame: int) -> Tensor:
    # sdf [B, F, n, n], origin [B, 2], x_hat [B, NX], s_now [B] progress -> uint8 [B, px, px, 3], row 0 is ahead
    B, dev, dt = x_hat.shape[0], x_hat.device, x_hat.dtype
    res = view_m / px
    c = (torch.arange(px, device=dev, dtype=dt) + 0.5) * res - view_m / 2
    fwd = -c[:, None].expand(px, px)  # row i -> forward distance (top is ahead)
    left = -c[None, :].expand(px, px)  # column j -> left distance
    cos, sin = torch.cos(x_hat[:, 2])[:, None, None], torch.sin(x_hat[:, 2])[:, None, None]
    wx = x_hat[:, 0, None, None] + fwd * cos - left * sin
    wy = x_hat[:, 1, None, None] + fwd * sin + left * cos
    xy = torch.stack([wx, wy], -1).reshape(B, px * px, 2)
    k = px * px
    now = sdf_lookup(sdf, origin, spec, xy, torch.zeros(k, dtype=torch.long, device=dev)) <= 0
    pred = sdf_lookup(sdf, origin, spec, xy, torch.full((k,), pred_frame, dtype=torch.long, device=dev)) <= 0
    img = torch.zeros(B, px * px, 3, dtype=torch.uint8, device=dev)
    img[..., 0] = now.to(torch.uint8) * 255
    img[..., 2] = pred.to(torch.uint8) * 255
    # path: samples every half pixel within the view, splatted to 2x2 pixels
    n_s = int(math.ceil(view_m * math.sqrt(2) / (res / 2)))
    s = s_now[:, None] + (torch.arange(n_s, device=dev, dtype=dt) - n_s / 2) * (res / 2)
    if not bool(path.closed.all()):
        s = torch.where(path.closed[:, None], s, s.clamp(min=0.0).minimum(path.length_m[:, None]))
    pxy, _, _ = path_lookup(path, s)  # [B, n_s, 2]
    dx, dy = pxy[..., 0] - x_hat[:, 0, None], pxy[..., 1] - x_hat[:, 1, None]
    f = dx * cos[:, :, 0] + dy * sin[:, :, 0]
    lft = -dx * sin[:, :, 0] + dy * cos[:, :, 0]
    row = torch.floor((view_m / 2 - f) / res).long()
    col = torch.floor((view_m / 2 - lft) / res).long()
    g = img[..., 1]
    for dr in (0, 1):
        for dc in (0, 1):
            r, cc = row + dr, col + dc
            ok = (r >= 0) & (r < px) & (cc >= 0) & (cc < px)
            b = torch.arange(B, device=dev)[:, None].expand_as(r)
            g[b[ok], (r * px + cc)[ok]] = 255
    return img.view(B, px, px, 3)


def vla_state(x_hat: Tensor, s_now: Tensor, path: RefPath, p: KartParams) -> Tensor:
    # x_hat [B, NX], s_now [B] -> state [B, D_STATE]: speeds, yaw rate, actuator states (normalized), path distance to
    # go, and the robot's speed limit and wheelbase
    to_go = (path.length_m - s_now).clamp(min=0.0)
    return torch.stack([x_hat[:, 3] / p.v_max_mps, x_hat[:, 4] / p.v_max_mps, x_hat[:, 5],
                        x_hat[:, 6] / p.max_steer_rad, x_hat[:, 7] / p.max_drive_force_N, to_go / 100.0,
                        p.v_max_mps / 20.0, p.wheelbase_m], dim=1)


def actions_to_targets(a: Tensor, p: KartParams) -> Tuple[Tensor, Tensor]:
    # a [B, D_ACTION] normalized targets -> (steer_rad [B], force_N [B])
    return a[:, 0] * p.max_steer_rad, a[:, 1] * p.max_drive_force_N


def targets_to_actions(steer_rad: Tensor, force_N: Tensor, p: KartParams) -> Tensor:
    # inverse of actions_to_targets -> [B, D_ACTION]
    return torch.stack([steer_rad / p.max_steer_rad, force_N / p.max_drive_force_N], dim=1)


class VLA:
    # pi0 on a chunk of episodes as a rollout Controller: every replan_steps control steps one batched sample of an
    # action chunk for the go-to episodes, then its actions in order; lap episodes (not scored) get zero rates
    def __init__(self, policy, robot: Robot, scene: Scene, cond: Conditions, prompts: List[str], rcfg: DictConfig,
                 vcfg: DictConfig, seed: int):
        import jax
        self.jax, self.policy, self.prompts, self.vcfg = jax, policy, prompts, vcfg
        self.p, self.path = robot.params, scene.path
        self.spec = GridSpec.from_cfg(rcfg.sim.grid)
        self.dt = 1.0 / float(robot.runtime.control_rate_hz)
        self.goto = ~scene.path.closed  # [B]
        self.s = project_global(self.path, _initial_state(scene, cond)[:, None, :2])[:, 0]
        self.rng = jax.random.key(seed)
        self.k, self.chunk = 0, None  # control step, actions [B, H, D_ACTION] normalized

    def _sample(self, x_hat: Tensor, sdf: Tensor, origin: Tensor) -> Tensor:
        idx = torch.nonzero(self.goto.to(x_hat.device)).flatten()
        if idx.numel() == 0:  # lap-only chunk
            return torch.zeros(x_hat.shape[0], int(self.vcfg.replan_steps), D_ACTION, dtype=x_hat.dtype, device=x_hat.device)
        img = render(sdf[idx], origin[idx], x_hat[idx], self.path.index(idx), self.s[idx], self.spec,
                     int(self.vcfg.px), float(self.vcfg.view_m), min(int(self.vcfg.pred_frame), sdf.shape[1] - 1))
        st = vla_state(x_hat[idx], self.s[idx], self.path.index(idx), self.p.index(idx))
        img, st = img.cpu().numpy(), st.float().cpu().numpy()
        ins = [self.policy._input_transform({"observation/image": img[j], "observation/state": st[j],
                                             "prompt": self.prompts[i]}) for j, i in enumerate(idx.tolist())]
        jnp = self.jax.numpy
        batch = self.jax.tree.map(lambda *xs: jnp.stack([jnp.asarray(x) for x in xs]), *ins)
        from openpi.models import model as _model
        self.rng, key = self.jax.random.split(self.rng)
        act = np.asarray(self.policy._sample_actions(key, _model.Observation.from_dict(batch)))  # [G, H, 32]
        out = np.stack([self.policy._output_transform({"state": np.asarray(batch["state"][j]), "actions": act[j]})
                        ["actions"] for j in range(len(ins))])  # [G, H, D_ACTION]
        chunk = torch.zeros(x_hat.shape[0], out.shape[1], D_ACTION, dtype=x_hat.dtype, device=x_hat.device)
        chunk[idx] = torch.as_tensor(out, dtype=x_hat.dtype, device=x_hat.device)
        return chunk

    def __call__(self, x_hat: Tensor, sdf: Tensor, origin: Tensor, t: float) -> Tuple[Tensor, Tensor]:
        B = x_hat.shape[0]
        self.s = project_to_path(self.path, x_hat[:, :2], self.s.to(x_hat.device), 5.0)
        r = self.k % int(self.vcfg.replan_steps)
        if r == 0:
            self.chunk = self._sample(x_hat, sdf, origin)
        self.k += 1
        steer, force = actions_to_targets(self.chunk[:, r], self.p)
        u = targets_to_rates(x_hat, steer, force, self.p, self.dt)
        u = torch.where(self.goto.to(x_hat.device)[:, None], u, torch.zeros_like(u))
        return u, torch.ones(B, dtype=torch.bool, device=x_hat.device)


def load_policy(checkpoint_dir: str):
    # openpi policy of the kart LoRA config (scripts/colab/openpi_kart.py) from a training checkpoint step directory
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "colab"))
    import openpi_kart
    from openpi.policies import policy_config
    return policy_config.create_trained_policy(openpi_kart.train_config(), checkpoint_dir)


def vla_factory(ctx, seed: int) -> Callable[[Robot, Scene, Conditions, Tensor], VLA]:
    # -> make_controller for run_thetas: episodes [B] of the eval layout carry their unit's statement as the prompt
    vcfg = ctx.cfg.vla
    policy = load_policy(str(vcfg.checkpoint))
    unit_idx = ctx.layout.unit_idx

    def make(robot: Robot, scene: Scene, cond: Conditions, episodes: Tensor) -> VLA:
        prompts = [ctx.units[u].statement for u in unit_idx[episodes].tolist()]
        return VLA(policy, robot, scene, cond, prompts, ctx.rcfg, vcfg, seed)

    return make
