import math

import torch
from omegaconf import OmegaConf

from spec2mpc.baselines.vla import render, vla_state
from spec2mpc.robots.kart import RuntimeConfig, load_fixed_kart
from spec2mpc.sim.occupancy import GridSpec, signed_distance
from spec2mpc.sim.scenes import generate_scenes


def test_render_is_egocentric():
    # a wall 5 m ahead of a kart heading +y: red appears in the top rows only; the path through the kart is green
    spec = GridSpec(size_m=20.0, res_m=0.2, frame_offsets_s=(0.0, 0.5, 1.0))
    occ = torch.zeros(1, 3, spec.n, spec.n, dtype=torch.bool)
    ys = -10 + (torch.arange(spec.n) + 0.5) * 0.2
    occ[0, :, ys >= 5.0, :] = True
    sdf = signed_distance(occ, 0.2, chunk_bytes=1e9)
    sc = generate_scenes(1, OmegaConf.load("configs/sim/default.yaml"), torch.Generator().manual_seed(0), "goto")
    x_hat = torch.zeros(1, 8)
    x_hat[0, :2] = sc.path.xy[0, 40]
    x_hat[0, 2] = math.pi / 2
    origin = x_hat[:, :2].clone()
    img = render(sdf, origin, x_hat, sc.path, torch.tensor([10.0]), spec, 100, 20.0, 2)
    assert img.shape == (1, 100, 100, 3) and img.dtype == torch.uint8
    red = img[0, :, :, 0] > 0
    assert red[:20].float().mean() > 0.9 and not red[30:].any()  # wall at 5 m ahead = rows above 25
    assert (img[0, :, :, 1] > 0).sum() > 50  # the path is drawn
    p = load_fixed_kart(OmegaConf.load("configs/robots/kart.yaml"), "evc", RuntimeConfig(20.0, 2, 10.0)).params
    s = vla_state(x_hat, torch.tensor([10.0]), sc.path, p)
    assert s.shape == (1, 8) and torch.isfinite(s).all()
