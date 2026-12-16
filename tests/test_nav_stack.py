import base64
import math

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from spec2mpc.baselines.nav_stack import goal_legs, nav2_overrides, scan, static_map
from spec2mpc.robots.kart import RuntimeConfig, load_fixed_kart
from spec2mpc.sim.occupancy import GridSpec, signed_distance
from spec2mpc.sim.scenes import generate_scenes


@pytest.fixture(scope="module")
def sim_cfg():
    return OmegaConf.load("configs/sim/default.yaml")


def test_scan_hits_wall_at_known_range():
    # a wall 3 m ahead (x >= 3) of a kart at the grid center facing +x: the forward beam reads 3 m, the rear beam inf
    spec = GridSpec(size_m=20.0, res_m=0.2, frame_offsets_s=(0.0,))
    occ = torch.zeros(1, 1, spec.n, spec.n, dtype=torch.bool)
    xs = -10 + (torch.arange(spec.n) + 0.5) * 0.2
    occ[0, 0, :, xs >= 3.0] = True
    sdf = signed_distance(occ, 0.2, chunk_bytes=1e9)
    x_hat = torch.zeros(1, 8)
    r = scan(sdf, torch.zeros(1, 2), x_hat, spec, 361, 9.0, 40)
    assert r[0, 180] == pytest.approx(3.0, abs=0.2)
    assert math.isinf(r[0, 0]) and math.isinf(r[0, 360])


def test_static_map_walls_outside_corridor(sim_cfg):
    sc = generate_scenes(1, sim_cfg, torch.Generator().manual_seed(0), "goto")
    m = static_map(sc, 0.2, 3.0)
    occ = np.frombuffer(base64.b64decode(m["occ"]), dtype=np.uint8).reshape(m["h"], m["w"])
    cell = lambda xy: occ[int((xy[1] - m["y0"]) / 0.2), int((xy[0] - m["x0"]) / 0.2)]  # noqa: E731
    path = sc.path.xy[0]
    assert all(cell(p) == 0 for p in path[:: 20].tolist())  # the centerline is free
    assert occ[0, 0] == 1 and occ.mean() > 0.2  # the margin outside the corridor is wall


def test_goal_legs(sim_cfg):
    g = goal_legs(generate_scenes(1, sim_cfg, torch.Generator().manual_seed(0), "goto"), 5.0)
    assert len(g) == 1 and len(g[0]) == 1
    lap = generate_scenes(1, sim_cfg, torch.Generator().manual_seed(0), "lap")
    legs = goal_legs(lap, 5.0)
    w = [p for leg in legs for p in leg]
    n = int(lap.n_laps[0]) * float(lap.path.length_m[0]) / 5.0
    assert abs(len(w) - n) <= 1
    assert len(legs) == 2 * int(lap.n_laps[0])  # half-lap legs
    start = np.array(lap.path.xy[0, 0].tolist())
    assert np.allclose(w[-1][:2], start, atol=0.5)  # ends where the laps end
    assert all(np.linalg.norm(np.array(leg[-1][:2]) - start) > 1.0 for leg in legs[:-1:2])  # mid-lap leg ends


def test_overrides_only_robot_description():
    rt = RuntimeConfig(control_rate_hz=20.0, solver_iters=2, perception_rate_hz=10.0)
    p = load_fixed_kart(OmegaConf.load("configs/robots/kart.yaml"), "evc", rt).params
    o = nav2_overrides(p, 0, 1.0)
    fp = o["controller_server"]["ros__parameters"]["FollowPath"]
    assert fp["vx_max"] == pytest.approx(float(p.v_max_mps[0])) and fp["motion_model"] == "Ackermann"
    assert set(fp) == {"vx_max", "vx_min", "vy_max", "wz_max", "ax_max", "ax_min", "motion_model",
                       "AckermannConstraints"}
