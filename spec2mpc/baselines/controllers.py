"""Adapters that turn a non-MPC controller's commands into the kart's rate inputs (delta_rate, F_rate)."""
from typing import Tuple

import torch
from torch import Tensor

from spec2mpc.robots.kart import KartParams
from spec2mpc.robots.kart_dynamics import GRAVITY_MPS2


def targets_to_rates(x: Tensor, steer_rad: Tensor, force_N: Tensor, p: KartParams, dt_s: float) -> Tensor:
    # x [B,NX], steer_rad / force_N [B] actuator targets -> u [B,NU] rates that reach the clamped targets in dt_s
    steer = torch.maximum(torch.minimum(steer_rad, p.max_steer_rad), -p.max_steer_rad)
    force = torch.maximum(torch.minimum(force_N, p.max_drive_force_N), -p.max_brake_force_N)
    d_rate = (steer - x[:, 6]) / dt_s
    f_rate = (force - x[:, 7]) / dt_s
    d_rate = torch.maximum(torch.minimum(d_rate, p.max_steer_rate_radps), -p.max_steer_rate_radps)
    f_rate = torch.maximum(torch.minimum(f_rate, p.max_force_rate_Nps), -p.max_force_rate_Nps)
    return torch.stack([d_rate, f_rate], dim=1)


def cmd_vel_to_targets(x: Tensor, v_mps: Tensor, omega_radps: Tensor, p: KartParams, speed_tau_s: float,
                       min_speed_mps: float, brake_vx_eps_mps: float) -> Tuple[Tensor, Tensor]:
    # base driver for a forward (v, omega) command on an Ackermann kart: x [B,NX], v / omega [B]
    # -> (steer_rad [B], force_N [B]); steer from the bicycle relation omega = v tan(delta) / L (v floored at
    # min_speed_mps), force from a first-order speed loop (time constant speed_tau_s) plus rolling and drag feedforward
    v_ref = torch.clamp(v_mps, min=min_speed_mps)
    steer = torch.atan(omega_radps * p.wheelbase_m / v_ref)
    vx = x[:, 3]
    acc = (v_mps.clamp(min=0.0) - vx) / speed_tau_s
    force = (p.mass_kg * acc + p.c_rr * p.mass_kg * GRAVITY_MPS2 * torch.tanh(vx / brake_vx_eps_mps)
             + p.c_drag * vx * vx.abs())
    return steer, force
