"""LLM baselines (CLAUDE.md §8.1 items 4-5, LanguageMPC-style): an LLM reads the statement, a robot spec sheet, a path
summary and the Theta term descriptions, and returns theta in the canonical box. llm_fewshot adds k train
(statement, theta*) examples. No rubric content reaches the prompt.

Thetas are queried once by scripts/run_llm_baseline.py (network and the `llm` extra) and cached as JSON keyed by
(statement, problem_id), so the eval reads fixed thetas on any machine and every rerun scores the same answers.
"""
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from omegaconf import DictConfig

from spec2mpc.mpc.theta import COST_NAMES, THETA_NAMES, theta_bounds
from spec2mpc.sim.problems import Problems

MODES = ("llm_zeroshot", "llm_fewshot")
TERMS = {
    "w_progress": "reward for progress along the path",
    "w_contour": "penalty on lateral (contouring) error from the path",
    "w_lag": "penalty on longitudinal (lag) error of the path projection",
    "w_speed_ref": "penalty on deviation from the reference speed v_ref * v_max",
    "w_accel": "penalty on acceleration magnitude",
    "w_jerk": "penalty on the rate of change of the inputs (smoothness)",
    "w_effort": "penalty on normalized actuator effort (steering, throttle)",
    "w_clearance": "soft penalty for getting close to obstacles and boundaries",
    "w_slack": "penalty on soft-constraint slack (how hard constraints are held)",
    "c_vmax": "speed limit as a fraction of the robot's max speed",
    "c_alat": "lateral acceleration limit as a fraction of the robot's max lateral acceleration",
    "c_along": "longitudinal acceleration limit as a fraction of the robot's max longitudinal acceleration",
    "c_margin": "inflation of obstacles and boundaries, meters",
    "v_ref": "reference speed as a fraction of max speed (used through w_speed_ref)",
}
SYSTEM = ("You tune a model predictive controller (MPCC) for an autonomous kart. You are given what the user wants, the "
          "robot, the path, and the controller's parameters. Choose the parameter values that best serve what the user "
          "wants on this robot and path. The controller enforces its own safety floors.")


def theta_spec(mpc_cfg: DictConfig) -> str:
    # -> one line per Theta entry: meaning, range and default
    lo, hi = theta_bounds(mpc_cfg)
    nom = mpc_cfg.constraints.nominal
    out = []
    for i, n in enumerate(THETA_NAMES):
        if n in COST_NAMES:
            rng = (f"log-multiplier on the nominal weight {float(mpc_cfg.w_nom[n]):g} (weight = nominal * exp(value)), "
                   f"range [{lo[i]:g}, {hi[i]:g}], default 0")
        else:
            rng = f"range [{lo[i]:g}, {hi[i]:g}], default {float(nom[n]):g}"
        out.append(f"- {n}: {TERMS[n]}; {rng}")
    return "\n".join(out)


def robot_text(problems: Problems, i: int) -> str:
    # -> spec sheet of problem i's robot (dynamics limits, perception profile, runtime)
    p, q, rt = problems.robot.params, problems.robot.perception, problems.robot.runtime
    f = lambda t: float(t[i])  # noqa: E731
    return "\n".join([
        f"- mass {f(p.mass_kg):.0f} kg, wheelbase {f(p.wheelbase_m):.2f} m, width {f(p.width_m):.2f} m, "
        f"length {f(p.length_m):.2f} m",
        f"- max speed {f(p.v_max_mps):.1f} m/s, max lateral accel {f(p.a_lat_max_mps2):.1f} m/s^2, "
        f"max longitudinal accel {f(p.a_long_max_mps2):.1f} m/s^2",
        f"- max steer {f(p.max_steer_rad):.2f} rad, min turn radius {f(p.min_turn_radius_m):.1f} m, "
        f"nominal tire friction {f(p.mu_nominal):.2f}, actuator delay {f(p.actuator_delay_s) * 1000:.0f} ms",
        f"- perception: range {f(q.range_m):.0f} m, field of view {f(q.fov_rad):.2f} rad, localization noise "
        f"{f(q.loc_noise_std_m):.2f} m, latency {f(q.latency_s) * 1000:.0f} ms, "
        f"{'predicts' if bool(q.has_prediction[i]) else 'does not predict'} moving objects",
        f"- runtime: control rate {rt.control_rate_hz:g} Hz, {rt.solver_iters} solver iterations per step"])


def path_text(problems: Problems, i: int) -> str:
    # -> summary of problem i's path from the planner and the static scene (curvature, clearance, obstacles)
    sc, tok, wb = problems.scene, problems.path_tok[i], float(problems.robot.params.wheelbase_m[i])
    kind = (f"closed lap, {int(sc.n_laps[i])} laps" if problems.task[i] == "lap"
            else f"go-to: open path ending at a goal (tolerance {float(sc.goal_tol_m[i]):.1f} m)")
    kr = tok[:, 0].abs() / float(problems.robot.params.min_turn_radius_m[i])  # curvature, 1/m
    clear = torch.minimum(tok[:, 1], tok[:, 2]) * wb  # m
    return "\n".join([
        f"- {kind}, path length {float(sc.path.length_m[i]):.0f} m",
        f"- curvature: mean {float(kr.mean()):.3f} 1/m, max {float(kr.max()):.3f} 1/m "
        f"(tightest radius {1.0 / max(float(kr.max()), 1e-6):.1f} m)",
        f"- clearance to the nearest boundary or obstacle along the path: min {float(clear.min()):.1f} m, "
        f"median {float(clear.median()):.1f} m",
        f"- {int((sc.obstacles_r[i] > 0).sum())} static obstacles, {int((sc.ped_r[i] > 0).sum())} pedestrians"])


def user_prompt(statement: str, robot: str, path: str, spec: str, examples: Sequence[Tuple[str, str, Dict[str, float]]]) -> str:
    # examples: (statement, task, theta) train demonstrations, empty for zero-shot
    parts = [f"What the user wants:\n\"{statement}\"", f"Robot:\n{robot}", f"Path:\n{path}", f"Controller parameters:\n{spec}"]
    if examples:
        ex = "\n".join(f"- \"{s}\" ({t}): " + json.dumps({k: round(v, 3) for k, v in th.items()}) for s, t, th in examples)
        parts.append("Parameters that scored well for other requests (tuned on other robots and paths):\n" + ex)
    parts.append("Return a value for every parameter.")
    return "\n\n".join(parts)


def output_schema() -> dict:
    return {"type": "object", "properties": {n: {"type": "number"} for n in THETA_NAMES},
            "required": list(THETA_NAMES), "additionalProperties": False}


def clip_theta(values: Dict[str, float], mpc_cfg: DictConfig) -> List[float]:
    # LLM answer -> values [14] in THETA_NAMES order, clipped to the Theta box
    lo, hi = theta_bounds(mpc_cfg)
    return [min(max(float(values[n]), float(lo[i])), float(hi[i])) for i, n in enumerate(THETA_NAMES)]


def load_llm_theta(path: Path) -> Dict[Tuple[str, str], List[float]]:
    # cache file {"records": [{"statement", "problem_id", "theta"}, ...]} -> (statement, problem_id) -> theta values [14]
    recs = json.loads(Path(path).read_text())["records"]
    return {(r["statement"], r["problem_id"]): r["theta"] for r in recs}
