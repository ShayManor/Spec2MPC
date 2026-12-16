"""Shared helpers for the road-driving sources (highway, scenarionet): family scaling and traffic.

Road scenes are built for cars (about 2 m wide). The kart drives them at full size, as on CommonRoad; the small
ground robots (rover2d, mobile_base) drive a miniature, scaled by robot width / car width, the same rule tracks.py
uses for F1TENTH maps. Time is stretched by k >= 1 so the fastest scenario speed maps to SPEED_FRAC of the robot's
top speed: positions scale by s, times by k, speeds by s / k, and the traffic keeps its timing relative to the
robot. Traffic is replayed, never reactive; mocap bodies follow `trajectories()` and hold their last state after
the recording ends.
"""
from __future__ import annotations

import numpy as np

from spec2mpc.core import Entity
from spec2mpc.tasks.scenes import LAYOUT
from spec2mpc.tasks.sources import _nav as N

FAMILIES = ("kart", "rover2d", "mobile_base")
MEMBER = {"kart": ("kart",), "rover2d": ("rover2d",), "mobile_base": ("diffdrive", "omni")}
WIDTH_M = {"kart": 1.1, "rover2d": 0.4, "mobile_base": 0.5}  # robot body widths (registry models)
VMAX_MPS = {"kart": 17.5, "rover2d": 2.0, "mobile_base": 1.2}  # nominal top speeds (actuator limits)
CAR_WIDTH_M = 2.0
SPEED_FRAC = 0.6
HORIZON_SLACK = 1.5
MAX_HORIZON_S = 600.0
OBST_HALF_H_M = 0.75  # traffic box half-height at scale 1


def scale(family: str) -> float:
    return 1.0 if family == "kart" else WIDTH_M[family] / CAR_WIDTH_M


def stretch(v_src_mps: float, family: str) -> float:
    return max(1.0, v_src_mps * scale(family) / (SPEED_FRAC * VMAX_MPS[family]))


def horizon(src_horizon_s: float, family: str, v_src_mps: float) -> float:
    return float(min(MAX_HORIZON_S, round(HORIZON_SLACK * src_horizon_s * stretch(v_src_mps, family), 1)))


def a_nom(family: str) -> float:
    # nominal acceleration of the family (configs/v2/goals.yaml), for the graded accel term
    from spec2mpc.tasks.goals import CFG

    return float(CFG["families"][family]["a_nom_mps2"])


def base_height(family: str) -> float:
    return float(LAYOUT[family]["base_height_m"])


def traffic(w: N.World, eid: str, label: str, traj: np.ndarray, half_xy: np.ndarray, s: float,
            moving: bool) -> Entity:
    # traj [T, 4] (t_s, x, y, yaw) already scaled; a mocap box when moving, else a static box
    half = np.r_[np.asarray(half_xy, np.float64), OBST_HALF_H_M * s]
    xyz = np.c_[traj[:, 1:3], np.full(len(traj), half[2])]
    if moving:
        w.mocap_box(eid, list(half), list(xyz[0]), float(traj[0, 3]))
    else:
        w.geom(eid, "box", list(half), list(xyz[0]), float(traj[0, 3]), "0.5 0.5 0.6 1")
    return Entity(eid, label, "object", N.pose7(xyz[0], float(traj[0, 3])), half, xyz if moving else None, None)
