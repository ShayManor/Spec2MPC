"""The only names a generated task-type module may use (besides numpy and math).

A task-type module (data/taskgen/types/<name>.py) follows GenSim's pattern of one LLM-written file per task, in
our vocabulary: scene additions built with the scene builder `b`, a builder that returns the hidden test as a
`Built`, command templates, and seed programs for the oracle (GenSim2's solver configs). Everything here is a
re-export of the existing generator, oracle and program modules; nothing is redefined.
"""
from __future__ import annotations

import math

import numpy as np

from spec2mpc.core import Program, RobotSpec, Scene, Stage, TaskCard, Term
from spec2mpc.oracle.seeds import (GRASP_Z, Goal, _T as T, _anchor as anchor, _carry_stages as carry_stages, _ext as ext,
                                   _grasp_stages as grasp_stages, _level as level, _offs as offs,
                                   corridor_path)
from spec2mpc.tasks.goals import (Built, _G as G, _P as P, _ids as ids, _label as label, _manip_dist as manip_dist,
                                  _obstacles as obstacles, _objects as objects, _others as others, _pos as pos,
                                  _xy_dist as xy_dist, _yaw_pose as yaw_pose, GRASPABLE)
from spec2mpc.tasks.scenes import (COLORS, IDENT, OBJECTS, WALL_THICK_M, _goal_z as goal_z, _on_table as on_table,
                                   _resample as resample, _scatter as scatter, _table as table, layout, quat_yaw)


def st(terms: list[Term], until: Term) -> Stage:
    return Stage(terms, until)


def timeout(t_s: float) -> Term:
    return T("timeout", t_s=t_s)


def ee_home(robot: RobotSpec) -> np.ndarray:
    """[7] world pose (xyz, quaternion wxyz) of the arm's ee frame at reset, which grasp_stages keeps."""
    from spec2mpc.mpc.sampling.env import start_qpos
    from spec2mpc.robots.v2 import build_model, robot_frames_as_entities
    q = start_qpos(build_model(robot), robot.family, None)
    return np.asarray(next(e for e in robot_frames_as_entities(robot, q) if e.id == "ee").pose, float)


__all__ = ["ee_home", "GRASP_Z", "Goal", "math", "np", "Program", "RobotSpec", "Scene", "Stage", "TaskCard", "Term", "T", "st", "timeout",
           "anchor", "carry_stages", "ext", "grasp_stages", "level", "offs", "corridor_path", "Built", "G", "P",
           "ids", "label", "manip_dist", "obstacles", "objects", "others", "pos", "xy_dist", "yaw_pose", "GRASPABLE",
           "COLORS", "IDENT", "OBJECTS", "WALL_THICK_M", "goal_z", "on_table", "resample", "scatter", "table",
           "layout", "quat_yaw"]
