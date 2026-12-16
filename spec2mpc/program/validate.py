from __future__ import annotations

from spec2mpc.core import Program, RobotSpec, Scene, Term
from spec2mpc.program.vocab import ARM_LIKE, HELD_ROBOTS, SYMBOLS, UNTIL, VOCAB, TermSpec


# runtime-only UNTIL conditions, never offered to the executor (not in vocab.UNTIL): the RoboLab bench rewrites
# timeout stages to "reached" (P4, stages.Until)
_OFF = VOCAB["pose_to"].params["z_offset_m"]
RUNTIME_UNTIL = {"reached": TermSpec(["pointer", "pointer"], {
    "t_s": (0.0, 900.0), "tol_m": (0.0, 1.0), "min_s": (0.0, 600.0), "x_offset_m": _OFF, "y_offset_m": _OFF,
    "z_offset_m": _OFF}, None)}


def candidates(kind: str, robot: RobotSpec, scene: Scene) -> list[str]:
    # allowed values for one argument kind on this robot and scene
    ids = [e.id for e in scene.entities]
    if kind == "frame":
        return list(robot.frames)
    if kind == "pointer":
        return ids + [f for f in robot.frames if f not in ids]
    if kind == "path":
        return [e.id for e in scene.entities if e.kind == "path"]
    if kind == "body":
        return list(robot.frames) + ["robot"]
    if kind == "cloud":
        return ids + ["scene"]
    return list(SYMBOLS[kind])


def _held_object(t: Term, robot: RobotSpec, scene: Scene) -> bool:
    # pose_to(object, target) with another entity or frame as target: the term moves a held object (vocab.py)
    return (t.type == "pose_to" and robot.family in ARM_LIKE and "ee" in robot.frames and t.args[0] != t.args[1]
            and any(e.id == t.args[0] and e.kind == "object" for e in scene.entities))


def held_objects(robot: RobotSpec, scene: Scene) -> list[str]:
    # objects the grammar offers as the first pose_to argument: standalone scene objects. A fixture part
    # (drawer_0_handle of drawer_0) is perceived as an object and left out
    if robot.name not in HELD_ROBOTS or "ee" not in robot.frames:
        return []
    fixtures = [e.id for e in scene.entities if e.kind == "fixture"]
    return [e.id for e in scene.entities if e.kind == "object" and e.parent is None
            and not any(e.id.startswith(f + "_") for f in fixtures)]


def _check_term(t: Term, table: dict[str, TermSpec], robot: RobotSpec, scene: Scene) -> str | None:
    # first error code for one term, or None
    spec = table.get(t.type)
    if spec is None:
        return "unknown_term"
    if spec.families is not None and robot.family not in spec.families:
        return "wrong_family"
    if len(t.args) != len(spec.arg_kinds):
        return "invalid_reference"
    for a, kind in zip(t.args, spec.arg_kinds):
        if a in candidates(kind, robot, scene) or (kind == "frame" and _held_object(t, robot, scene)):
            continue
        # a frame slot naming a frame this robot lacks is unknown_frame; everything else is a bad pointer
        return "unknown_frame" if kind == "frame" else "invalid_reference"
    for k, v in t.params.items():
        lo, hi = spec.params.get(k, (float("nan"), float("nan")))  # unknown param names fail the range test
        if not lo <= v <= hi:
            return "param_out_of_range"
    return None


def validate(program: Program, robot: RobotSpec, scene: Scene) -> list[str]:
    # error codes, at most one per term (empty list means valid):
    # unknown_term, unknown_frame, invalid_reference, param_out_of_range, wrong_family
    errs = []
    for st in program.stages:
        for t in st.terms:
            if (e := _check_term(t, VOCAB, robot, scene)) is not None:
                errs.append(e)
        if (e := _check_term(st.until, RUNTIME_UNTIL if st.until.type in RUNTIME_UNTIL else UNTIL, robot,
                             scene)) is not None:
            errs.append(e)
    return errs
