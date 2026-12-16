from __future__ import annotations

from spec2mpc.core import RobotSpec, Scene
from spec2mpc.program.validate import candidates, held_objects
from spec2mpc.program.vocab import UNTIL, VOCAB, TermSpec

# JSON schema for vLLM guided decoding (xgrammar backend). Only flat keywords are used:
# type, enum, properties, required, items, prefixItems, minItems/maxItems, minimum/maximum,
# anyOf, additionalProperties false. No $ref. The decoded JSON has the Program.to_json() shape.


def _args_array(slots: list[list[str]]) -> dict:
    # one enum per positional arg
    n = len(slots)
    out = {"type": "array", "minItems": n, "maxItems": n}
    if n:
        out["prefixItems"] = [{"type": "string", "enum": vals} for vals in slots]
    out["items"] = False
    return out


def _held_args(robot: RobotSpec, scene: Scene) -> list[dict]:
    # pose_to(object, target) per held object: target is the ee (the grasp) or another scene entity
    # that is not attached to the object (its own grasp points move with it)
    targets = [p for p in candidates("pointer", robot, scene) if p == "ee" or p not in robot.frames]
    return [_args_array([[o], [p for p in targets if p != o and p not in scene.attached(o)]])
            for o in held_objects(robot, scene)]


def _args_schema(spec: TermSpec, robot: RobotSpec, scene: Scene) -> dict | None:
    # None when some arg slot has no allowed value on this robot and scene
    slots = []
    for kind in spec.arg_kinds:
        vals = candidates(kind, robot, scene)
        if not vals:
            return None
        slots.append(vals)
    return _args_array(slots)


def _term_variants(table: dict[str, TermSpec], robot: RobotSpec, scene: Scene) -> list[dict]:
    out = []
    for name, spec in table.items():
        if spec.families is not None and robot.family not in spec.families:
            continue
        args = _args_schema(spec, robot, scene)
        if args is None:
            continue
        if name == "pose_to" and (held := _held_args(robot, scene)):
            args = {"anyOf": [args] + held}
        params = {"type": "object", "additionalProperties": False,
                  "properties": {k: {"type": "number", "minimum": lo, "maximum": hi}
                                 for k, (lo, hi) in spec.params.items()}}
        out.append({"type": "object", "additionalProperties": False, "required": ["type", "args", "params"],
                    "properties": {"type": {"type": "string", "enum": [name]}, "args": args, "params": params}})
    return out


def json_schema(robot: RobotSpec, scene: Scene) -> dict:
    # schema restricting term types to VOCAB for this family, pointer args to scene ids and robot frames,
    # and params to their ranges
    stage = {"type": "object", "additionalProperties": False, "required": ["terms", "until"],
             "properties": {"terms": {"type": "array", "items": {"anyOf": _term_variants(VOCAB, robot, scene)}},
                            "until": {"anyOf": _term_variants(UNTIL, robot, scene)}}}
    return {"type": "object", "additionalProperties": False, "required": ["stages"],
            "properties": {"stages": {"type": "array", "minItems": 1, "items": stage}}}
