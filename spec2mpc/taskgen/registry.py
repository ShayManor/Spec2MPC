"""Register generated task types (data/taskgen/types/*.py) into the existing generator at import time.

A type joins spec2mpc.tasks.goals.GOALS and BUILDERS under its NAME, and a type with its own scene joins
spec2mpc.tasks.scenes._KINDS and SCENE_KINDS as "tg_<NAME>". Cards then rebuild their scene and test from the goal
name through the unchanged paths (cards.build_scene, MjSimEnv.world_of, oracle search), in any process that has
called register_all() first.
"""
from __future__ import annotations

import importlib.util
import sys
import zlib
from pathlib import Path
from types import ModuleType
from typing import Callable

import numpy as np

from spec2mpc.core import Program, TaskCard

ROOT = Path(__file__).resolve().parent.parent.parent
TYPES_DIR = ROOT / "data" / "taskgen" / "types"
REQUIRED = ("NAME", "FAMILIES", "SCENE", "OVERHEAD_S", "HORIZON_S", "TEMPLATES", "build", "programs")

MODULES: dict[str, ModuleType] = {}


ALLOWED_IMPORT = "spec2mpc.taskgen.api"
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "getattr", "setattr", "delattr", "globals",
                "locals", "vars", "input", "breakpoint", "memoryview", "help", "exit", "quit"}
# numpy and module attributes that reach files, native code or other modules
BANNED_ATTRS = {"load", "loads", "save", "savez", "savez_compressed", "savetxt", "loadtxt", "genfromtxt", "fromfile",
                "tofile", "memmap", "DataSource", "ctypeslib", "ctypes", "lib", "f2py", "distutils", "testing",
                "os", "sys", "subprocess", "importlib", "builtins", "dump", "dumps", "fromregex"}


def gate(src: str) -> list[str]:
    """Static gate on generated code before it runs: the only import is the api star import, no dunder names or
    attributes, no builtins that reach files, code objects or other modules."""
    import ast
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [f"syntax: {e}"]
    errs = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import) or (isinstance(n, ast.ImportFrom) and
                                         (n.module != ALLOWED_IMPORT or [a.name for a in n.names] != ["*"])):
            errs.append(f"line {n.lineno}: only `from {ALLOWED_IMPORT} import *` is allowed")
        elif isinstance(n, ast.Name) and (n.id in BANNED_NAMES or n.id.startswith("__")):
            errs.append(f"line {n.lineno}: name {n.id} is not allowed")
        elif isinstance(n, ast.Attribute) and (n.attr.startswith("_") or n.attr in BANNED_ATTRS):
            errs.append(f"line {n.lineno}: attribute {n.attr} is not allowed")
    return errs


def load_module(path: Path) -> ModuleType:
    if errs := gate(path.read_text()):
        raise ValueError(f"{path.name}: gate: " + "; ".join(errs[:5]))
    name = f"spec2mpc_taskgen_types.{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    if missing := [k for k in REQUIRED if not hasattr(mod, k)]:
        raise ValueError(f"{path.name}: missing {missing}")
    return mod


def scene_kind_of(mod: ModuleType) -> str:
    return f"tg_{mod.NAME}" if mod.SCENE == "new" else mod.SCENE


def register(mod: ModuleType) -> None:
    from spec2mpc.tasks import goals, scenes
    if mod.NAME in goals.GOALS and mod.NAME not in MODULES:
        raise ValueError(f"type {mod.NAME} clashes with an existing goal")
    kind = scene_kind_of(mod)
    if mod.SCENE == "new":
        crc = zlib.crc32(kind.encode())

        def build_scene(b, robot, _m=mod, _crc=crc):
            # own rng stream: make_scene seeds by SCENE_KINDS.index, which depends on registration order
            b.rng = np.random.default_rng([b.seed, _crc])
            _m.scene(b, robot)

        scenes._KINDS[kind] = build_scene
        if kind not in scenes.SCENE_KINDS:
            scenes.SCENE_KINDS = scenes.SCENE_KINDS + (kind,)
    elif kind not in scenes._KINDS:
        raise ValueError(f"{mod.NAME}: unknown scene kind {kind}")
    spec = goals.GoalSpec(mod.NAME, tuple(mod.FAMILIES), (kind,), mod.build, tuple(goals.STYLES),
                          tuple(mod.TEMPLATES), float(mod.OVERHEAD_S), float(mod.HORIZON_S))
    goals.GOALS[mod.NAME] = spec
    goals.BUILDERS[mod.NAME] = mod.build
    MODULES[mod.NAME] = mod


def unregister(name: str) -> None:
    from spec2mpc.tasks import goals, scenes
    mod = MODULES.pop(name, None)
    if mod is None:
        return
    goals.GOALS.pop(name, None)
    goals.BUILDERS.pop(name, None)
    if mod.SCENE == "new":
        kind = scene_kind_of(mod)
        scenes._KINDS.pop(kind, None)
        scenes.SCENE_KINDS = tuple(k for k in scenes.SCENE_KINDS if k != kind)


def register_all(types_dir: Path = TYPES_DIR, names: list[str] | None = None) -> list[str]:
    out = []
    for p in sorted(types_dir.glob("*.py")):
        if names is not None and p.stem not in names:
            continue
        register(load_module(p))
        out.append(p.stem)
    return out


def drafts(card: TaskCard) -> list[Program]:
    """The type's seed programs for this card (empty for a goal that is not a generated type)."""
    mod = MODULES.get(card.public.goal or "")
    if mod is None:
        return []
    from spec2mpc.oracle.search import ground_truth_scene
    scene = ground_truth_scene(card)
    return list(mod.programs(card, scene, card.public.robot))


