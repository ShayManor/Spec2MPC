"""Task ideas from released task libraries, one JSON line each: {"source", "name", "description", "domain"}.
The author step draws an idea and rewrites it as a task type in our vocabulary (or rejects it).

  python -m spec2mpc.taskgen.seed_ideas --repos ~/languagespec-ops/taskgen/repos --out data/taskgen/seed_ideas.jsonl
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
from pathlib import Path


def _doc(path: Path) -> str:
    try:
        tree = ast.parse(path.read_text(errors="ignore"))
    except SyntaxError:
        return ""
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.Module)) and (d := ast.get_docstring(node)):
            return " ".join(d.split())
    return ""


def _words(stem: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", " ", stem).replace("_", " ").replace("-", " ").lower().strip()


def gensim(repo: Path) -> list[dict]:
    out = []
    for f in ("base_tasks.json", "generated_tasks.json"):
        p = repo / "GenSim" / "prompts" / "data" / f
        if p.exists():
            for name, d in json.loads(p.read_text()).items():
                out.append({"source": "GenSim", "name": name, "description": d.get("task-description", ""),
                            "domain": "tabletop"})
    return out


def gensim2(repo: Path) -> list[dict]:
    out = []
    for sub in ("origin_tasks", "primitive_tasks", "longhorizon_tasks"):
        for p in sorted((repo / "GenSim2" / "gensim2" / "env" / "task" / sub).glob("*.py")):
            if p.stem != "__init__":
                out.append({"source": "GenSim2", "name": p.stem, "description": _doc(p) or _words(p.stem),
                            "domain": "articulated"})
    return out


def robocasa(repo: Path) -> list[dict]:
    out = []
    root = repo / "robocasa" / "robocasa" / "environments" / "kitchen"
    for p in sorted(root.rglob("*.py")):
        try:
            tree = ast.parse(p.read_text(errors="ignore"))
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                d = ast.get_docstring(node) or ""
                out.append({"source": "RoboCasa", "name": node.name,
                            "description": " ".join(d.split()[:60]) or _words(node.name), "domain": "kitchen"})
    return out


def omni_epic(repo: Path) -> list[dict]:
    out = []
    for p in sorted((repo / "omni-epic" / "omni_epic" / "envs").glob("*/*.py")):
        if p.stem not in ("base", "__init__"):
            out.append({"source": "OMNI-EPIC", "name": f"{p.parent.name}/{p.stem}",
                        "description": _doc(p) or _words(p.stem), "domain": "locomotion"})
    return out


def robogen(repo: Path) -> list[dict]:
    return [{"source": "RoboGen", "name": p.name, "description": _words(p.name), "domain": "articulated"}
            for p in sorted((repo / "RoboGen" / "example_tasks").iterdir()) if p.is_dir()]


def highway(repo: Path) -> list[dict]:
    out = []
    for p in sorted((repo / "HighwayEnv" / "highway_env" / "envs").glob("*_env.py")):
        tree = ast.parse(p.read_text(errors="ignore"))
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and not node.name.startswith(("Connected", "Abstract")):
                d = " ".join((ast.get_docstring(node) or "").split()[:60])
                out.append({"source": "HighwayEnv", "name": node.name, "description": d or _words(node.name),
                            "domain": "driving"})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", default="~/languagespec-ops/taskgen/repos")
    ap.add_argument("--out", default="data/taskgen/seed_ideas.jsonl")
    a = ap.parse_args()
    repo = Path(os.path.expanduser(a.repos))
    rows = gensim(repo) + gensim2(repo) + robocasa(repo) + omni_epic(repo) + robogen(repo) + highway(repo)
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    from collections import Counter
    print(len(rows), dict(Counter(r["source"] for r in rows)))


if __name__ == "__main__":
    main()
