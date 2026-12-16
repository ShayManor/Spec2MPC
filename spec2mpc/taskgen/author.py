"""Author step (GenSim's task-code generation in our vocabulary): an LLM picks one idea from a sample of released
task libraries and writes a task-type module; the static check runs and its errors go back for up to `repairs`
fixes. Accepted modules go to data/taskgen/types/, every attempt (prompt sizes, tokens, cost, errors) to a log.

  python -m spec2mpc.taskgen.author --domain arm --n 6 --cap-usd 6
"""
from __future__ import annotations

import argparse
import inspect
import json
import re
import time
from pathlib import Path

import numpy as np
import yaml

from spec2mpc.taskgen import registry

ROOT = registry.ROOT
DATA = ROOT / "data" / "taskgen"
MODEL = "gpt-6.1-sol"
USD_IN, USD_OUT = 2.0e-6, 10.0e-6  # per token, as scripts/v2/frontier_gen.py; reasoning tokens bill as output
DOMAINS = {  # pilot robots and the families and seed-idea domains of each authoring domain
    "arm": {"robots": ["panda"], "families": ["arm"], "ideas": ["tabletop", "kitchen", "articulated"]},
    "driving": {"robots": ["kart", "diffdrive"], "families": ["kart", "mobile_base", "rover2d"],
                "ideas": ["driving", "locomotion"]},
}


def _src(obj) -> str:
    return inspect.getsource(obj)


def _comments(path: Path, names: list[str]) -> str:
    # "name(args): comment lines" for each def in names, from the module's source
    lines, out = path.read_text().splitlines(), []
    for i, ln in enumerate(lines):
        m = re.match(r"def (\w+)\(", ln)
        if m and m.group(1) in names:
            doc = []
            for nxt in lines[i + 1:i + 8]:
                s = nxt.strip()
                if s.startswith("#"):
                    doc.append(s.lstrip("# "))
                elif s.startswith(('"""', "a,", "a ")) or not s:
                    continue
                else:
                    break
            out.append(f"  {m.group(1)}: {' '.join(doc)}")
    return "\n".join(out)


def reference() -> str:
    """The API and vocabulary reference sent with every request (built from the live source)."""
    from spec2mpc.program.vocab import SYMBOLS, UNTIL, VOCAB
    from spec2mpc.rubric.v2 import graded, predicates
    from spec2mpc.tasks import goals, scenes
    from spec2mpc.taskgen import api
    pred_doc = predicates.__doc__.split("Predicate dict format")[0]
    preds = _comments(Path(predicates.__file__), list(predicates.PREDICATES))
    grad = _comments(Path(graded.__file__), list(graded.GRADED) + list(graded.PENALTIES))
    vocab = "\n".join(f"  {k}({', '.join(v.arg_kinds)}; {', '.join(v.params)})" for k, v in VOCAB.items())
    until = "\n".join(f"  {k}({', '.join(v.arg_kinds)}; {', '.join(v.params)})" for k, v in UNTIL.items())
    cfg = yaml.safe_load(goals.GOALS_CFG.read_text())
    existing = "\n".join(f"  {n}: families {g['families']}, scenes {g['scene_kinds']}, e.g. \"{g['templates'][0]}\""
                         for n, g in cfg["goals"].items())
    return "\n\n".join([
        "## Trace (what predicates read)\n" + pred_doc,
        "## Predicates (P(name, *args, **params) -> dict)\n" + preds,
        "## Graded terms and penalties (G(name, *args, good=, bad= | weight=))\n" + grad,
        "## Program terms (T(type, *args, **params)); a stage is st([terms], until_term)\n" + vocab
        + f"\n  symbols: {SYMBOLS}\n  until conditions:\n" + until,
        "## Existing task types (do not duplicate)\n" + existing,
        "## api module (from spec2mpc.taskgen.api import *)\n" + _src(api),
        "## Scene builder b (class _B)\n" + _src(scenes._B),
        "## Layout per family (layout(robot, key))\n" + json.dumps(scenes.LAYOUT),
        "## Existing scene: tabletop\n" + _src(scenes._table) + _src(scenes._tabletop),
        "## Existing scene: road\n" + _src(scenes._road),
        "## Existing builders\n" + "".join(_src(getattr(goals, f)) for f in
                                           ("_place", "_push", "_go_to", "_park", "_drive_lap", "Built")),
        "## Style terms added to every card automatically\n" + _src(goals.style_terms),
    ])


INSTRUCTIONS = """You write new task types for a benchmark where a model turns a short spoken command into an MPC \
program for a robot. A task type is one Python module, instantiated over many scene seeds and robots. It defines:
  NAME (snake_case, new), FAMILIES (tuple of robot families), SCENE ("new" to build a scene in scene(b, robot), or
  an existing scene kind name to reuse it unchanged), OVERHEAD_S, HORIZON_S (seconds), TEMPLATES (command
  templates whose {slots} come from Built.slots), scene(b, robot) when SCENE == "new",
  build(s, r, robot) -> Built (the hidden test), programs(card, s, robot) -> list[Program] (seed programs that a
  rubric-aware search refines with CEM; give 2 to 4 that should nearly solve the task).
Rules:
- Import only `from spec2mpc.taskgen.api import *` (numpy is np, math is math). No other imports, no file or
  network access.
- The task must be new: not a paraphrase or re-skin of an existing task type listed below.
- Build on the seed idea you choose from the list given, adapted to what these robots and our MuJoCo scenes can do:
  free objects (b.obj with OBJECTS types), static box fixtures, walls, regions, paths. No new joints or mechanisms.
- The test uses only the predicates, graded terms and penalties listed. It must be false at the start (the
  do-nothing program must fail), physically achievable by the robot within HORIZON_S, and reachable (arm objects
  on the table inside reach_m; ground scenes scaled with layout(robot, "half_len_m") or "arena_m").
- Commands never state a number, tolerance or limit; the test holds those. Styles (fast, careful, gentle, ...) are
  appended by the generator, so templates describe only what to do.
- Every predicate argument is a scene entity id, a robot frame (arm: "ee", "base"; ground: "base"), "robot" or
  "floor". Every random choice uses b.rng in scene() and r in build().
- Arm robots grasp only from above with the existing grasp_stages helper; a gripper object must be one of
  OBJECTS. Ground robots: kart (car-like, large, fast, cannot turn in place), diffdrive (small differential drive),
  rover2d (small). Give ground scenes clear space around the robot start at the origin, heading +x.
Return JSON: {"idea": "<source/name of the idea used>", "name": NAME, "why_new": "<one sentence>",
"code": "<the full module>"}."""


def _schema() -> dict:
    return {"type": "object", "additionalProperties": False, "required": ["idea", "name", "why_new", "code"],
            "properties": {k: {"type": "string"} for k in ("idea", "name", "why_new", "code")}}


def _ideas(domain: str, k: int, rng: np.random.Generator) -> list[dict]:
    rows = [json.loads(ln) for ln in (DATA / "seed_ideas.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["domain"] in DOMAINS[domain]["ideas"]]
    return [rows[i] for i in rng.choice(len(rows), min(k, len(rows)), replace=False)]


def user_text(domain: str, ideas: list[dict], made: list[str]) -> str:
    d = DOMAINS[domain]
    lines = [f"Target families: {d['families']} (robots used first: {d['robots']}).",
             "Seed ideas from released task libraries (pick one, or merge two):"]
    lines += [f"  {r['source']}/{r['name']}: {r['description'][:240]}" for r in ideas]
    if made:
        lines.append("Task types already written in this run (also do not duplicate): " + ", ".join(made))
    lines.append("Example modules:")
    for p in sorted((DATA / "examples").glob("*.py")):
        lines.append(f"### {p.name}\n{p.read_text()}")
    return "\n".join(lines)


class Client:
    """gpt-6.1-sol, Responses API, strict JSON; records usage and refuses a request past the cap."""

    def __init__(self, cap_usd: float, ledger: Path, effort: str = "medium", max_out: int = 24000):
        from openai import OpenAI
        self.c, self.cap, self.ledger, self.effort, self.max_out = OpenAI(), cap_usd, ledger, effort, max_out
        self.spent = sum(json.loads(ln)["usd"] for ln in ledger.read_text().splitlines()) if ledger.exists() else 0.0

    def __call__(self, instructions: str, messages: list[dict], tag: str) -> str:
        worst = (len(instructions) + sum(len(m["content"]) for m in messages)) / 3 * USD_IN + self.max_out * USD_OUT
        if self.spent + worst > self.cap:
            raise RuntimeError(f"cap: spent {self.spent:.2f} + worst {worst:.2f} > {self.cap:.2f} USD")
        r = self.c.responses.create(model=MODEL, instructions=instructions, max_output_tokens=self.max_out,
                                    input=[{"role": m["role"], "content": m["content"]} for m in messages],
                                    reasoning={"effort": self.effort},
                                    text={"format": {"type": "json_schema", "name": "out", "schema": _schema(),
                                                     "strict": True}})
        u = r.usage
        usd = u.input_tokens * USD_IN + u.output_tokens * USD_OUT
        self.spent += usd
        with open(self.ledger, "a") as f:
            f.write(json.dumps({"ts": time.time(), "tag": tag, "model": MODEL, "input": u.input_tokens,
                                "output": u.output_tokens, "usd": round(usd, 6), "total_usd": round(self.spent, 4),
                                "status": r.status}) + "\n")
        if r.status != "completed":
            raise RuntimeError(f"status {r.status}")
        return r.output_text


def check_isolated(path: Path, robots: list[str], timeout_s: float = 900.0) -> dict:
    """check.check_type in a child process whose environment holds no API keys or tokens (the generated code
    also passes registry.gate before it runs)."""
    import os
    import subprocess
    import sys
    env = {k: v for k, v in os.environ.items()
           if not re.search(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", k, re.I)}
    gate_errs = registry.gate(path.read_text())
    if gate_errs:
        return {"type": path.stem, "ok": False, "errors": [f"gate: {e}" for e in gate_errs], "cards": 0}
    try:
        p = subprocess.run([sys.executable, "-m", "spec2mpc.taskgen.check", str(path), "--robots", ",".join(robots),
                            "--json"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"type": path.stem, "ok": False, "errors": [f"check timed out after {timeout_s:.0f} s"], "cards": 0}
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")), None)
    if line is None:
        return {"type": path.stem, "ok": False, "errors": [f"check crashed: {p.stderr[-1500:]}"], "cards": 0}
    return json.loads(line[len("RESULT "):])


def author_one(client, domain: str, rng: np.random.Generator, made: list[str], repairs: int, out_dir: Path,
               log: list[dict]) -> str | None:
    ideas = _ideas(domain, 16, rng)
    instr = INSTRUCTIONS + "\n\n" + reference()
    msgs = [{"role": "user", "content": user_text(domain, ideas, made)}]
    rec = {"domain": domain, "ideas": [f"{r['source']}/{r['name']}" for r in ideas], "attempts": []}
    for k in range(repairs + 1):
        try:
            raw = client(instr, msgs, f"{domain}-{len(made)}-{k}")
            out = json.loads(raw)
        except (RuntimeError, json.JSONDecodeError) as e:
            rec["attempts"].append({"error": f"llm: {e}"})
            break
        name = re.sub(r"\W", "_", out["name"].strip().lower())
        tmp = DATA / "staging" / f"{name}.py"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(out["code"])
        res = check_isolated(tmp, DOMAINS[domain]["robots"])
        rec["attempts"].append({"name": name, "idea": out["idea"], "why_new": out["why_new"], "ok": res["ok"],
                                "cards": res["cards"], "errors": res["errors"][:8]})
        if res["ok"]:
            (out_dir / f"{name}.py").write_text(out["code"])
            rec["accepted"] = name
            log.append(rec)
            return name
        msgs += [{"role": "assistant", "content": raw},
                 {"role": "user", "content": "The static check failed:\n" + "\n".join(res["errors"][:8])[:6000]
                  + "\nReturn the corrected module (same JSON format)."}]
    log.append(rec)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=list(DOMAINS), required=True)
    ap.add_argument("--n", type=int, default=6, help="task types to attempt")
    ap.add_argument("--repairs", type=int, default=2)
    ap.add_argument("--cap-usd", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--dry-run", action="store_true", help="print the prompt sizes and stop")
    a = ap.parse_args()
    rng = np.random.default_rng([a.seed, sum(map(ord, a.domain))])
    instr = INSTRUCTIONS + "\n\n" + reference()
    user = user_text(a.domain, _ideas(a.domain, 16, rng), [])
    if a.dry_run:
        print(f"instructions {len(instr)} chars, user {len(user)} chars, ~{(len(instr) + len(user)) / 3.5:.0f} tokens")
        return
    out_dir = DATA / "types"
    out_dir.mkdir(parents=True, exist_ok=True)
    client = Client(a.cap_usd, DATA / "openai_ledger.jsonl", a.effort)
    made = [p.stem for p in out_dir.glob("*.py")]
    log: list[dict] = []
    for _ in range(a.n):
        name = author_one(client, a.domain, rng, made, a.repairs, out_dir, log)
        if name:
            made.append(name)
        with open(DATA / "author_log.jsonl", "a") as f:
            f.write(json.dumps(log[-1]) + "\n")
        print(a.domain, name, f"spent {client.spent:.2f} USD", flush=True)


if __name__ == "__main__":
    main()
