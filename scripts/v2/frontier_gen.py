"""frontier baseline on the SFT3 heldout prompts: OpenAI gpt-6.1-sol with the same 4 in-prompt examples as few_shot.

Prompts are few_shot_gen_modal.messages (arm: configs/v2/executor.yaml prompt, non-arm: sft2.yaml prompt, examples
appended to the system prompt) with the examples_ids of data/v2/sft3/programs_few_shot.jsonl rendered by
few_shot_gen_modal.render_example, so no retrieval is rerun. Each call goes through the llm_program path: Responses
API, strict json_schema (openai_schema), from_openai, parse_program, validate, one retry for invalid output.

Cost: every response is cached in data/v2/sft3/frontier_cache.jsonl (key task|effort|attempt) and its r.usage cost is
appended to data/v2/sft3/frontier_cost.jsonl. Before each request the worst case (prompt chars / 3 input tokens plus
max_output_tokens) is reserved; a request that would take spent + reserved past --cap is not sent.

Usage (key in the environment as OPENAI_API_KEY):
  PYTHONPATH=. .venv/bin/python scripts/v2/frontier_gen.py --effort medium --pilot 30   # prints the projection
  PYTHONPATH=. .venv/bin/python scripts/v2/frontier_gen.py --effort medium              # all prompts -> programs file
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

from few_shot_gen_modal import CFG_ARM, CFG_NONARM, PROMPTS, TRAIN, messages, render_example  # noqa: E402

D = ROOT / "data" / "v2" / "sft3"
FEW_SHOT = D / "programs_few_shot.jsonl"
PROGRAMS, CACHE, LEDGER = D / "programs_frontier.jsonl", D / "frontier_cache.jsonl", D / "frontier_cost.jsonl"
MODEL = "gpt-6.1-sol"
USD_IN, USD_CACHED, USD_OUT = 2.0e-6, 0.10e-6, 10.0e-6  # per token; reasoning tokens bill as output
MAX_OUTPUT_TOKENS = 16000  # as LLMProgramExecutor
RETRIES = 1


def usage_cost(u: dict) -> float:
    return (u["input"] - u["cached"]) * USD_IN + u["cached"] * USD_CACHED + u["output"] * USD_OUT


class Ledger:
    """Running spend from r.usage, plus worst-case reservations for requests in flight."""

    def __init__(self, path: Path, cap: float):
        self.path, self.cap, self.reserved, self.lock = Path(path), cap, 0.0, threading.Lock()
        self.spent = sum(json.loads(l)["usd"] for l in self.path.read_text().splitlines() if l.strip()) \
            if self.path.exists() else 0.0

    def reserve(self, usd: float) -> bool:
        with self.lock:
            if self.spent + self.reserved + usd > self.cap:
                return False
            self.reserved += usd
            return True

    def settle(self, reserved: float, row: dict | None) -> None:
        with self.lock:
            self.reserved -= reserved
            if row is not None:
                self.spent += row["usd"]
                row["total_usd"] = round(self.spent, 6)
                with open(self.path, "a") as f:
                    f.write(json.dumps(row) + "\n")


class Cache:
    def __init__(self, path: Path):
        self.path, self.lock = Path(path), threading.Lock()
        self.d = {}
        if self.path.exists():
            for l in self.path.read_text().splitlines():
                if l.strip():
                    r = json.loads(l)
                    self.d[r["key"]] = r

    def get(self, k: str) -> dict | None:
        with self.lock:
            return self.d.get(k)

    def put(self, r: dict) -> None:
        with self.lock:
            self.d[r["key"]] = r
            with open(self.path, "a") as f:
                f.write(json.dumps(r) + "\n")


class BudgetExceeded(Exception):
    pass


def load_recs(few_shot: Path = FEW_SHOT, prompts: Path = PROMPTS) -> list[dict]:
    # heldout prompt records with the few_shot examples (same ids, same order, same rendering)
    ex = {r["task_id"]: r["examples_ids"] for r in map(json.loads, Path(few_shot).read_text().splitlines()) if r}
    train = {t["task_id"]: t for t in map(json.loads, TRAIN.read_text().splitlines())}
    recs = [json.loads(l) for l in Path(prompts).read_text().splitlines() if l.strip()]
    for r in recs:
        r["examples_ids"] = ex[r["task_id"]]
        r["examples"] = "\n\n".join(render_example(n, train[i]) for n, i in enumerate(r["examples_ids"]))
    return recs


def stratified(recs: list[dict], n: int, min_per_family: int = 3, seed: int = 0) -> list[dict]:
    # n records: min_per_family from each family, the rest to the largest family; fixed seed
    fams = defaultdict(list)
    for r in recs:
        fams[r["family"]].append(r)
    k = {f: min(len(v), max(min_per_family, round(n * len(v) / len(recs)))) for f, v in fams.items()}
    big = max(fams, key=lambda f: len(fams[f]))
    k[big] = max(0, n - sum(v for f, v in k.items() if f != big))
    rng = random.Random(seed)
    return [r for f in sorted(fams) for r in rng.sample(fams[f], k[f])]


def project(rows: list[dict], counts: dict[str, int]) -> float:
    # full-set cost: per-family mean cost of the rows times the family count
    by = defaultdict(list)
    for r in rows:
        by[r["family"]].append(r["cost_usd"])
    return sum(counts[f] * sum(v) / len(v) for f, v in by.items())


def request(client, ledger: Ledger, cache: Cache, rec: dict, effort: str, attempt: int, instructions: str,
            inp: list, fmt: dict) -> dict:
    import openai

    k = f"{rec['task_id']}|{effort}|{attempt}"
    hit = cache.get(k)
    if hit is not None:
        return hit
    chars = len(instructions) + sum(len(p.get("text", "")) for m in inp for p in m["content"])
    worst = chars / 3 * USD_IN + MAX_OUTPUT_TOKENS * USD_OUT
    if not ledger.reserve(worst):
        raise BudgetExceeded(k)
    row = None
    try:
        for i in range(10):
            try:
                r = client.responses.create(model=MODEL, max_output_tokens=MAX_OUTPUT_TOKENS, instructions=instructions,
                                            input=inp, reasoning={"effort": effort}, text={"format": fmt})
                break
            except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
                    openai.InternalServerError) as e:
                time.sleep(min(60.0, 2 ** i) + random.random())
                last = e
        else:
            raise last
        u = r.usage
        ud = {"input": u.input_tokens, "cached": getattr(u.input_tokens_details, "cached_tokens", 0) or 0,
              "output": u.output_tokens, "reasoning": getattr(u.output_tokens_details, "reasoning_tokens", 0) or 0}
        row = {"ts": time.time(), "key": k, "task_id": rec["task_id"], "family": rec["family"], "effort": effort,
               "attempt": attempt, "model": r.model, "request_id": r.id, **ud, "usd": usage_cost(ud)}
        out = {"key": k, "status": r.status, "output_text": r.output_text if r.status == "completed" else "",
               "usage": ud, "usd": row["usd"], "model": r.model, "request_id": r.id}
        cache.put(out)
        return out
    finally:
        ledger.settle(worst, row)


def generate(client, ledger: Ledger, cache: Cache, rec: dict, effort: str, cfgs: dict) -> dict:
    from spec2mpc.baselines.llm_program import from_openai, openai_schema, to_responses_input
    from spec2mpc.core import from_jsonable
    from spec2mpc.executor.decode import parse_program
    from spec2mpc.program import json_schema, validate

    robot, scene = from_jsonable(rec["robot"]), from_jsonable(rec["scene"])
    instructions, inp = to_responses_input(messages(rec, cfgs))
    fmt = {"type": "json_schema", "name": "program", "schema": openai_schema(json_schema(robot, scene)), "strict": True}
    errors, outs, p = [], [], None
    for attempt in range(1 + RETRIES):
        o = request(client, ledger, cache, rec, effort, attempt, instructions, inp, fmt)
        outs.append(o)
        p = None
        if o["status"] == "completed":
            try:
                p = parse_program(json.dumps(from_openai(json.loads(o["output_text"]))))
            except ValueError:
                p = None
        errs = [f"unparseable({o['status']})"] if p is None else validate(p, robot, scene)
        if not errs:
            break
        errors += errs
        p = None
    last = outs[-1]["usage"]
    return {"task_id": rec["task_id"], "family": rec["family"], "sample": 0, "attempts": len(outs),
            "valid": p is not None, "errors": sorted(set(errors)), "reasoning": "", "text": outs[-1]["output_text"],
            "n_prompt_tokens": last["input"], "n_reason_tokens": last["reasoning"],
            "n_program_tokens": last["output"] - last["reasoning"], "program": None if p is None else p.to_json(),
            "error": ",".join(sorted(set(errors))) if p is None else None, "model": outs[-1]["model"],
            "revision": None, "adapter": None, "examples_ids": rec["examples_ids"], "effort": effort,
            "cost_usd": sum(o["usd"] for o in outs)}


def main() -> None:
    import yaml
    from openai import OpenAI

    ap = argparse.ArgumentParser()
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--pilot", type=int, default=0, help="stratified pilot size; prints the full-set projection")
    ap.add_argument("--subset", type=int, default=0, help="stratified subset size for the full run (0 = all)")
    ap.add_argument("--cap", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=6)
    # SFT-HR: the few_shot_hr examples on data/v2/sfthr/eval_prompts.jsonl, with their own cache, ledger and output
    ap.add_argument("--few-shot", default=str(FEW_SHOT))
    ap.add_argument("--prompts", default=str(PROMPTS))
    ap.add_argument("--programs", default=str(PROGRAMS))
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--ledger", default=str(LEDGER))
    a = ap.parse_args()
    cfgs = {"arm": yaml.safe_load(CFG_ARM.read_text()), "nonarm": yaml.safe_load(CFG_NONARM.read_text())}
    recs = load_recs(Path(a.few_shot), Path(a.prompts))
    counts = defaultdict(int)
    for r in recs:
        counts[r["family"]] += 1
    todo = stratified(recs, a.pilot) if a.pilot else stratified(recs, a.subset, 0) if a.subset else recs
    ledger, cache = Ledger(Path(a.ledger), a.cap), Cache(Path(a.cache))
    client = OpenAI(max_retries=0, timeout=900)
    print(f"{len(todo)} tasks, effort {a.effort}, spent so far ${ledger.spent:.4f}, cap ${a.cap}", flush=True)
    rows, skipped, failed, lock = [], [], [], threading.Lock()

    def one(rec: dict) -> None:
        try:
            row = generate(client, ledger, cache, rec, a.effort, cfgs)
        except BudgetExceeded:
            with lock:
                skipped.append(rec["task_id"])
            return
        except Exception as e:  # noqa: BLE001 (persistent API error: left out, a rerun picks it up from the cache)
            with lock:
                failed.append((rec["task_id"], repr(e)[:200]))
            return
        with lock:
            rows.append(row)
            if len(rows) % 25 == 0:
                print(f"{len(rows)} done, ${ledger.spent:.4f}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    order = {r["task_id"]: i for i, r in enumerate(recs)}
    rows.sort(key=lambda r: order[r["task_id"]])
    fam = defaultdict(lambda: [0, 0, 0.0])
    for r in rows:
        f = fam[r["family"]]
        f[0] += 1; f[1] += r["valid"]; f[2] += r["cost_usd"]
    print(json.dumps({f: {"n": v[0], "valid": v[1], "usd": round(v[2], 4), "usd_per_task": round(v[2] / v[0], 5)}
                      for f, v in sorted(fam.items())}, indent=1))
    print(f"rows {len(rows)} valid {sum(r['valid'] for r in rows)} skipped(budget) {len(skipped)} failed {len(failed)}"
          f" ledger ${ledger.spent:.4f}", flush=True)
    if failed:
        print("failed:", failed[:5])
    if a.pilot:
        print(f"projected full-set cost at effort {a.effort}: ${project(rows, counts):.2f}")
        return
    Path(a.programs).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {a.programs} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
