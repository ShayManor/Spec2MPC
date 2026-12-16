"""Query the LLM baselines (spec2mpc/baselines/llm.py) for every eval (unit, problem) pair and cache their thetas.

Usage: uv run --extra llm python scripts/run_llm_baseline.py oracle_root=... [llm.modes=[llm_zeroshot]]
Writes {llm.cache_dir}/{mode}.json; pairs already in the file are skipped, so an interrupted run continues. Runs on CPU
(the problems are rebuilt from the eval_split oracle config); needs OPENAI_API_KEY.
"""
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf
from openai import OpenAI

from spec2mpc.baselines.llm import SYSTEM, clip_theta, output_schema, path_text, robot_text, theta_spec, user_prompt
from spec2mpc.eval.runner import eval_units
from spec2mpc.model.data import load_theta_star
from spec2mpc.mpc.theta import THETA_NAMES
from spec2mpc.rubric.splits import statement_records
from spec2mpc.sim.problems import load_oracle_problems


def fewshot_examples(cfg: DictConfig) -> list:
    # one example per train card: its first train statement and its mean train theta* (raw values)
    d = Path(cfg.oracle_root) / "train"
    _, cid, task, theta = load_theta_star(d / "oracle.parquet")
    first = {}
    for r in statement_records(cfg.splits):
        if r.role == "train":
            first.setdefault(r.card_id, r.text)
    out = []
    for c in sorted(set(cid)):
        rows = [i for i, x in enumerate(cid) if x == c]
        mean = theta[rows].mean(0)
        out.append((first[c], task[rows[0]], {n: float(mean[j]) for j, n in enumerate(THETA_NAMES)}))
    return out


@hydra.main(version_base="1.3", config_path="../configs", config_name="eval")
def main(cfg: DictConfig) -> None:
    problems, rcfg = load_oracle_problems(Path(cfg.oracle_root) / str(cfg.eval_split))
    units = eval_units(cfg)
    pairs = [(u, p) for u in units for p in range(problems.n) if problems.task[p] == u.task]
    spec = theta_spec(rcfg.mpc)
    client = OpenAI()
    out_dir = Path(cfg.llm.cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for mode in cfg.llm.modes:
        examples = fewshot_examples(cfg) if mode == "llm_fewshot" else []
        f = out_dir / f"{mode}.json"
        data = json.loads(f.read_text()) if f.exists() else {"model": cfg.llm.model, "effort": cfg.llm.effort,
                                                              "records": []}
        assert data["model"] == cfg.llm.model, f"{f} was written by {data['model']}"
        done = {(r["statement"], r["problem_id"]) for r in data["records"]}
        todo = [(u, p) for u, p in pairs if (u.statement, problems.problem_id[p]) not in done]
        lock = threading.Lock()
        print(f"{mode}: {len(pairs)} pairs, {len(todo)} to query", flush=True)

        def ask(job):
            u, p = job
            msg = user_prompt(u.statement, robot_text(problems, p), path_text(problems, p), spec, examples)
            for attempt in range(3):
                r = client.responses.create(
                    model=cfg.llm.model, max_output_tokens=16000, instructions=SYSTEM, input=msg,
                    reasoning={"effort": cfg.llm.effort},
                    text={"format": {"type": "json_schema", "name": "theta", "schema": output_schema(), "strict": True}})
                if r.status == "completed":
                    break
                print(f"{mode} {problems.problem_id[p]} status={r.status} (attempt {attempt})", flush=True)
            else:
                raise RuntimeError(f"{mode} {u.statement!r} {problems.problem_id[p]}: no answer")
            raw = json.loads(r.output_text)
            rec = {"statement": u.statement, "card_id": u.card_id, "problem_id": problems.problem_id[p], "raw": raw,
                   "theta": clip_theta(raw, rcfg.mpc), "model": r.model, "request_id": r.id,
                   "output_tokens": r.usage.output_tokens, "prompt": msg}
            with lock:
                data["records"].append(rec)
                tmp = f.with_suffix(".tmp")
                tmp.write_text(json.dumps(data, indent=1))
                tmp.replace(f)

        with ThreadPoolExecutor(int(cfg.llm.workers)) as ex:
            list(ex.map(ask, todo))
        print(f"{mode}: {len(data['records'])} records in {f}", flush=True)
    print(OmegaConf.to_yaml(cfg.llm), flush=True)


if __name__ == "__main__":
    main()
