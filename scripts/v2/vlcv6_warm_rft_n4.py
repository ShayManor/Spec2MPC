"""Optional fast N=4 rejection sampling from vlc_v5/sft5/final for morphologies under-covered by programs().

Zero oracle search. Samples N=4 completions per deficit prompt on Scholar A40/A30 vLLM,
validates them, verifies in CPU MuJoCo, and emits clean rows for vlcv6_build_sft_warm.py --rft-samples.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

L_BASE = Path("/scratch/scholar/manors/languagespec")


def mode_gen(a: argparse.Namespace) -> None:
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from vllm.sampling_params import StructuredOutputsParams

    from spec2mpc.core import Program, from_jsonable
    from spec2mpc.executor.prompt import build_prompt
    from spec2mpc.program import json_schema, validate
    from vlcv5_holdout import canonicalize_program_2dec, has_bloated_margin, has_cmaes_decimals, missing_follow_path
    from vlcv6_warm_gate import _extract_program, _render_prompt

    prompts = [json.loads(l) for l in Path(a.prompts).read_text().splitlines() if l.strip()]
    fams = set(a.families.split(",")) if a.families else {"quadrotor", "arm"}
    by_key: dict[str, list[dict]] = collections.defaultdict(list)
    for r in prompts:
        if r["family"] not in fams:
            continue
        by_key[r["robot"]["name"]].append(r)

    chosen: list[dict] = []
    for rn in sorted(by_key):
        chosen.extend(by_key[rn][: a.per_robot])

    fp8_dir = os.environ.get("FP8_DIR") or str(
        sorted((L_BASE / "hf/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots").glob("*"))[0]
    )
    llm = LLM(
        model=fp8_dir, dtype="auto", max_model_len=8192, gpu_memory_utilization=0.90,
        tensor_parallel_size=2, disable_custom_all_reduce=True,
        enable_lora=True, max_lora_rank=32, max_num_seqs=64, gdn_prefill_backend="triton",
        enforce_eager=True, trust_remote_code=True, seed=42,
    )
    tok = llm.get_tokenizer()
    lora_req = LoRARequest("vlc_v5_sft5_final", 1, a.adapter)

    p_strs, sps, rs = [], [], []
    for r in chosen:
        rb = from_jsonable(r["robot"])
        sc = from_jsonable(r["scene"])
        msgs = build_prompt(r["command"], rb, sc, None, docs=True, n_examples=0, compact=True)
        p_strs.append(_render_prompt(tok, msgs))
        sps.append(SamplingParams(
            n=4, temperature=0.7, top_p=0.92, max_tokens=1536, seed=42,
            structured_outputs=StructuredOutputsParams(json=json_schema(rb, sc)),
        ))
        rs.append((r, rb, sc))

    outs = llm.generate(p_strs, sps, lora_request=lora_req)
    cands = []
    for (r, rb, sc), o in zip(rs, outs):
        seen = set()
        progs = []
        for c in o.outputs:
            prog, _ = _extract_program(c.text)
            if prog is None:
                continue
            try:
                canon = canonicalize_program_2dec(prog)
                p2 = Program.from_json(canon)
            except Exception:
                continue
            if validate(p2, rb, sc):
                continue
            if has_cmaes_decimals(canon) or has_bloated_margin(canon, r["family"]) or missing_follow_path(canon, r["scene"], r["family"]):
                continue
            h = json.dumps(canon, sort_keys=True)
            if h not in seen:
                seen.add(h)
                progs.append(canon)
        if progs:
            cands.append({"row": r, "programs": progs})
    Path(a.out_cands).write_text("".join(json.dumps(x) + "\n" for x in cands))
    print(f"[rft_n4 gen] {len(cands)}/{len(chosen)} prompts yielded valid programs", flush=True)


def _verify_one(item: dict[str, Any]) -> dict[str, Any] | None:
    from vlcv6_warm_gate import _eval_one_mujoco

    r = item["row"]
    for p in item["programs"]:
        res = _eval_one_mujoco({"row": r, "program": p})
        if res.get("pass"):
            return {
                "task_id": r["task_id"],
                "family": r["family"],
                "source": r.get("source", "taskgen_v6"),
                "origin": "warm_rft_n4",
                "is_repair": False,
                "command": r["command"],
                "robot": r["robot"],
                "scene": r["scene"],
                "program": p,
                "rationale": None,
                "feedback": None,
            }
    return None


def mode_verify(a: argparse.Namespace) -> None:
    from vlcv6_warm_gate import _eval_worker_init

    cands = [json.loads(l) for l in Path(a.out_cands).read_text().splitlines() if l.strip()]
    t_dirs = [p.strip() for p in a.types_dirs.split(",") if p.strip()]
    passing = []
    with ProcessPoolExecutor(
        max_workers=a.workers,
        initializer=_eval_worker_init,
        initargs=(a.manifest, a.ledger, t_dirs, a.robots_ops),
    ) as ex:
        for res in ex.map(_verify_one, cands):
            if res is not None:
                passing.append(res)
    Path(a.out_verified).write_text("".join(json.dumps(x) + "\n" for x in passing))
    print(f"[rft_n4 verify] {len(passing)}/{len(cands)} verified passing rows -> {a.out_verified}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gen", "verify"], required=True)
    ap.add_argument("--prompts", default="/scratch/scholar/manors/languagespec/vlc_v6/prompts_10k.jsonl")
    ap.add_argument("--families", default="quadrotor,arm")
    ap.add_argument("--per-robot", type=int, default=4)
    ap.add_argument("--adapter", default="/scratch/scholar/manors/languagespec/vlc_v5/sft5/final")
    ap.add_argument("--out-cands", default="/scratch/scholar/manors/languagespec/vlc_v6/warm_rft_cands.jsonl")
    ap.add_argument("--out-verified", default="/scratch/scholar/manors/languagespec/vlc_v6/warm_rft_verified.jsonl")
    ap.add_argument("--manifest", default=str(ROOT / "data/taskgen/robots/manifest_v6_120.jsonl"))
    ap.add_argument("--ledger", default=str(ROOT / "data/taskgen/types_v6/review_ledger.jsonl"))
    ap.add_argument("--types-dirs", default=f"{ROOT / 'data/taskgen/types'},{ROOT / 'data/taskgen/types_v6'}")
    ap.add_argument("--robots-ops", default="/scratch/scholar/manors/languagespec/vlc_v6/robots")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    if a.mode == "gen":
        mode_gen(a)
    else:
        mode_verify(a)


if __name__ == "__main__":
    main()
