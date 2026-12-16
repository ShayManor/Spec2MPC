"""SFT1 val generation on Modal: Qwen3.8-27B + the SFT1 LoRA adapter on data/v2/sft1/val_prompts.jsonl.

Copy of scripts/v2/sft_gate_modal.py with the adapter (LoRARequest on both decode phases), the training prompt
(configs/v2/executor.yaml prompt: docs, no examples) and a context long enough for the rover2d scenes. The adapter
must be on the volume at ADAPTER (modal volume put).

Same decoding as VLMExecutor (reasoning stopped at </think>, then the program under guided JSON from
json_schema(robot, scene), then validate, one retry for invalid outputs), batched over all prompts in one vLLM
engine. Prompt: vocabulary docs plus three in-prompt examples (configs/v2/executor.yaml zero_shot.prompt).
Runs through the executor budget guard (reserve / log_cost, $100 total cap).

Usage: PYTHONPATH=. ~/.local/bin/uv run --with modal modal run scripts/v2/sft1_gen_modal.py::generate
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from spec2mpc.executor.modal_app import ROOT, VOL_DIR, app, image, log_cost, reserve, vol

PROMPTS = ROOT / "data" / "v2" / "sft1" / "val_prompts.jsonl"
PROGRAMS = ROOT / "data" / "v2" / "sft1" / "val_programs.jsonl"
ADAPTER = f"{VOL_DIR}/executor/sft1/final"
MAX_LEN = 40960  # longest val prompt (rover2d BARN) is ~36k tokens
GPU, TIMEOUT_H = "H100", 1.0
# the executor image has no CUDA toolkit, so FlashInfer kernels that JIT-compile are swapped for prebuilt ones
# (VLLM_USE_FLASHINFER_SAMPLER=0 is set in the function: the image cannot take env layers after local sources)
VLLM_EXTRA = {"gdn_prefill_backend": "triton"}
MAX_SEQS = 256  # vLLM default 1024 exceeds the 27B hybrid model's Mamba cache blocks (302) on one H100


@app.function(image=image, gpu=GPU, timeout=int(TIMEOUT_H * 3600), volumes={VOL_DIR: vol})
def sft1_generate(cfg: dict, recs: list[dict], adapter: str = ADAPTER, out_name: str = "val_programs.jsonl") -> list[dict]:
    import os

    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    adapter = adapter or None  # empty adapter: base model, no LoRA
    from vllm import SamplingParams

    from spec2mpc.core import from_jsonable
    from spec2mpc.executor.decode import THINK_CLOSE, VLLMGenerator, parse_program
    from spec2mpc.executor.prompt import build_prompt
    from spec2mpc.program import json_schema, validate

    b, d, zc = cfg["backbone"], cfg["decode"], cfg["zero_shot"]
    t0 = time.time()
    gen = VLLMGenerator(b["model_id"], b["revision"], d["max_reasoning_tokens"], d["max_program_tokens"],
                        d["temperature"], adapter, **{**cfg.get("vllm", {}), **VLLM_EXTRA, "max_num_seqs": MAX_SEQS,
                                                                   "max_model_len": MAX_LEN})
    vol.commit()
    t_load = time.time() - t0
    items = []
    for r in recs:
        robot, scene = from_jsonable(r["robot"]), from_jsonable(r["scene"])
        msgs = build_prompt(r["command"], robot, scene, None, **cfg["prompt"])
        items.append({"rec": r, "robot": robot, "scene": scene, "p": gen._prompt(msgs),
                      "schema": json_schema(robot, scene), "errors": [], "out": None, "attempts": 0})
    t1 = time.time()
    todo = items
    for _ in range(1 + d.get("retries", 1)):  # retry invalid outputs once, as VLMExecutor does
        think = gen.llm.generate([it["p"] for it in todo],
                                 SamplingParams(n=1, temperature=d["temperature"], stop=[THINK_CLOSE],
                                                max_tokens=d["max_reasoning_tokens"]), use_tqdm=False,
                                 lora_request=gen.lora)
        reasons = [o.outputs[0].text.split(THINK_CLOSE)[0] for o in think]
        conts = [dict(it["p"], prompt=f"{it['p']['prompt']}{r}\n{THINK_CLOSE}\n\n") for it, r in zip(todo, reasons)]
        progs = gen.llm.generate(conts, [gen._json_params(it["schema"], 1) for it in todo], use_tqdm=False,
                                 lora_request=gen.lora)
        nxt = []
        for it, th, r, o in zip(todo, think, reasons, progs):
            text = o.outputs[0].text
            p = parse_program(text)
            errs = ["unparseable"] if p is None else validate(p, it["robot"], it["scene"])
            it["attempts"] += 1
            it["out"] = {"reasoning": r.strip(), "text": text, "n_prompt_tokens": len(th.prompt_token_ids),
                         "n_reason_tokens": len(th.outputs[0].token_ids),
                         "n_program_tokens": len(o.outputs[0].token_ids),
                         "program": None if errs else p.to_json()}
            if errs:
                it["errors"] += errs
                nxt.append(it)
        todo = nxt
        if not todo:
            break
    t_gen = time.time() - t1
    rows = [{"task_id": it["rec"]["task_id"], "family": it["rec"]["family"], "attempts": it["attempts"],
             "valid": it["out"]["program"] is not None, "errors": sorted(set(it["errors"])), **it["out"],
             "error": ",".join(sorted(set(it["errors"]))) if it["out"]["program"] is None else None,
             "model": b["model_id"], "revision": b["revision"], "adapter": adapter, "t_load_s": t_load, "t_gen_s": t_gen}
            for it in items]
    Path(f"{VOL_DIR}/sft1").mkdir(parents=True, exist_ok=True)
    Path(f"{VOL_DIR}/sft1/{out_name}").write_text("".join(json.dumps(r) + "\n" for r in rows))
    vol.commit()
    return rows


@app.local_entrypoint()
def generate(config: str = "configs/v2/executor.yaml", limit: int = 0, adapter: str = ADAPTER, out: str = "",
             prompts: str = "", run_name: str = "sft1_val_gen") -> None:
    import yaml

    cfg = yaml.safe_load((ROOT / config).read_text())
    mc = cfg["modal"]
    recs = [json.loads(l) for l in (Path(prompts) if prompts else PROMPTS).read_text().splitlines() if l.strip()]
    recs = recs[:limit] if limit else recs
    rate = mc["usd_per_gpu_hour"][GPU] + mc["usd_per_cpu_hour"]
    est = rate * TIMEOUT_H * mc["margin"]  # the timeout bounds the run, so this bounds its cost
    run = reserve(run_name, est, mc["cap_usd"], ROOT / mc["budget_path"], f"1x{GPU} <= {TIMEOUT_H} h")
    t0 = time.time()
    try:
        rows = sft1_generate.remote(cfg, recs, adapter, Path(out).name if out else PROGRAMS.name)
    finally:
        el = time.time() - t0
        log_cost(run, rate * el / 3600 * mc["margin"], "final", f"measured {el:.0f} s", ROOT / mc["budget_path"])
    (Path(out) if out else PROGRAMS).write_text("".join(json.dumps(r) + "\n" for r in rows))
    n = len(rows)
    print(json.dumps({"n": n, "valid": sum(r["valid"] for r in rows) / max(n, 1), "wall_s": el,
                      "t_load_s": rows[0]["t_load_s"] if rows else None,
                      "t_gen_s": rows[0]["t_gen_s"] if rows else None}, indent=1))
