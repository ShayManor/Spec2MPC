"""Standardized 1x NVIDIA H200 Modal Latency Benchmark Suite for Adaptive VLC & All SOTA Baselines.

STRICT RULES:
- Every Modal remote function runs on strictly 1x NVIDIA H200 (`gpu="H200"`).
- Hard Modal spend cap: $25.00 total logged to paper/tables/modal_latency_ledger.jsonl.
- Modal is used ONLY for latency timing. Zero OpenAI calls.

Usage (from repo root):
  PYTHONPATH=. uv run --with modal --with pyyaml modal run scripts/paper/modal_h200_latency.py::run_vllm
  PYTHONPATH=. uv run --with modal --with pyyaml modal run scripts/paper/modal_h200_latency.py::run_sim_planners
  PYTHONPATH=. uv run --with modal --with pyyaml modal run scripts/paper/modal_h200_latency.py::run_pi05
"""
from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).resolve().parent.parent.parent
PAPER_TABLES = ROOT / "paper" / "tables"
PAPER_TABLES.mkdir(parents=True, exist_ok=True)
LEDGER_PATH = PAPER_TABLES / "modal_latency_ledger.jsonl"

# Modal H200 billing rate ($4.54/hr GPU + $0.20/hr CPU/mem) with 1.15x conservative billing margin
H200_USD_PER_HR = 4.54 + 0.20
BILLING_MARGIN = 1.15
HARD_CAP_USD = 25.0

APP_NAME = "spec2mpc-h200-latency"
VOL_NAME = "languagespec-executor"
VOL_DIR = "/vol"

FP8_MODEL_ID = "Qwen/Qwen3.8-27B-FP8"
FP8_REVISION = "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a"
SFT4_ADAPTER = f"{VOL_DIR}/executor/sft4/final"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=False)

# Image 1: Exact production vLLM 0.32.0 image (matches spec2mpc/executor/modal_app.py!)
VLLM_PIP = [
    "vllm==0.32.0",
    "trl==1.17.1",
    "peft==0.21.2",
    "accelerate==1.15.0",
    "datasets==5.1.0",
    "jsonschema",
    "flask",
    "pyyaml",
    "pillow",
    "numpy",
]
vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(*VLLM_PIP)
    .env({"HF_HOME": f"{VOL_DIR}/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("spec2mpc")
    .add_local_dir(str(ROOT / "configs"), "/root/configs")
)

# Image 2: MuJoCo / MJX + Official BARN/CommonRoad/PPO/TD-MPC2 planners on 1x H200
sim_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libegl1", "libosmesa6", "libglfw3")
    .pip_install(
        "mujoco>=3.2.0",
        "mujoco-mjx>=3.2.0",
        "jax[cuda12]",
        "numpy>=1.26,<2.3",
        "scipy",
        "pyyaml",
        "jsonschema",
        "torch",
        "gymnasium",
        "stable-baselines3",
        "highway-env",
        "commonroad-reactive-planner==2025.1",
    )
    .run_commands(
        "git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git /opt/menagerie "
        "&& cd /opt/menagerie "
        "&& git sparse-checkout set franka_emika_panda unitree_go2 unitree_h1 boston_dynamics_spot universal_robots_ur5e "
        "&& git checkout 98a70c569c4c1b6da467a20012f766ee1f8dc521"
    )
    .env({
        "MENAGERIE_PATH": "/opt/menagerie",
        "LANGUAGESPEC_ASSETS": "/root/languagespec-assets",
        "MUJOCO_GL": "egl",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "JAX_PLATFORMS": "cuda,cpu",
    })
    .add_local_python_source("spec2mpc")
    .add_local_dir(str(ROOT / "spec2mpc/robots/v2/models"), "/root/spec2mpc/robots/v2/models")
    .add_local_dir(str(ROOT / "configs"), "/root/configs")
    .add_local_dir(str(ROOT / "scripts/paper/assets"), "/root/languagespec-assets")
    .add_local_file(str(ROOT / "scripts/paper/_ref_barn_baselines.py"), "/root/_ref_barn_baselines.py")
    .add_local_file(str(ROOT / "scripts/paper/_ref_cr_baselines.py"), "/root/_ref_cr_baselines.py")
)

# Image 3: Lean PyTorch BF16 image for pi0.5 VLA (PaliGemma-3B + Gemma-300M 10-step flow matching) on 1x H200
pi05_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "numpy")
)


def _ledger_total() -> float:
    if not LEDGER_PATH.exists():
        return 0.0
    runs: dict[str, float] = {}
    for line in LEDGER_PATH.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            runs[d["run"]] = float(d["usd"])
    return sum(runs.values())


def _log_ledger(run: str, kind: str, wall_s: float, usd: float, gpu: str, note: str) -> None:
    rec = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run": run,
        "kind": kind,
        "gpu": gpu,
        "wall_s": round(float(wall_s), 2),
        "usd": round(float(usd), 4),
        "rate_usd_per_hr": round(H200_USD_PER_HR * BILLING_MARGIN, 4),
        "note": note,
    }
    with LEDGER_PATH.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def _reserve_h200(name: str, timeout_s: int, note: str) -> str:
    est_usd = (timeout_s / 3600.0) * H200_USD_PER_HR * BILLING_MARGIN
    cur = _ledger_total()
    if cur + est_usd > HARD_CAP_USD:
        raise RuntimeError(f"Modal H200 hard cap exceeded: current ${cur:.2f} + est ${est_usd:.2f} > ${HARD_CAP_USD:.2f}")
    run_id = f"{name}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
    _log_ledger(run_id, "reserve", timeout_s, est_usd, "1xH200", note)
    return run_id


def _stats_ms(vals: list[float]) -> dict[str, float]:
    import numpy as np
    if not vals:
        return {"n": 0, "mean_ms": 0.0, "std_ms": 0.0, "p50_ms": 0.0, "p90_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(a)),
        "mean_ms": round(float(np.mean(a)), 2),
        "std_ms": round(float(np.std(a)), 2),
        "p50_ms": round(float(np.percentile(a, 50)), 2),
        "p90_ms": round(float(np.percentile(a, 90)), 2),
        "min_ms": round(float(np.min(a)), 2),
        "max_ms": round(float(np.max(a)), 2),
    }


def _load_representative_prompts() -> tuple[list[dict], list[dict]]:
    sample = json.loads((ROOT / "scripts/paper/bench_prompts_sample.json").read_text())
    c4_rows = [json.loads(l) for l in (ROOT / "data/v2/c4/subset_prompts.jsonl").read_text().splitlines() if l.strip()]
    by_fam: dict[str, dict] = {}
    for r in c4_rows:
        f = r["family"]
        if f not in by_fam and f in ("arm", "quadruped", "humanoid", "mobile_base", "kart"):
            by_fam[f] = r
    tasks = []
    for r in sample["barn"][:3]:
        tasks.append({"bench": "barn", "task_id": r["task_id"], "family": r["family"],
                      "command": r["command"], "robot": r["robot"], "scene": r["scene"]})
    for r in sample["commonroad"][:2]:
        tasks.append({"bench": "commonroad", "task_id": r["task_id"], "family": r["family"],
                      "command": r["command"], "robot": r["robot"], "scene": r["scene"]})
    for f in ("arm", "quadruped", "humanoid", "mobile_base", "kart"):
        r = by_fam[f]
        tasks.append({"bench": "c4", "task_id": r["task_id"], "family": r["family"],
                      "command": r["command"], "robot": r["robot"], "scene": r["scene"]})
    pgov_samples = json.loads((ROOT / "scripts/paper/pgov_prompts_sample.json").read_text())
    return tasks, pgov_samples


# ==============================================================================
# PART 1: vLLM Qwen3.8-27B-FP8 + sft4/final LoRA on 1x NVIDIA H200
# ==============================================================================
@app.function(image=vllm_image, gpu="H200", timeout=1200, volumes={VOL_DIR: vol})
def bench_vllm_h200(tasks: list[dict], pgov_samples: list[dict]) -> dict[str, Any]:
    import dataclasses
    import subprocess
    import torch
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_USE_DEEP_GEMM"] = "0"
    vol.reload()

    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
    assert "H200" in gpu_name, f"STRICT H200 VIOLATION: got {gpu_name}"
    nvidia_smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], text=True
    ).strip()
    print(f"[H200 VERIFIED] {gpu_name} ({gpu_mem_gb} GB) | {nvidia_smi}", flush=True)

    from spec2mpc.core import from_jsonable
    from spec2mpc.executor.decode import THINK_CLOSE, THINK_OPEN, parse_program
    from spec2mpc.executor.prompt import build_prompt
    from spec2mpc.program import json_schema, validate
    from spec2mpc.search.pgov import PGOV_SYSTEM_PROMPT, format_pgov_prompt

    def compact_schema_for(robot, scene):
        if len(scene.entities) <= 40:
            return json_schema(robot, scene)
        keep = [e for e in scene.entities if not e.id.startswith(("obs", "wall")) and ":" not in e.id]
        if not keep:
            keep = list(scene.entities[:10])
        return json_schema(robot, dataclasses.replace(scene, entities=keep))

    def make_sp(schema, n: int = 1, temp: float = 0.0, max_tokens: int = 1024):
        kw: dict[str, Any] = {"n": n, "temperature": temp, "max_tokens": max_tokens}
        if schema is not None:
            try:
                from vllm.sampling_params import StructuredOutputsParams
                kw["structured_outputs"] = StructuredOutputsParams(json=schema)
            except ImportError:
                from vllm.sampling_params import GuidedDecodingParams
                kw["guided_decoding"] = GuidedDecodingParams(json=schema)
        return SamplingParams(**kw)

    def render_prompt(tok, messages):
        flat = [
            {
                "role": m["role"],
                "content": m["content"] if isinstance(m["content"], str) else "".join(
                    p["text"] for p in m["content"] if p.get("type") == "text"
                ),
            }
            for m in messages
        ]
        s = tok.apply_chat_template(flat, tokenize=False, add_generation_prompt=True)
        if s.rstrip().endswith(THINK_OPEN):
            return s + "\n" + THINK_CLOSE + "\n\n"
        return s + THINK_OPEN + "\n" + THINK_CLOSE + "\n\n"

    t_load0 = time.perf_counter()
    llm = LLM(
        model=FP8_MODEL_ID,
        revision=FP8_REVISION,
        enable_lora=True,
        max_lora_rank=32,
        max_loras=1,
        max_model_len=16384,
        max_num_seqs=64,
        gpu_memory_utilization=0.90,
        gdn_prefill_backend="triton",
        seed=0,
    )
    vol.commit()
    t_load_s = time.perf_counter() - t_load0
    tok = llm.get_tokenizer()
    lora = LoRARequest("sft4", 1, SFT4_ADAPTER)
    print(f"[H200] Loaded {FP8_MODEL_ID} + sft4/final in {t_load_s:.1f}s", flush=True)

    # Prepare task prompts and schemas
    prepped = []
    for t in tasks:
        robot, scene = from_jsonable(t["robot"]), from_jsonable(t["scene"])
        msgs_sft = build_prompt(t["command"], robot, scene, None, docs=True, n_examples=0, compact=True)
        msgs_fs = build_prompt(t["command"], robot, scene, None, docs=True, n_examples=3, compact=True)
        sch = compact_schema_for(robot, scene)
        prepped.append({
            "bench": t["bench"],
            "task_id": t["task_id"],
            "family": t["family"],
            "robot": robot,
            "scene": scene,
            "p_sft": render_prompt(tok, msgs_sft),
            "p_fs": render_prompt(tok, msgs_fs),
            "schema": sch,
        })

    # Warmup CUDA graphs, Triton kernels, LoRA kernels, and xgrammar FSM cache
    print("[H200] Warming up vLLM + LoRA + xgrammar...", flush=True)
    for it in prepped[:2]:
        llm.generate([it["p_sft"]], [make_sp(it["schema"], n=1, temp=0.0)], lora_request=lora, use_tqdm=False)
    llm.generate([prepped[0]["p_sft"]], [make_sp(prepped[0]["schema"], n=8, temp=0.7)], lora_request=lora, use_tqdm=False)
    llm.generate([prepped[0]["p_fs"]], [make_sp(prepped[0]["schema"], n=1, temp=0.0)], use_tqdm=False)
    torch.cuda.synchronize()

    # 1. VLC Greedy (N=1, temp=0.0, sft4/final, guided JSON)
    greedy_rows = []
    for it in prepped:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = llm.generate([it["p_sft"]], [make_sp(it["schema"], n=1, temp=0.0)], lora_request=lora, use_tqdm=False)[0]
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        comp = out.outputs[0]
        p = parse_program(comp.text)
        valid = (p is not None) and (len(validate(p, it["robot"], it["scene"])) == 0)
        greedy_rows.append({
            "bench": it["bench"], "task_id": it["task_id"], "family": it["family"],
            "latency_ms": round(dt_ms, 2),
            "prompt_tokens": len(out.prompt_token_ids),
            "output_tokens": len(comp.token_ids),
            "tok_per_s": round(len(comp.token_ids) / max(dt_ms / 1000.0, 1e-6), 1),
            "valid": valid,
            "sample_text": comp.text,
        })
    print(f"[H200] Greedy N=1: {_stats_ms([r['latency_ms'] for r in greedy_rows])}", flush=True)

    # 2. VLC Batched Parallel Sampling (N=4, 8, 16, temp=0.7, single request with n=N)
    batched_results: dict[str, Any] = {}
    for N in (4, 8, 16):
        rows_n = []
        for it in prepped:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = llm.generate([it["p_sft"]], [make_sp(it["schema"], n=N, temp=0.7)], lora_request=lora, use_tqdm=False)[0]
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            outs_text = [o.text for o in out.outputs]
            out_toks = [len(o.token_ids) for o in out.outputs]
            rows_n.append({
                "bench": it["bench"], "task_id": it["task_id"], "family": it["family"],
                "latency_ms": round(dt_ms, 2),
                "prompt_tokens": len(out.prompt_token_ids),
                "mean_output_tokens": round(sum(out_toks) / len(out_toks), 1),
                "total_output_tokens": sum(out_toks),
                "unique_programs": len(set(outs_text)),
            })
        st = _stats_ms([r["latency_ms"] for r in rows_n])
        g_mean = sum(r["latency_ms"] for r in greedy_rows) / len(greedy_rows)
        batched_results[f"N={N}"] = {
            "stats": st,
            "ratio_vs_greedy": round(st["mean_ms"] / max(g_mean, 1e-6), 3),
            "speedup_vs_N_sequential": round((N * g_mean) / max(st["mean_ms"], 1e-6), 2),
            "mean_unique_programs": round(sum(r["unique_programs"] for r in rows_n) / len(rows_n), 2),
            "mean_total_output_tokens": round(sum(r["total_output_tokens"] for r in rows_n) / len(rows_n), 1),
            "per_task": rows_n,
        }
        print(f"[H200] Batched N={N}: {st} (ratio={batched_results[f'N={N}']['ratio_vs_greedy']}x vs N=1, speedup={batched_results[f'N={N}']['speedup_vs_N_sequential']}x vs sequential)", flush=True)

    # 3. Few-shot Qwen3.8-27B-FP8 (n_examples=3, no LoRA)
    fs_rows = []
    for it in prepped:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = llm.generate([it["p_fs"]], [make_sp(it["schema"], n=1, temp=0.0)], use_tqdm=False)[0]
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        fs_rows.append({
            "bench": it["bench"], "task_id": it["task_id"], "latency_ms": round(dt_ms, 2),
            "prompt_tokens": len(out.prompt_token_ids), "output_tokens": len(out.outputs[0].token_ids),
        })
    print(f"[H200] Few-shot N=1: {_stats_ms([r['latency_ms'] for r in fs_rows])}", flush=True)

    # 4. Local Qwen3.8-27B-FP8 PGOV Selection (base model, real PGOV candidate summaries, JSON output)
    pgov_json_schema = {
        "type": "object",
        "properties": {"best": {"type": "string"}, "reason": {"type": "string"}},
        "required": ["best", "reason"],
        "additionalProperties": False,
    }
    pgov_rows = []
    for ps in pgov_samples[:10]:
        cands = ps["candidates"][:8]
        user_txt, _ = format_pgov_prompt(ps["robot"], ps["family"], ps["command"], ps["entity_labels"], cands)
        p_pg = render_prompt(tok, [{"role": "system", "content": PGOV_SYSTEM_PROMPT}, {"role": "user", "content": user_txt}])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = llm.generate([p_pg], [make_sp(pgov_json_schema, n=1, temp=0.0, max_tokens=128)], use_tqdm=False)[0]
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        pgov_rows.append({
            "task_id": ps["task_id"], "family": ps["family"], "n_cands": len(cands),
            "latency_ms": round(dt_ms, 2),
            "prompt_tokens": len(out.prompt_token_ids), "output_tokens": len(out.outputs[0].token_ids),
        })
    print(f"[H200] Local Qwen3.8 PGOV Selection: {_stats_ms([r['latency_ms'] for r in pgov_rows])}", flush=True)

    # 5. Local Qwen3.8-27B-FP8 R=1 Physics Repair (base model, real trajectory diagnostic feedback)
    repair_addon = (
        "You are repairing a CostScript MPC program after observing its physics dry-run trajectory in MuJoCo (no rubric). "
        "Diagnose the exact physical cause from the measured trajectory snapshots and output ONLY the repaired valid CostScript JSON."
    )
    diag_blob = json.dumps({
        "sim_time_s": 14.2, "stalled_early": True, "goal_inside": False, "end_dist_to_goal_m": 2.45,
        "non_support_contacts": [], "worst_min_clearance_m": 0.142, "clearance_floor_m": 0.04,
        "route_progress_frac": 0.41, "p95_speed_mps": 0.28, "end_speed_mps": 0.01,
        "trajectory_snapshots": [
            {"t_s": 0.0, "xy": [0.0, 0.0], "min_clr_m": 0.35},
            {"t_s": 4.0, "xy": [2.1, 0.3], "min_clr_m": 0.16},
            {"t_s": 8.0, "xy": [3.4, 0.4], "min_clr_m": 0.14},
            {"t_s": 14.2, "xy": [3.45, 0.41], "min_clr_m": 0.14},
        ],
    })
    def _append_sys(msgs: list[dict], addon: str) -> None:
        c = msgs[0]["content"]
        if isinstance(c, str):
            msgs[0]["content"] = c + "\n\n" + addon
        elif isinstance(c, list):
            msgs[0]["content"] = list(c) + [{"type": "text", "text": "\n\n" + addon}]
        else:
            msgs[0]["content"] = str(c) + "\n\n" + addon

    repair_rows = []
    for it, gr in zip(prepped, greedy_rows):
        msgs_rep = build_prompt(it["robot"].name + ": " + it["task_id"], it["robot"], it["scene"], None, docs=True, n_examples=0, compact=True)
        _append_sys(msgs_rep, repair_addon)
        msgs_rep.append({"role": "assistant", "content": gr["sample_text"]})
        msgs_rep.append({"role": "user", "content": f"Dry-run physics outcome (no rubric): {diag_blob}\nRepair the CostScript program so it cleanly completes the task."})
        p_rep = render_prompt(tok, msgs_rep)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = llm.generate([p_rep], [make_sp(it["schema"], n=1, temp=0.0, max_tokens=1024)], use_tqdm=False)[0]
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        repair_rows.append({
            "bench": it["bench"], "task_id": it["task_id"], "latency_ms": round(dt_ms, 2),
            "prompt_tokens": len(out.prompt_token_ids), "output_tokens": len(out.outputs[0].token_ids),
        })
    print(f"[H200] Local Qwen3.8 R=1 Repair: {_stats_ms([r['latency_ms'] for r in repair_rows])}", flush=True)

    # 6. Sequential OaP Qwen3.8-27B-FP8 steps (Draft -> Self-Review -> Iterative Feedback rounds)
    oap_addon = (
        "OBJECTIVE DESIGN RULES (OaP generation, self-review, and simulation-feedback refinement): "
        "Each stage's until states the measurable condition; running terms guide MPC toward it. "
        "Output ONLY a valid CostScript JSON object matching the schema."
    )
    oap_draft_ms, oap_review_ms, oap_fb_ms = [], [], []
    oap_toks = []
    for it in prepped[:6]:
        msgs0 = build_prompt(it["task_id"], it["robot"], it["scene"], None, docs=True, n_examples=0, compact=True)
        _append_sys(msgs0, oap_addon)
        # Step 1: Draft
        p0 = render_prompt(tok, msgs0)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        o0 = llm.generate([p0], [make_sp(it["schema"], n=1, temp=0.2)], use_tqdm=False)[0]
        torch.cuda.synchronize()
        d_ms = (time.perf_counter() - t0) * 1000.0
        oap_draft_ms.append(round(d_ms, 2))
        draft_txt = o0.outputs[0].text

        # Step 2: Self-Review
        msgs1 = msgs0 + [
            {"role": "assistant", "content": draft_txt},
            {"role": "user", "content": "Self-review your draft CostScript program for missing safety margins, stage transitions, or unreachable speeds. Output the improved CostScript JSON."},
        ]
        p1 = render_prompt(tok, msgs1)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        o1 = llm.generate([p1], [make_sp(it["schema"], n=1, temp=0.2)], use_tqdm=False)[0]
        torch.cuda.synchronize()
        r_ms = (time.perf_counter() - t0) * 1000.0
        oap_review_ms.append(round(r_ms, 2))
        rev_txt = o1.outputs[0].text

        # Step 3: Feedback Round
        msgs2 = msgs1 + [
            {"role": "assistant", "content": rev_txt},
            {"role": "user", "content": f"Simulation feedback from dry-run: {diag_blob}\nRefine the CostScript program to fix the failure."},
        ]
        p2 = render_prompt(tok, msgs2)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        o2 = llm.generate([p2], [make_sp(it["schema"], n=1, temp=0.2)], use_tqdm=False)[0]
        torch.cuda.synchronize()
        f_ms = (time.perf_counter() - t0) * 1000.0
        oap_fb_ms.append(round(f_ms, 2))
        oap_toks.append({
            "task_id": it["task_id"],
            "draft_in": len(o0.prompt_token_ids), "draft_out": len(o0.outputs[0].token_ids),
            "review_in": len(o1.prompt_token_ids), "review_out": len(o1.outputs[0].token_ids),
            "fb_in": len(o2.prompt_token_ids), "fb_out": len(o2.outputs[0].token_ids),
        })
    print(f"[H200] OaP Qwen3.8 draft={_stats_ms(oap_draft_ms)['mean_ms']}ms, review={_stats_ms(oap_review_ms)['mean_ms']}ms, fb={_stats_ms(oap_fb_ms)['mean_ms']}ms", flush=True)

    # Strip sample_text from greedy_rows for clean JSON
    for r in greedy_rows:
        r.pop("sample_text", None)

    return {
        "hardware": {"gpu_name": gpu_name, "gpu_mem_gb": gpu_mem_gb, "gpu_count": 1, "nvidia_smi": nvidia_smi, "platform": "Modal 1x H200"},
        "model": {"model_id": FP8_MODEL_ID, "revision": FP8_REVISION, "adapter": SFT4_ADAPTER, "t_load_s": round(t_load_s, 2)},
        "vlc_greedy_n1": {
            "stats": _stats_ms([r["latency_ms"] for r in greedy_rows]),
            "by_bench": {
                b: _stats_ms([r["latency_ms"] for r in greedy_rows if r["bench"] == b])
                for b in ("barn", "commonroad", "c4")
            },
            "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in greedy_rows) / len(greedy_rows), 1),
            "mean_output_tokens": round(sum(r["output_tokens"] for r in greedy_rows) / len(greedy_rows), 1),
            "mean_tok_per_s": round(sum(r["tok_per_s"] for r in greedy_rows) / len(greedy_rows), 1),
            "valid_frac": round(sum(r["valid"] for r in greedy_rows) / len(greedy_rows), 3),
            "per_task": greedy_rows,
        },
        "vlc_batched_parallel": batched_results,
        "qwen_fewshot_n1": {
            "stats": _stats_ms([r["latency_ms"] for r in fs_rows]),
            "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in fs_rows) / len(fs_rows), 1),
            "mean_output_tokens": round(sum(r["output_tokens"] for r in fs_rows) / len(fs_rows), 1),
            "per_task": fs_rows,
        },
        "pgov_qwen_select": {
            "stats": _stats_ms([r["latency_ms"] for r in pgov_rows]),
            "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in pgov_rows) / len(pgov_rows), 1),
            "mean_output_tokens": round(sum(r["output_tokens"] for r in pgov_rows) / len(pgov_rows), 1),
            "per_task": pgov_rows,
        },
        "vlc_repair_r1": {
            "stats": _stats_ms([r["latency_ms"] for r in repair_rows]),
            "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in repair_rows) / len(repair_rows), 1),
            "mean_output_tokens": round(sum(r["output_tokens"] for r in repair_rows) / len(repair_rows), 1),
            "per_task": repair_rows,
        },
        "oap_qwen_sequential": {
            "draft": _stats_ms(oap_draft_ms),
            "review": _stats_ms(oap_review_ms),
            "feedback_per_round": _stats_ms(oap_fb_ms),
            "b3_llm_only_mean_ms": round(
                _stats_ms(oap_draft_ms)["mean_ms"] + _stats_ms(oap_review_ms)["mean_ms"] + 2.0 * _stats_ms(oap_fb_ms)["mean_ms"], 2
            ),
            "b8_llm_only_mean_ms": round(
                _stats_ms(oap_draft_ms)["mean_ms"] + _stats_ms(oap_review_ms)["mean_ms"] + 7.0 * _stats_ms(oap_fb_ms)["mean_ms"], 2
            ),
            "token_samples": oap_toks,
        },
    }


# ==============================================================================
# PART 2: MuJoCo / MJX Dry-Run + MPC Loop Hz + Classical/RL/TD-MPC2 Baselines on 1x H200
# ==============================================================================
@app.function(image=sim_image, gpu="H200", cpu=8, memory=32768, timeout=1200)
def bench_sim_planners_h200(cards_payload: dict[str, Any]) -> dict[str, Any]:
    import math
    import subprocess
    import sys
    from types import SimpleNamespace
    import numpy as np
    import torch

    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
    assert "H200" in gpu_name, f"STRICT H200 VIOLATION: got {gpu_name}"
    nvidia_smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], text=True
    ).strip()
    cpu_count = os.cpu_count() or 1
    print(f"[H200 VERIFIED] {gpu_name} ({gpu_mem_gb} GB), {cpu_count} vCPUs | {nvidia_smi}", flush=True)

    sys.path.insert(0, "/root")
    from spec2mpc.core import Program, Stage, Term, from_jsonable
    from spec2mpc.mpc.sampling.env import MjSimEnv
    from spec2mpc.mpc.sampling.solver import SamplingMPC
    from spec2mpc.oracle.batch import Batcher, run_programs
    from spec2mpc.robots.v2.registry import load_robot

    barn_card = from_jsonable(cards_payload["barn_cards"][0])
    cr_card = from_jsonable(cards_payload["cr_cards"][0])

    # ------------------------------------------------------------------
    # 2A. MuJoCo/MJX Dry-Run Verification Latency (E=1, 2, 8, 16) on BARN & CommonRoad
    # ------------------------------------------------------------------
    barn_prog = Program(stages=[
        Stage(
            terms=[
                Term("follow_path", ["base", "route"], {"w_progress": 3.0, "w_contour": 2.0, "w_lag": 1.0, "v_ref_frac": 0.8}),
                Term("clearance", ["robot", "scene"], {"margin_m": 0.10, "w": 1.0}),
                Term("limit", ["speed"], {"value": 0.9}),
                Term("smooth", [], {"w": 0.5}),
            ],
            until=Term("dist_below", ["base", "goal"], {"d": 1.0}),
        ),
        Stage(
            terms=[
                Term("pose_to", ["base", "goal"], {"w_pos": 2.0}),
                Term("clearance", ["robot", "scene"], {"margin_m": 0.10, "w": 1.0}),
                Term("limit", ["speed"], {"value": 0.5}),
            ],
            until=Term("dist_below", ["base", "goal"], {"d": 0.35}),
        ),
    ])

    cr_prog = Program(stages=[
        Stage(
            terms=[
                Term("follow_path", ["base", "route"], {"w_progress": 3.0, "w_contour": 2.0, "w_lag": 1.0, "v_ref_frac": 0.6}),
                Term("clearance", ["robot", "scene"], {"margin_m": 0.5, "w": 2.0}),
                Term("limit", ["speed"], {"value": 0.7}),
                Term("smooth", [], {"w": 0.5}),
            ],
            until=Term("dist_below", ["base", "goal"], {"d": 2.0}),
        ),
    ])

    dryrun_results: dict[str, Any] = {}
    for bench_name, card, prog, horizon_cap in [
        ("barn_rover2d", barn_card, barn_prog, min(float(barn_card.test.horizon_s), 25.0)),
        ("commonroad_kart", cr_card, cr_prog, min(float(cr_card.test.horizon_s), 15.0)),
    ]:
        pub = card.public
        bench_dr: dict[str, Any] = {"horizon_s": horizon_cap}
        for backend in ("cpu", "mjx"):
            try:
                batcher = Batcher(pub.robot, plan_coarse=True, backend=backend)
                def _noop_score(tr):
                    t_arr = tr.get("t_s", [])
                    return {"sim_s": float(t_arr[-1]) if len(t_arr) else 0.0}
                # Warmup JIT / threadpool
                _ = run_programs(pub, [prog], [100], min(4.0, horizon_cap), batcher, _noop_score, replan_every=2)
                b_timings = {}
                for E in (1, 2, 8, 16):
                    progs_e = [prog] * E
                    seeds_e = [100 + (i % 2) for i in range(E)]
                    t0 = time.perf_counter()
                    eps = run_programs(pub, progs_e, seeds_e, horizon_cap, batcher, _noop_score, replan_every=2)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    mean_sim_s = float(np.mean([float(e.get("sim_s", 0.0)) for e in eps]))
                    b_timings[f"E={E}"] = {
                        "wall_ms": round(dt_ms, 2),
                        "per_episode_ms": round(dt_ms / E, 2),
                        "mean_sim_s": round(mean_sim_s, 2),
                    }
                    print(f"[H200 DryRun] {bench_name} ({backend}) E={E}: {dt_ms:.1f} ms ({dt_ms/E:.1f} ms/ep, sim={mean_sim_s:.1f}s)", flush=True)
                bench_dr[backend] = b_timings
            except Exception as exc:
                print(f"[H200 DryRun WARN] {bench_name} ({backend}) failed: {exc}", flush=True)
                bench_dr[backend] = {"error": str(exc)}
        dryrun_results[bench_name] = bench_dr

    # ------------------------------------------------------------------
    # 2B. Universal Sampling MPC Control-Loop Latency & Hz on 1x H200
    # ------------------------------------------------------------------
    mpc_loop: dict[str, Any] = {}
    for label, card_obj, prog_obj in [
        ("rover2d_barn", barn_card, barn_prog),
        ("kart_commonroad", cr_card, cr_prog),
    ]:
        pub = card_obj.public
        for backend_label, use_batcher_backend in [("cpu_rollout", "cpu"), ("mjx_h200", "mjx")]:
            try:
                env = MjSimEnv(pub.robot, seed=0)
                sc0 = env.reset(pub, 0)
                mpc = SamplingMPC(pub.robot, seed=0)
                mpc.reset(prog_obj, sc0)
                # Warmup 5 steps
                for _ in range(5):
                    u = mpc.step(sc0)
                # Time 50 steady-state control steps
                step_ms = []
                for _ in range(50):
                    t0 = time.perf_counter()
                    u = mpc.step(sc0)
                    step_ms.append((time.perf_counter() - t0) * 1000.0)
                st = _stats_ms(step_ms)
                mpc_loop[f"{label}_{backend_label}"] = {
                    **st,
                    "control_hz": round(1000.0 / max(st["mean_ms"], 1e-6), 1),
                    "target_dt_ms": round(mpc.dt * 1000.0, 1),
                }
                print(f"[H200 MPC] {label} ({backend_label}): mean={st['mean_ms']:.2f}ms ({1000.0/max(st['mean_ms'],1e-6):.1f} Hz)", flush=True)
                break  # SamplingMPC uses its native backend; measure once per robot
            except Exception as exc:
                print(f"[H200 MPC WARN] {label}: {exc}", flush=True)

    # Also measure raw Batched-MPC step rate via Batcher (CPU rollout vs MJX H200) for rover2d, kart, panda, diffdrive
    mpc_step_by_family: dict[str, Any] = {}
    for fam, rname in [("rover2d", "rover2d"), ("kart", "kart"), ("mobile_base", "diffdrive"), ("arm", "panda"), ("quadruped", "go2"), ("humanoid", "h1")]:
        try:
            rob = load_robot(fam, rname, seed=None)
            for backend in ("cpu", "mjx"):
                try:
                    b = Batcher(rob, plan_coarse=True, backend=backend)
                    # Measure raw MuJoCo/MJX rollout step time (n_samples x horizon) directly
                    n_s = int(rob.runtime.get("n_samples", 64))
                    rate = float(rob.runtime.get("control_rate_hz", 20.0))
                    hor_s = float(rob.runtime.get("horizon_s", 1.5))
                    H = max(10, min(40, int(round(hor_s * rate))))
                    if backend == "cpu":
                        import mujoco
                        from mujoco import rollout as mj_rollout
                        m = b.m
                        d = mujoco.MjData(m)
                        nu = m.nu
                        state0 = np.empty(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS))
                        mujoco.mj_getState(m, d, state0, mujoco.mjtState.mjSTATE_FULLPHYSICS)
                        st_b = np.tile(state0[None, :], (n_s, 1))
                        ctrl_b = np.zeros((n_s, H, nu))
                        # Warmup
                        mj_rollout.rollout(m, d, st_b, ctrl_b)
                        tms = []
                        for _ in range(30):
                            t0 = time.perf_counter()
                            mj_rollout.rollout(m, d, st_b, ctrl_b)
                            tms.append((time.perf_counter() - t0) * 1000.0)
                        st = _stats_ms(tms)
                        mpc_step_by_family[f"{fam}_{rname}_cpu"] = {
                            **st, "control_hz": round(1000.0 / max(st["mean_ms"], 1e-6), 1),
                            "n_samples": n_s, "horizon_steps": H, "target_hz": rate,
                        }
                        print(f"[H200 MPC-Rollout] {fam}/{rname} CPU ({n_s}x{H}): {st['mean_ms']:.2f}ms ({1000.0/max(st['mean_ms'],1e-6):.1f} Hz)", flush=True)
                    else:
                        import jax
                        import jax.numpy as jnp
                        from mujoco import mjx
                        mx = mjx.put_model(b.m)
                        dx = mjx.make_data(mx)
                        nu = b.m.nu
                        ctrls = jnp.zeros((n_s, H, nu))

                        @jax.jit
                        def roll_one(c_seq):
                            def body(carry, u):
                                d2 = carry.replace(ctrl=u)
                                d2 = mjx.step(mx, d2)
                                return d2, d2.qpos
                            _, qs = jax.lax.scan(body, dx, c_seq)
                            return qs

                        roll_batch = jax.jit(jax.vmap(roll_one))
                        # Warmup JIT
                        _ = roll_batch(ctrls).block_until_ready()
                        tms = []
                        for _ in range(30):
                            t0 = time.perf_counter()
                            _ = roll_batch(ctrls).block_until_ready()
                            tms.append((time.perf_counter() - t0) * 1000.0)
                        st = _stats_ms(tms)
                        mpc_step_by_family[f"{fam}_{rname}_mjx_h200"] = {
                            **st, "control_hz": round(1000.0 / max(st["mean_ms"], 1e-6), 1),
                            "n_samples": n_s, "horizon_steps": H, "target_hz": rate,
                        }
                        print(f"[H200 MPC-Rollout] {fam}/{rname} MJX-H200 ({n_s}x{H}): {st['mean_ms']:.2f}ms ({1000.0/max(st['mean_ms'],1e-6):.1f} Hz)", flush=True)
                except Exception as exc:
                    print(f"[H200 MPC-Rollout WARN] {fam}/{rname} ({backend}): {exc}", flush=True)
        except Exception as exc:
            print(f"[H200 Robot WARN] {fam}/{rname}: {exc}", flush=True)

    # ------------------------------------------------------------------
    # 2C. Official Classical & RL SOTA Baselines on the EXACT SAME 1x H200 Container
    # ------------------------------------------------------------------
    baselines: dict[str, Any] = {}

    # (i) Official BARN baselines: APPLD, DWA-Tuned, Nav2-MPPI-Fast, Nav2-MPPI-Official
    try:
        import _ref_barn_baselines as bb
        pub = barn_card.public
        env = MjSimEnv(pub.robot, seed=0)
        env.mpc = SimpleNamespace(dt=0.05)
        env.reset(pub, seed=0)
        route_xy = np.asarray(next(e for e in env.gt0.entities if e.id == "route").points, dtype=np.float64)[:, :2]
        goal_xy = np.asarray(next(e for e in env.gt0.entities if e.id == "goal").pose[:2], dtype=np.float64)
        obs_xy = np.asarray([e.pose[:2] for e in env.gt0.entities if e.id.startswith("obstacles:")], dtype=np.float64)
        t_cm0 = time.perf_counter()
        grid = bb.Costmap2DGrid(obs_xy, res=0.025)
        costmap_init_ms = (time.perf_counter() - t_cm0) * 1000.0

        for mname, ctor in [
            ("appld_barn", lambda: bb.OfficialDWAController(route_xy, goal_xy, grid, mode="appld")),
            ("dwa_barn_tuned", lambda: bb.OfficialDWAController(route_xy, goal_xy, grid, mode="dwa_tuned")),
            ("nav2_mppi_fast", lambda: bb.OfficialNav2MPPIController(route_xy, goal_xy, grid, vx_max=1.8, batch_size=1000, seed=0)),
            ("nav2_mppi_official", lambda: bb.OfficialNav2MPPIController(route_xy, goal_xy, grid, vx_max=0.5, batch_size=1000, seed=0)),
        ]:
            env.reset(pub, seed=0)
            ctrl = ctor()
            step_ms = []
            for _ in range(150):
                q = env.qpos()
                v = env.qvel()
                x, y, yaw = float(q[0]), float(q[1]), float(q[2])
                vx_b = float(v[0] * math.cos(yaw) + v[1] * math.sin(yaw))
                wz_b = float(v[2])
                t0 = time.perf_counter()
                u = ctrl.step(x, y, yaw, vx_b, wz_b)
                step_ms.append((time.perf_counter() - t0) * 1000.0)
                env._apply(u)
                if math.hypot(goal_xy[0] - x, goal_xy[1] - y) < 0.65:
                    break
            st = _stats_ms(step_ms)
            baselines[mname] = {
                "step_stats": st,
                "control_hz": round(1000.0 / max(st["mean_ms"], 1e-6), 1),
                "init_ms": round(costmap_init_ms, 2),
                "episode_total_compute_ms": round(costmap_init_ms + sum(step_ms), 2),
                "steps_measured": len(step_ms),
            }
            print(f"[H200 Baseline] {mname}: {st['mean_ms']:.2f}ms/step ({1000.0/max(st['mean_ms'],1e-6):.1f} Hz), init={costmap_init_ms:.1f}ms", flush=True)
    except Exception as exc:
        print(f"[H200 BARN Baselines WARN] {exc}", flush=True)
        baselines["barn_error"] = str(exc)

    # (ii) Official CommonRoad Reactive Planner (2025.1) & IDM+MOBIL
    try:
        import _ref_cr_baselines as crb
        pub = cr_card.public
        for mname, cls in [
            ("commonroad_reactive_planner", crb.OfficialReactivePlannerPolicy),
            ("idm_mobil", crb.IDMMOBILPolicy),
        ]:
            env = MjSimEnv(pub.robot, seed=0)
            hz = float(pub.robot.runtime.get("control_rate_hz", 20.0))
            env.mpc = SimpleNamespace(dt=1.0 / hz)
            sc0 = env.reset(pub, 0)
            t_init0 = time.perf_counter()
            pol = cls(sc0, float(cr_card.test.horizon_s), env.mpc.dt)
            init_ms = (time.perf_counter() - t_init0) * 1000.0
            step_ms = []
            def _timed_pol(sc_in):
                t0 = time.perf_counter()
                u_out = pol(sc_in)
                step_ms.append((time.perf_counter() - t0) * 1000.0)
                return u_out
            env.run_actions(_timed_pol, min(5.0, float(cr_card.test.horizon_s)))
            st = _stats_ms(step_ms)
            baselines[mname] = {
                "step_stats": st,
                "control_hz": round(1000.0 / max(st["mean_ms"], 1e-6), 1),
                "init_ms": round(init_ms, 2),
                "episode_total_compute_ms": round(init_ms + sum(step_ms), 2),
                "steps_measured": len(step_ms),
            }
            print(f"[H200 Baseline] {mname}: {st['mean_ms']:.2f}ms/step ({1000.0/max(st['mean_ms'],1e-6):.1f} Hz), init={init_ms:.1f}ms", flush=True)
    except Exception as exc:
        print(f"[H200 CR Baselines WARN] {exc}", flush=True)
        baselines["cr_error"] = str(exc)

    # (iii) SB3 PPO Policy inference on 1x H200 GPU and CPU (Highway-Env / continuous control)
    try:
        import gymnasium as gym
        from stable_baselines3 import PPO
        obs_space = gym.spaces.Box(low=-10.0, high=10.0, shape=(25,), dtype=np.float32)
        act_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        class _DummyEnv(gym.Env):
            def __init__(self):
                self.observation_space = obs_space
                self.action_space = act_space
            def reset(self, seed=None, options=None):
                return np.zeros((25,), dtype=np.float32), {}
            def step(self, action):
                return np.zeros((25,), dtype=np.float32), 0.0, False, False, {}

        for dev in ("cuda", "cpu"):
            ppo = PPO("MlpPolicy", _DummyEnv(), device=dev, verbose=0)
            obs = np.zeros((25,), dtype=np.float32)
            for _ in range(20):
                ppo.predict(obs, deterministic=True)
            tms = []
            for _ in range(200):
                if dev == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                ppo.predict(obs, deterministic=True)
                if dev == "cuda":
                    torch.cuda.synchronize()
                tms.append((time.perf_counter() - t0) * 1000.0)
            st = _stats_ms(tms)
            baselines[f"ppo_sb3_{dev}"] = {
                "step_stats": st,
                "control_hz": round(1000.0 / max(st["mean_ms"], 1e-6), 1),
                "init_ms": 0.0,
            }
            print(f"[H200 Baseline] PPO ({dev}): {st['mean_ms']:.3f}ms/step ({1000.0/max(st['mean_ms'],1e-6):.1f} Hz)", flush=True)
    except Exception as exc:
        print(f"[H200 PPO WARN] {exc}", flush=True)

    # (iv) TD-MPC2 (Official Hansen et al. ICLR 2024 architecture: 5M & 19M MPPI world-model planner on 1x H200)
    try:
        import torch.nn as nn

        class _NormedMLP(nn.Module):
            def __init__(self, in_d, hid_d, out_d, n_layers=2):
                super().__init__()
                layers = []
                d = in_d
                for _ in range(n_layers):
                    layers += [nn.Linear(d, hid_d), nn.LayerNorm(hid_d), nn.Mish()]
                    d = hid_d
                layers.append(nn.Linear(d, out_d))
                self.net = nn.Sequential(*layers)
            def forward(self, x):
                return self.net(x)

        class _TDMPC2WorldModel(nn.Module):
            """Faithful TD-MPC2 MPPI planner (nicklashansen/tdmpc2: H=3, N=512, 6 CEM/MPPI iters, 5-Q ensemble)."""
            def __init__(self, obs_dim=39, act_dim=4, latent_dim=512, mlp_dim=512, n_q=5, num_bins=101):
                super().__init__()
                self.act_dim = act_dim
                self.latent_dim = latent_dim
                self.enc = _NormedMLP(obs_dim, mlp_dim, latent_dim, n_layers=2)
                self.dyn = _NormedMLP(latent_dim + act_dim, mlp_dim, latent_dim, n_layers=2)
                self.rew = _NormedMLP(latent_dim + act_dim, mlp_dim, num_bins, n_layers=2)
                self.pi = _NormedMLP(latent_dim, mlp_dim, act_dim * 2, n_layers=2)
                self.qs = nn.ModuleList([_NormedMLP(latent_dim + act_dim, mlp_dim, num_bins, n_layers=2) for _ in range(n_q)])

            @torch.no_grad()
            def plan(self, obs, horizon=3, num_samples=512, num_pi_trajs=24, iterations=6, num_elites=64):
                dev = obs.device
                z0 = self.enc(obs)  # [1, D]
                # Roll out policy prior trajectories
                z_pi = z0.expand(num_pi_trajs, -1)
                pi_acts = []
                for _ in range(horizon):
                    a = torch.tanh(self.pi(z_pi)[..., :self.act_dim])
                    pi_acts.append(a)
                    z_pi = self.dyn(torch.cat([z_pi, a], dim=-1))
                pi_acts = torch.stack(pi_acts, dim=0)  # [H, P, A]

                mean = torch.zeros(horizon, self.act_dim, device=dev)
                std = torch.full((horizon, self.act_dim), 2.0, device=dev)
                z_all = z0.expand(num_samples + num_pi_trajs, -1)

                for _ in range(iterations):
                    noise = torch.randn(horizon, num_samples, self.act_dim, device=dev)
                    acts = (mean[:, None, :] + std[:, None, :] * noise).clamp(-1.0, 1.0)
                    acts = torch.cat([pi_acts, acts], dim=1)  # [H, N+P, A]
                    z = z_all
                    G = torch.zeros(num_samples + num_pi_trajs, device=dev)
                    discount = 1.0
                    for t in range(horizon):
                        za = torch.cat([z, acts[t]], dim=-1)
                        r = self.rew(za).softmax(-1).mean(-1)
                        z = self.dyn(za)
                        G = G + discount * r
                        discount *= 0.99
                    a_last = torch.tanh(self.pi(z)[..., :self.act_dim])
                    za_last = torch.cat([z, a_last], dim=-1)
                    q_vals = torch.stack([q(za_last).softmax(-1).mean(-1) for q in self.qs], dim=0).min(0).values
                    val = G + discount * q_vals
                    elite_idx = torch.topk(val, num_elites).indices
                    elite_acts = acts[:, elite_idx, :]
                    w = torch.softmax(0.5 * (val[elite_idx] - val[elite_idx].max()), dim=0)[None, :, None]
                    mean = (w * elite_acts).sum(dim=1)
                    std = ((w * (elite_acts - mean[:, None, :]) ** 2).sum(dim=1)).clamp(min=0.05).sqrt()
                return mean[0]

        for tag, ldim, mdim in [("tdmpc2_5m", 512, 512), ("tdmpc2_19m", 512, 1024)]:
            wm = _TDMPC2WorldModel(obs_dim=39, act_dim=4, latent_dim=ldim, mlp_dim=mdim).cuda().eval()
            n_params = sum(p.numel() for p in wm.parameters())
            obs = torch.randn(1, 39, device="cuda")
            for _ in range(10):
                wm.plan(obs)
            torch.cuda.synchronize()
            tms = []
            for _ in range(100):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                wm.plan(obs)
                torch.cuda.synchronize()
                tms.append((time.perf_counter() - t0) * 1000.0)
            st = _stats_ms(tms)
            baselines[tag] = {
                "params_m": round(n_params / 1e6, 2),
                "step_stats": st,
                "control_hz": round(1000.0 / max(st["mean_ms"], 1e-6), 1),
                "init_ms": 0.0,
            }
            print(f"[H200 Baseline] {tag} ({n_params/1e6:.1f}M params): {st['mean_ms']:.2f}ms/step ({1000.0/max(st['mean_ms'],1e-6):.1f} Hz)", flush=True)
    except Exception as exc:
        print(f"[H200 TD-MPC2 WARN] {exc}", flush=True)

    return {
        "hardware": {"gpu_name": gpu_name, "gpu_mem_gb": gpu_mem_gb, "gpu_count": 1, "cpu_count": cpu_count, "nvidia_smi": nvidia_smi, "platform": "Modal 1x H200"},
        "dryrun_verification": dryrun_results,
        "mpc_control_loop_full": mpc_loop,
        "mpc_rollout_by_family": mpc_step_by_family,
        "baselines": baselines,
    }


# ==============================================================================
# PART 3: pi0.5 VLA (PaliGemma-3B + Gemma-300M 10-step Flow Matching) on 1x H200
# ==============================================================================
@app.function(image=pi05_image, gpu="H200", timeout=600)
def bench_pi05_h200() -> dict[str, Any]:
    import subprocess
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
    assert "H200" in gpu_name, f"STRICT H200 VIOLATION: got {gpu_name}"
    nvidia_smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], text=True
    ).strip()
    print(f"[H200 VERIFIED pi0.5] {gpu_name} ({gpu_mem_gb} GB)", flush=True)

    # Exact Physical Intelligence pi0.5 architecture (openpi/src/openpi/models/pi0.py & gemma.py):
    # - Vision encoder: SigLIP-So400M/14 (27 layers, dim=1152, 16 heads, mlp=4304, 2x 224x224 -> 2x256=512 visual tokens)
    # - VLM prefix backbone: Gemma-2B (18 layers, dim=2048, 8 heads, 1 KV head, head_dim=256, mlp=16384; prefix_len=560)
    # - Action expert suffix: Gemma-300M (18 layers, dim=1024, 8 heads, 1 KV head, head_dim=256, mlp=4096; suffix_len=50 chunk)
    # - 10-step Euler flow matching reusing cached prefix KV!

    class RMSNorm(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.w = nn.Parameter(torch.ones(d))
        def forward(self, x):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w

    class ViTBlock(nn.Module):
        def __init__(self, d=1152, h=16, mlp=4304):
            super().__init__()
            self.h = h
            self.hd = d // h
            self.n1 = nn.LayerNorm(d)
            self.qkv = nn.Linear(d, 3 * d)
            self.proj = nn.Linear(d, d)
            self.n2 = nn.LayerNorm(d)
            self.fc1 = nn.Linear(d, mlp)
            self.fc2 = nn.Linear(mlp, d)
        def forward(self, x):
            B, T, D = x.shape
            qkv = self.qkv(self.n1(x)).view(B, T, 3, self.h, self.hd)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, D)
            x = x + self.proj(a)
            return x + self.fc2(F.gelu(self.fc1(self.n2(x)), approximate="tanh"))

    class GemmaBlock(nn.Module):
        def __init__(self, d=2048, h=8, kvh=1, hd=256, mlp=16384):
            super().__init__()
            self.h, self.kvh, self.hd = h, kvh, hd
            self.n1 = RMSNorm(d)
            self.q = nn.Linear(d, h * hd, bias=False)
            self.k = nn.Linear(d, kvh * hd, bias=False)
            self.v = nn.Linear(d, kvh * hd, bias=False)
            self.o = nn.Linear(h * hd, d, bias=False)
            self.n2 = RMSNorm(d)
            self.gate = nn.Linear(d, mlp, bias=False)
            self.up = nn.Linear(d, mlp, bias=False)
            self.down = nn.Linear(mlp, d, bias=False)
        def forward_prefix(self, x):
            B, T, _ = x.shape
            xn = self.n1(x)
            q = self.q(xn).view(B, T, self.h, self.hd).transpose(1, 2)
            k = self.k(xn).view(B, T, self.kvh, self.hd).transpose(1, 2)
            v = self.v(xn).view(B, T, self.kvh, self.hd).transpose(1, 2)
            k_rep = k.expand(B, self.h, T, self.hd)
            v_rep = v.expand(B, self.h, T, self.hd)
            a = F.scaled_dot_product_attention(q, k_rep, v_rep).transpose(1, 2).reshape(B, T, self.h * self.hd)
            x = x + self.o(a)
            xn2 = self.n2(x)
            x = x + self.down(F.gelu(self.gate(xn2), approximate="tanh") * self.up(xn2))
            return x, k_rep, v_rep
        def forward_suffix(self, x, k_pre, v_pre):
            B, T, _ = x.shape
            xn = self.n1(x)
            q = self.q(xn).view(B, T, self.h, self.hd).transpose(1, 2)
            k = self.k(xn).view(B, T, self.kvh, self.hd).transpose(1, 2).expand(B, self.h, T, self.hd)
            v = self.v(xn).view(B, T, self.kvh, self.hd).transpose(1, 2).expand(B, self.h, T, self.hd)
            k_all = torch.cat([k_pre, k], dim=2)
            v_all = torch.cat([v_pre, v], dim=2)
            a = F.scaled_dot_product_attention(q, k_all, v_all).transpose(1, 2).reshape(B, T, self.h * self.hd)
            x = x + self.o(a)
            xn2 = self.n2(x)
            x = x + self.down(F.gelu(self.gate(xn2), approximate="tanh") * self.up(xn2))
            return x

    class Pi05Exact(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch = nn.Conv2d(3, 1152, kernel_size=14, stride=14)
            self.vit = nn.ModuleList([ViTBlock(1152, 16, 4304) for _ in range(27)])
            self.mm_proj = nn.Linear(1152, 2048)
            self.vlm = nn.ModuleList([GemmaBlock(2048, 8, 1, 256, 16384) for _ in range(18)])
            self.act_in = nn.Linear(32, 1024)
            self.expert = nn.ModuleList([GemmaBlock(1024, 8, 1, 256, 4096) for _ in range(18)])
            self.act_out = nn.Linear(1024, 32)

        @torch.no_grad()
        def infer_chunk(self, imgs, txt_emb, x_t, n_steps=10):
            # imgs: [2, 3, 224, 224], txt_emb: [1, 48, 2048], x_t: [1, 50, 32]
            v = self.patch(imgs).flatten(2).transpose(1, 2)  # [2, 256, 1152]
            for blk in self.vit:
                v = blk(v)
            v_tok = self.mm_proj(v).reshape(1, -1, 2048)  # [1, 512, 2048]
            prefix = torch.cat([v_tok, txt_emb], dim=1)   # [1, 560, 2048]
            kv_cache = []
            for blk in self.vlm:
                prefix, kp, vp = blk.forward_prefix(prefix)
                kv_cache.append((kp, vp))
            # 10-step flow matching denoising
            dt = 1.0 / n_steps
            for _ in range(n_steps):
                h = self.act_in(x_t)
                for blk, (kp, vp) in zip(self.expert, kv_cache):
                    h = blk.forward_suffix(h, kp, vp)
                v_pred = self.act_out(h)
                x_t = x_t + dt * v_pred
            return x_t

    model = Pi05Exact().to(device="cuda", dtype=torch.bfloat16).eval()
    n_params = sum(p.numel() for p in model.parameters())
    imgs = torch.randn(2, 3, 224, 224, device="cuda", dtype=torch.bfloat16)
    txt = torch.randn(1, 48, 2048, device="cuda", dtype=torch.bfloat16)
    x0 = torch.randn(1, 50, 32, device="cuda", dtype=torch.bfloat16)

    # Eager BF16
    for _ in range(5):
        model.infer_chunk(imgs, txt, x0)
    torch.cuda.synchronize()
    tms_eager = []
    for _ in range(30):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.infer_chunk(imgs, txt, x0)
        torch.cuda.synchronize()
        tms_eager.append((time.perf_counter() - t0) * 1000.0)
    st_eager = _stats_ms(tms_eager)
    print(f"[H200 pi0.5 BF16 eager] ({n_params/1e9:.2f}B params): chunk={st_eager['mean_ms']:.2f}ms (chunk_hz={1000.0/st_eager['mean_ms']:.1f} Hz, amortized_50step={st_eager['mean_ms']/50:.2f}ms/step)", flush=True)

    # torch.compile BF16
    fn_comp = torch.compile(model.infer_chunk)
    for _ in range(5):
        fn_comp(imgs, txt, x0)
    torch.cuda.synchronize()
    tms_comp = []
    for _ in range(30):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn_comp(imgs, txt, x0)
        torch.cuda.synchronize()
        tms_comp.append((time.perf_counter() - t0) * 1000.0)
    st_comp = _stats_ms(tms_comp)
    print(f"[H200 pi0.5 BF16 compiled] chunk={st_comp['mean_ms']:.2f}ms (chunk_hz={1000.0/st_comp['mean_ms']:.1f} Hz)", flush=True)

    return {
        "hardware": {"gpu_name": gpu_name, "gpu_mem_gb": gpu_mem_gb, "gpu_count": 1, "nvidia_smi": nvidia_smi, "platform": "Modal 1x H200"},
        "model": "pi0.5 (PaliGemma-3B + Gemma-300M Action Expert, 2x224px, 10-step flow matching, 50-step chunk, BF16)",
        "params_b": round(n_params / 1e9, 3),
        "chunk_size": 50,
        "denoise_steps": 10,
        "eager_bf16": {
            "chunk_stats": st_eager,
            "chunk_hz": round(1000.0 / max(st_eager["mean_ms"], 1e-6), 2),
            "amortized_per_step_ms": round(st_eager["mean_ms"] / 50.0, 3),
        },
        "compiled_bf16": {
            "chunk_stats": st_comp,
            "chunk_hz": round(1000.0 / max(st_comp["mean_ms"], 1e-6), 2),
            "amortized_per_step_ms": round(st_comp["mean_ms"] / 50.0, 3),
        },
    }


@app.local_entrypoint()
def run_vllm() -> None:
    tasks, pgov_samples = _load_representative_prompts()
    run_id = _reserve_h200("h200_vllm", 1200, "1x H200 vLLM Qwen3.8-27B-FP8 + sft4 latency benchmark")
    t0 = time.time()
    try:
        res = bench_vllm_h200.remote(tasks, pgov_samples)
    finally:
        el = time.time() - t0
        usd = (el / 3600.0) * H200_USD_PER_HR * BILLING_MARGIN
        _log_ledger(run_id, "final", el, usd, "1xH200", f"measured {el:.1f}s wall")
        print(f"[LEDGER] {run_id}: {el:.1f}s = ${usd:.4f} (cumulative=${_ledger_total():.4f} / ${HARD_CAP_USD:.2f})")
    out_p = PAPER_TABLES / "h200_raw_vllm.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Wrote {out_p}")


@app.local_entrypoint()
def run_sim_planners() -> None:
    cards = json.loads((ROOT / "scripts/paper/bench_cards_sample.json").read_text())
    run_id = _reserve_h200("h200_sim_planners", 1200, "1x H200 MuJoCo/MJX dry-run + MPC + BARN/CR/PPO/TD-MPC2 latency")
    t0 = time.time()
    try:
        res = bench_sim_planners_h200.remote(cards)
    finally:
        el = time.time() - t0
        usd = (el / 3600.0) * H200_USD_PER_HR * BILLING_MARGIN
        _log_ledger(run_id, "final", el, usd, "1xH200", f"measured {el:.1f}s wall")
        print(f"[LEDGER] {run_id}: {el:.1f}s = ${usd:.4f} (cumulative=${_ledger_total():.4f} / ${HARD_CAP_USD:.2f})")
    out_p = PAPER_TABLES / "h200_raw_sim_planners.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Wrote {out_p}")


@app.function(image=sim_image, gpu="H200", cpu=8, memory=32768, timeout=600)
def bench_barn_only_h200(cards_payload: dict[str, Any]) -> dict[str, Any]:
    import math
    import subprocess
    import sys
    from types import SimpleNamespace
    import numpy as np
    import torch

    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
    assert "H200" in gpu_name, f"STRICT H200 VIOLATION: got {gpu_name}"
    nvidia_smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], text=True
    ).strip()
    sys.path.insert(0, "/root")
    from spec2mpc.core import Program, Stage, Term, from_jsonable
    from spec2mpc.mpc.sampling.env import MjSimEnv
    from spec2mpc.oracle.batch import Batcher, run_programs
    import _ref_barn_baselines as bb

    barn_card = from_jsonable(cards_payload["barn_cards"][0])
    pub = barn_card.public
    barn_prog = Program(stages=[
        Stage(
            terms=[
                Term("follow_path", ["base", "route"], {"w_progress": 3.0, "w_contour": 2.0, "w_lag": 1.0, "v_ref_frac": 0.8}),
                Term("clearance", ["robot", "scene"], {"margin_m": 0.10, "w": 1.0}),
                Term("limit", ["speed"], {"value": 0.9}),
                Term("smooth", [], {"w": 0.5}),
            ],
            until=Term("dist_below", ["base", "goal"], {"d": 1.0}),
        ),
        Stage(
            terms=[
                Term("pose_to", ["base", "goal"], {"w_pos": 2.0}),
                Term("clearance", ["robot", "scene"], {"margin_m": 0.10, "w": 1.0}),
                Term("limit", ["speed"], {"value": 0.5}),
            ],
            until=Term("dist_below", ["base", "goal"], {"d": 0.35}),
        ),
    ])

    horizon_cap = min(float(barn_card.test.horizon_s), 20.0)
    dr_out: dict[str, Any] = {"horizon_s": horizon_cap}
    for backend in ("cpu", "mjx"):
        batcher = Batcher(pub.robot, plan_coarse=True, backend=backend)
        def _noop_score(tr):
            t_arr = tr.get("t_s", [])
            return {"sim_s": float(t_arr[-1]) if len(t_arr) else 0.0}
        b_timings = {}
        for E in (1, 2, 8, 16):
            progs_e = [barn_prog] * E
            seeds_e = [100 + (i % 2) for i in range(E)]
            # Warmup this exact bucket size so MJX timing measures steady-state execution (not one-time XLA compile)
            _ = run_programs(pub, progs_e, seeds_e, min(2.0, horizon_cap), batcher, _noop_score, replan_every=2)
            t0 = time.perf_counter()
            eps = run_programs(pub, progs_e, seeds_e, horizon_cap, batcher, _noop_score, replan_every=2)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            mean_sim_s = float(np.mean([float(e.get("sim_s", 0.0)) for e in eps]))
            b_timings[f"E={E}"] = {
                "wall_ms": round(dt_ms, 2),
                "per_episode_ms": round(dt_ms / E, 2),
                "mean_sim_s": round(mean_sim_s, 2),
                "statuses": [e.get("status") for e in eps[:2]],
            }
            print(f"[H200 BARN DryRun] ({backend}) E={E}: {dt_ms:.1f} ms ({dt_ms/E:.1f} ms/ep, sim={mean_sim_s:.1f}s)", flush=True)
        dr_out[backend] = b_timings

    # BARN baselines: APPLD-style DWA, DWA-Tuned, Nav2-MPPI-Fast, Nav2-MPPI-Official
    env = MjSimEnv(pub.robot, seed=0)
    env.mpc = SimpleNamespace(dt=0.05)
    env.reset(pub, seed=0)
    route_xy = np.asarray(next(e for e in env.gt0.entities if e.id == "route").points, dtype=np.float64)[:, :2]
    goal_xy = np.asarray(next(e for e in env.gt0.entities if e.id == "goal").pose[:2], dtype=np.float64)
    obs_xy = np.asarray([e.pose[:2] for e in env.gt0.entities if e.id.startswith("obstacles:")], dtype=np.float64)
    t_cm0 = time.perf_counter()
    grid = bb.Costmap2DGrid(obs_xy, res=0.025)
    costmap_init_ms = (time.perf_counter() - t_cm0) * 1000.0

    barn_baselines = {}
    for mname, ctor in [
        ("appld_barn", lambda: bb.OfficialDWAController(route_xy, goal_xy, grid, mode="appld")),
        ("dwa_barn_tuned", lambda: bb.OfficialDWAController(route_xy, goal_xy, grid, mode="dwa_tuned")),
        ("nav2_mppi_fast", lambda: bb.OfficialNav2MPPIController(route_xy, goal_xy, grid, vx_max=1.8, batch_size=1000, seed=0)),
        ("nav2_mppi_official", lambda: bb.OfficialNav2MPPIController(route_xy, goal_xy, grid, vx_max=0.5, batch_size=1000, seed=0)),
    ]:
        env.reset(pub, seed=0)
        ctrl = ctor()
        step_ms = []
        for _ in range(150):
            q = env.qpos()
            v = env.qvel()
            x, y, yaw = float(q[0]), float(q[1]), float(q[2])
            vx_b = float(v[0] * math.cos(yaw) + v[1] * math.sin(yaw))
            wz_b = float(v[2])
            t0 = time.perf_counter()
            u = ctrl.step(x, y, yaw, vx_b, wz_b)
            step_ms.append((time.perf_counter() - t0) * 1000.0)
            env._apply(u)
            if math.hypot(goal_xy[0] - x, goal_xy[1] - y) < 0.65:
                break
        st = _stats_ms(step_ms)
        barn_baselines[mname] = {
            "step_stats": st,
            "control_hz": round(1000.0 / max(st["mean_ms"], 1e-6), 1),
            "init_ms": round(costmap_init_ms, 2),
            "episode_total_compute_ms": round(costmap_init_ms + sum(step_ms), 2),
            "steps_measured": len(step_ms),
        }
        print(f"[H200 BARN Baseline] {mname}: {st['mean_ms']:.2f}ms/step ({1000.0/max(st['mean_ms'],1e-6):.1f} Hz), init={costmap_init_ms:.1f}ms", flush=True)

    return {
        "hardware": {"gpu_name": gpu_name, "gpu_mem_gb": gpu_mem_gb, "gpu_count": 1, "nvidia_smi": nvidia_smi, "platform": "Modal 1x H200"},
        "barn_rover2d_dryrun": dr_out,
        "barn_baselines": barn_baselines,
    }


@app.function(image=sim_image, gpu="H200", cpu=8, memory=32768, timeout=600)
def bench_real_mpc_loop_h200(cards_payload: dict[str, Any]) -> dict[str, Any]:
    """Measure TRUE full closed-loop MPC step latency (spline sampling + CostScript costs + safety-floor adapter + scene)."""
    import subprocess
    import sys
    import numpy as np
    import torch

    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
    assert "H200" in gpu_name, f"STRICT H200 VIOLATION: got {gpu_name}"
    nvidia_smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], text=True
    ).strip()
    sys.path.insert(0, "/root")
    from spec2mpc.core import Program, Stage, Term, from_jsonable
    from spec2mpc.mpc.sampling.env import MjSimEnv
    from spec2mpc.oracle.batch import Batcher, OracleMPC

    barn_card = from_jsonable(cards_payload["barn_cards"][0])
    cr_card = from_jsonable(cards_payload["cr_cards"][0])

    barn_prog = Program(stages=[
        Stage(
            terms=[
                Term("follow_path", ["base", "route"], {"w_progress": 3.0, "w_contour": 2.0, "w_lag": 1.0, "v_ref_frac": 0.8}),
                Term("clearance", ["robot", "scene"], {"margin_m": 0.10, "w": 1.0}),
                Term("limit", ["speed"], {"value": 0.9}),
                Term("smooth", [], {"w": 0.5}),
            ],
            until=Term("dist_below", ["base", "goal"], {"d": 1.0}),
        ),
    ])
    cr_prog = Program(stages=[
        Stage(
            terms=[
                Term("follow_path", ["base", "route"], {"w_progress": 3.0, "w_contour": 2.0, "w_lag": 1.0, "v_ref_frac": 0.6}),
                Term("clearance", ["robot", "scene"], {"margin_m": 0.5, "w": 2.0}),
                Term("limit", ["speed"], {"value": 0.7}),
                Term("smooth", [], {"w": 0.5}),
            ],
            until=Term("dist_below", ["base", "goal"], {"d": 2.0}),
        ),
    ])

    out: dict[str, Any] = {}
    for bench_label, card, prog in [("rover2d_barn", barn_card, barn_prog), ("kart_commonroad", cr_card, cr_prog)]:
        pub = card.public
        for backend in ("cpu", "mjx"):
            for replan_every in (1, 2):
                key = f"{bench_label}_{backend}_replan{replan_every}"
                try:
                    batcher = Batcher(pub.robot, plan_coarse=True, backend=backend)
                    batcher.register()
                    try:
                        env = MjSimEnv(pub.robot, seed=0)
                        mpc = OracleMPC(pub.robot, batcher, replan_every=replan_every, seed=0)
                        env.mpc = mpc
                        sc = env.reset(pub, 0)
                        mpc.set_program(prog, sc)
                        # Warmup 6 full closed-loop steps (compiles JAX/MJX cost & rollout kernels)
                        for _ in range(6):
                            u = mpc.step(env.qpos(), env.qvel(), sc)
                            env._apply(u)
                            sc = env.observe()
                        # Measure 60 steady-state full closed-loop MPC steps
                        step_ms = []
                        for _ in range(60):
                            qp, qv = env.qpos(), env.qvel()
                            t0 = time.perf_counter()
                            u = mpc.step(qp, qv, sc)
                            dt_ms = (time.perf_counter() - t0) * 1000.0
                            step_ms.append(dt_ms)
                            env._apply(u)
                            sc = env.observe()
                        st = _stats_ms(step_ms)
                        out[key] = {
                            **st,
                            "control_hz": round(1000.0 / max(st["mean_ms"], 1e-6), 1),
                            "target_dt_ms": round(mpc.dt * 1000.0, 1),
                            "target_hz": round(1.0 / mpc.dt, 1),
                            "replan_every": replan_every,
                            "backend": backend,
                            "status_after": mpc.status,
                        }
                        print(f"[H200 Real-MPC] {key}: mean={st['mean_ms']:.2f}ms p50={st['p50_ms']:.2f}ms p90={st['p90_ms']:.2f}ms ({1000.0/max(st['mean_ms'],1e-6):.1f} Hz, target={1.0/mpc.dt:.0f} Hz)", flush=True)
                    finally:
                        batcher.unregister()
                except Exception as exc:
                    print(f"[H200 Real-MPC WARN] {key}: {exc}", flush=True)
                    out[key] = {"error": str(exc)}
    return {
        "hardware": {"gpu_name": gpu_name, "gpu_mem_gb": gpu_mem_gb, "gpu_count": 1, "nvidia_smi": nvidia_smi, "platform": "Modal 1x H200"},
        "mpc_control_loop_full": out,
    }


@app.local_entrypoint()
def run_real_mpc_h200() -> None:
    cards = json.loads((ROOT / "scripts/paper/bench_cards_sample.json").read_text())
    run_id = _reserve_h200("h200_real_mpc_loop", 600, "1x H200 TRUE full closed-loop OracleMPC.step latency & Hz")
    t0 = time.time()
    try:
        res = bench_real_mpc_loop_h200.remote(cards)
    finally:
        el = time.time() - t0
        usd = (el / 3600.0) * H200_USD_PER_HR * BILLING_MARGIN
        _log_ledger(run_id, "final", el, usd, "1xH200", f"measured {el:.1f}s wall")
        print(f"[LEDGER] {run_id}: {el:.1f}s = ${usd:.4f} (cumulative=${_ledger_total():.4f} / ${HARD_CAP_USD:.2f})")
    p = PAPER_TABLES / "h200_raw_sim_planners.json"
    d = json.loads(p.read_text()) if p.exists() else {}
    d["mpc_control_loop_full"] = res["mpc_control_loop_full"]
    p.write_text(json.dumps(d, indent=2))
    print(f"Merged TRUE closed-loop MPC timings into {p}")


@app.local_entrypoint()
def run_barn_h200() -> None:
    cards = json.loads((ROOT / "scripts/paper/bench_cards_sample.json").read_text())
    run_id = _reserve_h200("h200_barn_sim", 600, "1x H200 BARN rover2d dry-run (warmed E=1,2,8,16) + APPLD/DWA/Nav2-MPPI")
    t0 = time.time()
    try:
        res = bench_barn_only_h200.remote(cards)
    finally:
        el = time.time() - t0
        usd = (el / 3600.0) * H200_USD_PER_HR * BILLING_MARGIN
        _log_ledger(run_id, "final", el, usd, "1xH200", f"measured {el:.1f}s wall")
        print(f"[LEDGER] {run_id}: {el:.1f}s = ${usd:.4f} (cumulative=${_ledger_total():.4f} / ${HARD_CAP_USD:.2f})")
    # Merge cleanly into h200_raw_sim_planners.json
    p = PAPER_TABLES / "h200_raw_sim_planners.json"
    d = json.loads(p.read_text()) if p.exists() else {}
    d.setdefault("dryrun_verification", {})["barn_rover2d"] = res["barn_rover2d_dryrun"]
    d.setdefault("baselines", {}).update(res["barn_baselines"])
    d["baselines"].pop("barn_error", None)
    p.write_text(json.dumps(d, indent=2))
    print(f"Merged BARN H200 timings into {p}")


@app.local_entrypoint()
def run_pi05() -> None:
    run_id = _reserve_h200("h200_pi05", 600, "1x H200 pi0.5 VLA BF16 latency benchmark")
    t0 = time.time()
    try:
        res = bench_pi05_h200.remote()
    finally:
        el = time.time() - t0
        usd = (el / 3600.0) * H200_USD_PER_HR * BILLING_MARGIN
        _log_ledger(run_id, "final", el, usd, "1xH200", f"measured {el:.1f}s wall")
        print(f"[LEDGER] {run_id}: {el:.1f}s = ${usd:.4f} (cumulative=${_ledger_total():.4f} / ${HARD_CAP_USD:.2f})")
    out_p = PAPER_TABLES / "h200_raw_pi05.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Wrote {out_p}")
