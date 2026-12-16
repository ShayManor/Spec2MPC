"""SFT2 fla check on Modal: loss and step time of Qwen3.8-27B + the SFT1 adapter on a fixed batch, with the Gated
DeltaNet layers on fla kernels (training image) and on transformers' PyTorch reference implementation.

The batch is four fixed SFT2 train rows (ROWS: quadruped, kart, humanoid, arm; 2.3k to 3.6k tokens), tokenized as in training (sft.tokenize_row, prompt
masked). Both passes run in one process on the training image: the reference pass swaps the module-level
torch_chunk_gated_delta_rule back to the undecorated PyTorch function. Loss is computed in eval mode (no dropout);
step time is forward + backward per row in train mode with gradient checkpointing, as in training. Runs through the executor budget guard.

Usage: PYTHONPATH=. ~/.local/bin/uv run --with modal --with pyyaml modal run scripts/v2/sft2_flacheck_modal.py::check \
           --config ~/languagespec-ops/sft2/sft2.yaml
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from spec2mpc.executor.modal_app import ROOT, VOL_DIR, app, log_cost, reserve, train_image, vol

DATA = ROOT / "data" / "v2" / "sft2" / "train_fit.jsonl"
OUT = ROOT / "data" / "v2" / "sft2" / "fla_check.json"
ADAPTER = f"{VOL_DIR}/executor/sft1/final"
ROWS, MAX_TOK = (245, 440, 444, 1279), 4096  # train_fit.jsonl line indices
GPU, TIMEOUT_H = "H100", 1.0


@app.function(image=train_image, gpu=GPU, timeout=int(TIMEOUT_H * 3600), volumes={VOL_DIR: vol})
def fla_check(cfg: dict, recs: list[dict]) -> dict:
    import inspect

    import torch
    import transformers.models.qwen3_5.modeling_qwen3_5 as mq
    from peft import PeftModel

    from spec2mpc.executor.sft import load_backbone, to_sft_row, tokenize_row

    fast = mq.torch_chunk_gated_delta_rule
    ref = inspect.unwrap(fast)  # the undecorated PyTorch reference
    impl, w = None, fast
    while w is not None and impl is None:  # the implementation the decorator bound (fla when importable)
        impl = (inspect.getclosurevars(w).nonlocals if inspect.isfunction(w) else {}).get("implementation")
        w = getattr(w, "__wrapped__", None)
    out: dict = {"fla_impl": f"{getattr(impl, '__module__', '?')}.{getattr(impl, '__name__', '?')}",
                 "ref_impl": f"{ref.__module__}.{ref.__name__}"}
    print(out, flush=True)
    model, proc = load_backbone(cfg)
    model.to("cuda")
    tok = getattr(proc, "tokenizer", proc)
    rows = []
    for r in recs:
        t = tokenize_row(tok, to_sft_row(r, cfg.get("prompt"))["messages"])
        if len(t["input_ids"]) <= MAX_TOK:
            rows.append((r["task_id"], torch.tensor([t["input_ids"]]), torch.tensor([t["labels"]])))
    out["rows"] = [(tid, int(ids.shape[1]), int((lab != -100).sum())) for tid, ids, lab in rows]
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})  # as in training
    model.enable_input_require_grads()
    pm = PeftModel.from_pretrained(model, ADAPTER, is_trainable=True)  # LoRA grads for the step time

    def run(name: str) -> dict:
        losses, times = [], []
        for _, ids, lab in rows:
            ids, lab = ids.cuda(), lab.cuda()
            pm.eval()
            with torch.no_grad():
                losses.append(float(pm(input_ids=ids, labels=lab).loss))
            pm.train()  # gradient checkpointing is active in train mode only
            torch.cuda.synchronize()
            t0 = time.time()
            pm(input_ids=ids, labels=lab).loss.backward()
            torch.cuda.synchronize()
            times.append(time.time() - t0)
            pm.zero_grad(set_to_none=True)
        r = {"loss": losses, "mean_loss": sum(losses) / len(losses), "fwd_bwd_s": times,
             "mean_fwd_bwd_s": sum(times[1:]) / max(len(times) - 1, 1)}  # first row includes kernel compile
        print(name, r, flush=True)
        return r

    out["fla"] = run("fla")
    mq.torch_chunk_gated_delta_rule = ref
    out["torch"] = run("torch")
    d = [abs(a - b) for a, b in zip(out["fla"]["loss"], out["torch"]["loss"])]
    out["max_abs_diff"], out["speedup"] = max(d), out["torch"]["mean_fwd_bwd_s"] / out["fla"]["mean_fwd_bwd_s"]
    return out


@app.local_entrypoint()
def check(config: str) -> None:
    import yaml

    cfg = yaml.safe_load(Path(config).expanduser().read_text())
    mc = cfg["modal"]
    lines = [l for l in DATA.read_text().splitlines() if l.strip()]
    recs = [json.loads(lines[i]) for i in ROWS]
    rate = mc["usd_per_gpu_hour"][GPU] + mc["usd_per_cpu_hour"]
    run = reserve("sft2_flacheck", rate * TIMEOUT_H * mc["margin"], mc["cap_usd"], ROOT / mc["budget_path"],
                  f"1x{GPU} <= {TIMEOUT_H} h")
    t0 = time.time()
    try:
        res = fla_check.remote(cfg, recs)
    finally:
        el = time.time() - t0
        log_cost(run, rate * el / 3600 * mc["margin"], "final", f"measured {el:.0f} s", ROOT / mc["budget_path"])
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
