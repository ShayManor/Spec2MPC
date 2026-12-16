"""SFT warmup training from an existing LoRA adapter (--init-adapter) or fresh LoRA for VLC-v6.

Extends vlcv5_sft_train.py cleanly with:
  - --init-adapter PATH : initialize trainable LoRA from sft5/final via PeftModel.from_pretrained(..., is_trainable=True)
  - --promote-mode last|best : 'last' (default for short SFT warmup) or 'best' (lowest val loss)
Supports multi-node DDP on Scholar GB10s (spark-batch / spark-interactive) with gpu_via_ram=True.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from spec2mpc.executor.sft import (  # noqa: E402
    filter_kwargs,
    last_checkpoint,
    load_backbone,
    read_jsonl,
    to_sft_row,
    tokenize_row,
)


def is_main() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def dir_sha256(d: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(d.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(d)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def val_loss(model, rows: list[tuple]) -> dict:
    import torch
    import torch.nn.functional as F

    if not rows:
        return {"loss": 0.0, "tokens": 0, "by_family": {}}
    was = model.training
    model.eval()
    tot, ntok, per = 0.0, 0, {}
    dev = next(model.parameters()).device
    with torch.no_grad():
        for _tid, fam, ids, lab in rows:
            ids, lab = ids.to(dev), lab.to(dev)
            valid = lab != -100
            first_pos = int(valid.nonzero(as_tuple=False)[:, 1].min().item()) if valid.any() else 0
            keep = max(2, lab.shape[1] - max(0, first_pos - 1))
            logits = model(input_ids=ids, logits_to_keep=keep, use_cache=False).logits[:, :-1, :].contiguous()
            shift_lab = lab[:, -keep + 1 :].contiguous()
            loss = float(F.cross_entropy(logits.view(-1, logits.size(-1)), shift_lab.view(-1), ignore_index=-100))
            n = int((shift_lab != -100).sum())
            tot += loss * n
            ntok += n
            f = per.setdefault(fam, [0.0, 0])
            f[0] += loss * n
            f[1] += n
    torch.cuda.empty_cache()
    if was:
        model.train()
    return {
        "loss": tot / max(ntok, 1),
        "tokens": ntok,
        "by_family": {k: round(v[0] / max(v[1], 1), 4) for k, v in sorted(per.items())},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init-adapter", default="")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--promote-mode", choices=["last", "best"], default="last")
    a = ap.parse_args()

    import torch
    import yaml
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    cfg = yaml.safe_load(Path(a.config).read_text())
    sc = cfg["sft"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    resume = last_checkpoint(out)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    if is_main():
        print(
            f"[sft6_warm] world_size={world_size} resume={resume} init_adapter={a.init_adapter or 'fresh'} "
            f"promote={a.promote_mode} out={out}",
            flush=True,
        )

    model, proc = load_backbone(cfg)
    tok = getattr(proc, "tokenizer", proc)
    t0 = time.time()

    raw_train = read_jsonl(a.train)
    upsample_cfg = sc.get("upsample_origins") or {}
    expanded = []
    for r in raw_train:
        mult = int(upsample_cfg.get(r.get("origin", ""), upsample_cfg.get(r.get("family", ""), 1)))
        for _ in range(max(1, mult)):
            expanded.append(r)
    rows = [tokenize_row(tok, to_sft_row(r, cfg.get("prompt"))["messages"]) for r in expanded]
    n_raw = len(rows)
    rows = [r for r in rows if len(r["input_ids"]) <= sc["max_length"]]

    vrows = []
    if is_main() and a.val and Path(a.val).exists():
        for r in read_jsonl(a.val):
            t = tokenize_row(tok, to_sft_row(r, cfg.get("prompt"))["messages"])
            if len(t["input_ids"]) <= sc["max_length"]:
                vrows.append((r["task_id"], r["family"], torch.tensor([t["input_ids"]]), torch.tensor([t["labels"]])))
        print(
            f"[sft6_warm] tokenized {len(rows)}/{n_raw} train, {len(vrows)} val within {sc['max_length']} "
            f"({time.time() - t0:.1f}s)",
            flush=True,
        )

    model.enable_input_require_grads()
    if a.init_adapter:
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
    else:
        lc = cfg["lora"]
        lcfg = LoraConfig(
            r=lc["r"],
            lora_alpha=lc["alpha"],
            lora_dropout=lc["dropout"],
            target_modules=lc["target_modules"],
            exclude_modules=r".*visual.*",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lcfg)

    assert any(p.requires_grad for p in model.parameters()), "No trainable parameters!"
    if is_main():
        model.print_trainable_parameters()

    log_path = out / "val_log.json"
    vlog = json.loads(log_path.read_text()) if (is_main() and log_path.exists()) else {"evals": [], "train": []}
    if is_main() and resume:
        cs = int(Path(resume).name.split("-")[1])
        vlog["evals"] = [e for e in vlog["evals"] if e["step"] <= cs]
        vlog["train"] = [e for e in vlog["train"] if e["step"] <= cs]

    every = int(sc.get("eval_steps", 10))
    patience = int(sc.get("patience", 10))

    def do_eval(m, step: int) -> bool:
        if not is_main() or not vrows:
            return False
        unwrapped = m.module if hasattr(m, "module") else m
        t = time.time()
        r = val_loss(unwrapped, vrows)
        r.update({"step": step, "wall_s": round(time.time() - t, 1), "ts": time.time()})
        vlog["evals"].append(r)
        best = min(vlog["evals"], key=lambda e: e["loss"])
        if best is r:
            shutil.rmtree(out / "best", ignore_errors=True)
            unwrapped.save_pretrained(str(out / "best"))
            (out / "best" / "step.txt").write_text(str(step))
        vlog["best_step"] = best["step"]
        vlog["best_loss"] = best["loss"]
        ev = vlog["evals"]
        stop = len(ev) > patience and all(ev[-i]["loss"] > ev[-i - 1]["loss"] for i in range(1, patience + 1))
        log_path.write_text(json.dumps(vlog, indent=2))
        print(
            f"[sft6_warm] val step {step} loss={r['loss']:.4f} {json.dumps(r['by_family'])} "
            f"best={best['step']}({best['loss']:.4f}) ({r['wall_s']}s)",
            flush=True,
        )
        return stop

    class ValCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            if is_main() and logs and "loss" in logs:
                vlog["train"].append({
                    "step": state.global_step,
                    "loss": round(float(logs["loss"]), 4),
                    "lr": logs.get("learning_rate"),
                })

        def on_step_end(self, args, state, control, model=None, **kw):
            s = state.global_step
            if s > 0 and s % every == 0:
                if torch.distributed.is_initialized():
                    torch.distributed.barrier()
                if is_main() and not any(e["step"] == s for e in vlog["evals"]):
                    do_eval(model, s)
                if torch.distributed.is_initialized():
                    torch.distributed.barrier()
                control.should_save = True
            return control

    if is_main() and vrows and not any(e["step"] == 0 for e in vlog["evals"]):
        model.to(f"cuda:{local_rank}")
        do_eval(model, 0)
    if torch.distributed.is_initialized():
        torch.distributed.barrier()

    gbs = int(sc.get("global_batch_size", 16))
    per_dev = int(sc["batch_size"])
    grad_accum = max(1, gbs // max(1, per_dev * world_size))
    max_steps = a.max_steps if a.max_steps > 0 else int(sc.get("max_steps", -1))
    if is_main():
        print(f"[sft6_warm] global_batch={gbs}, world_size={world_size}, per_dev={per_dev}, grad_accum={grad_accum}, max_steps={max_steps}", flush=True)

    args = SFTConfig(**filter_kwargs(SFTConfig, dict(
        output_dir=str(out),
        num_train_epochs=sc["epochs"],
        max_steps=max_steps,
        learning_rate=sc["lr"],
        lr_scheduler_type="cosine",
        warmup_ratio=sc.get("warmup_ratio", 0.1),
        weight_decay=sc.get("weight_decay", 0.01),
        max_grad_norm=1.0,
        per_device_train_batch_size=per_dev,
        gradient_accumulation_steps=grad_accum,
        max_length=sc["max_length"],
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        logging_steps=2,
        save_strategy="steps",
        save_steps=10**9,
        save_total_limit=2,
        report_to="none",
        assistant_only_loss=False,
        completion_only_loss=True,
        seed=sc.get("seed", 202606),
    )))

    class CompletionOnlySFTTrainer(SFTTrainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            import torch.nn.functional as F

            labels = inputs["labels"]
            valid = labels != -100
            first_pos = int(valid.nonzero(as_tuple=False)[:, 1].min().item()) if valid.any() else 0
            keep = max(2, labels.shape[1] - max(0, first_pos - 1))
            fwd_inputs = {k: v for k, v in inputs.items() if k != "labels"}
            outputs = model(**fwd_inputs, logits_to_keep=keep, use_cache=False)
            logits = outputs.logits[:, :-1, :].contiguous()
            shift_labels = labels[:, -keep + 1 :].contiguous()
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            return (loss, outputs) if return_outputs else loss

    trainer = CompletionOnlySFTTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(rows),
        processing_class=proc,
        callbacks=[ValCallback()],
    )
    trainer.train(resume_from_checkpoint=resume)

    if torch.distributed.is_initialized():
        torch.distributed.barrier()

    if is_main():
        s = trainer.state.global_step
        if vrows and not any(e["step"] == s for e in vlog["evals"]):
            do_eval(trainer.model, s)
        trainer.save_model(str(out / "last"))
        final_dir = out / "final"
        shutil.rmtree(final_dir, ignore_errors=True)
        src_dir = (out / "best") if (a.promote_mode == "best" and (out / "best").is_dir()) else (out / "last")
        shutil.copytree(src_dir, final_dir)
        sha = dir_sha256(final_dir)
        (final_dir / "adapter_sha256.txt").write_text(sha + "\n")
        vlog["final_adapter_sha256"] = sha
        vlog["final_step"] = s
        vlog["promoted_from"] = src_dir.name
        vlog["init_adapter"] = a.init_adapter
        log_path.write_text(json.dumps(vlog, indent=2))
        print(f"[sft6_warm DONE] step={s} promoted={src_dir.name} adapter_sha256={sha}", flush=True)


if __name__ == "__main__":
    main()
