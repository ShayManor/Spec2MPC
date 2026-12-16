"""Fresh SFT5 LoRA training directly from base Qwen/Qwen3.8-27B (zero SFT4 initialization!).

Supports single-GPU (Scholar GB10 / A40 / Gilbreth A100) AND multi-GPU/multi-node DDP (torchrun).
Tracks completion-token val loss on val_clean.jsonl (overall + per-family) every eval_steps,
saves the lowest val-loss adapter to out/best, mirrors out/best -> out/final, and logs adapter_sha256.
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
    lora_config,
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

    was = model.training
    model.eval()
    tot, ntok, per = 0.0, 0, {}
    dev = next(model.parameters()).device
    with torch.no_grad():
        for tid, fam, ids, lab in rows:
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
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=-1)
    a = ap.parse_args()

    import torch
    import yaml
    from datasets import Dataset
    from peft import get_peft_model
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
        print(f"[sft5] world_size={world_size} resume={resume} out={out}", flush=True)

    model, proc = load_backbone(cfg)
    tok = getattr(proc, "tokenizer", proc)
    t0 = time.time()

    raw_train = read_jsonl(a.train)
    # Optional gentle rare-domain balancing (keeps train.jsonl 100% deduplicated while balancing gradient mix)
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
    if is_main():
        for r in read_jsonl(a.val):
            t = tokenize_row(tok, to_sft_row(r, cfg.get("prompt"))["messages"])
            if len(t["input_ids"]) <= sc["max_length"]:
                vrows.append((r["task_id"], r["family"], torch.tensor([t["input_ids"]]), torch.tensor([t["labels"]])))
        print(f"[sft5] tokenized {len(rows)}/{n_raw} train, {len(vrows)} val within {sc['max_length']} ({time.time()-t0:.1f}s)", flush=True)

    # Fresh LoRA directly from base Qwen/Qwen3.8-27B (NEVER initialized from SFT4!)
    # Exclude unused vision-encoder layers so text-only DDP needs zero find_unused_parameters overhead
    from peft import LoraConfig
    lc = cfg["lora"]
    lcfg = LoraConfig(
        r=lc["r"],
        lora_alpha=lc["alpha"],
        lora_dropout=lc["dropout"],
        target_modules=lc["target_modules"],
        exclude_modules=r".*visual.*",
        task_type="CAUSAL_LM",
    )
    model.enable_input_require_grads()
    model = get_peft_model(model, lcfg)
    if is_main():
        model.print_trainable_parameters()

    log_path = out / "val_log.json"
    vlog = json.loads(log_path.read_text()) if (is_main() and log_path.exists()) else {"evals": [], "train": []}
    if is_main() and resume:
        cs = int(Path(resume).name.split("-")[1])
        vlog["evals"] = [e for e in vlog["evals"] if e["step"] <= cs]
        vlog["train"] = [e for e in vlog["train"] if e["step"] <= cs]

    every = int(sc.get("eval_steps", 50))
    patience = int(sc.get("patience", 4))

    def do_eval(m, step: int) -> bool:
        if not is_main():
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
            f"[sft5] val step {step} loss={r['loss']:.4f} {json.dumps(r['by_family'])} "
            f"best={best['step']}({best['loss']:.4f}) ({r['wall_s']}s){' EARLY_STOP' if stop else ''}",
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
                stop_flag = False
                if is_main() and not any(e["step"] == s for e in vlog["evals"]):
                    stop_flag = do_eval(model, s)
                if torch.distributed.is_initialized():
                    t_stop = torch.tensor([1 if stop_flag else 0], device=f"cuda:{local_rank}")
                    torch.distributed.broadcast(t_stop, src=0)
                    stop_flag = bool(t_stop.item())
                if stop_flag:
                    control.should_training_stop = True
                control.should_save = True
            return control

    if is_main() and not any(e["step"] == 0 for e in vlog["evals"]):
        model.to(f"cuda:{local_rank}")
        do_eval(model, 0)
    if torch.distributed.is_initialized():
        torch.distributed.barrier()

    # Adjust grad_accum by world_size so global batch size stays constant (e.g. 16)
    gbs = int(sc.get("global_batch_size", sc["batch_size"] * sc["grad_accum"]))
    per_dev = int(sc["batch_size"])
    grad_accum = max(1, gbs // max(1, per_dev * world_size))
    if is_main():
        print(f"[sft5] global_batch={gbs}, world_size={world_size}, per_dev={per_dev}, grad_accum={grad_accum}", flush=True)

    args = SFTConfig(**filter_kwargs(SFTConfig, dict(
        output_dir=str(out),
        num_train_epochs=sc["epochs"],
        max_steps=a.max_steps,
        learning_rate=sc["lr"],
        lr_scheduler_type="cosine",
        warmup_ratio=sc.get("warmup_ratio", 0.05),
        weight_decay=sc.get("weight_decay", 0.01),
        max_grad_norm=1.0,
        per_device_train_batch_size=per_dev,
        gradient_accumulation_steps=grad_accum,
        max_length=sc["max_length"],
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        logging_steps=5,
        save_strategy="steps",
        save_steps=10**9,
        save_total_limit=2,
        report_to="none",
        assistant_only_loss=False,
        completion_only_loss=True,
        seed=sc.get("seed", 0),
    )))

    class CompletionOnlySFTTrainer(SFTTrainer):
        """Slices lm_head strictly to completion tokens (labels != -100), cutting >20 GiB VRAM on 8.5k-tok BARN rows."""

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
        if not any(e["step"] == s for e in vlog["evals"]):
            do_eval(trainer.model, s)
        # Save last checkpoint AND promote lowest-val-loss best/ -> final/
        trainer.save_model(str(out / "last"))
        final_dir = out / "final"
        shutil.rmtree(final_dir, ignore_errors=True)
        if (out / "best").is_dir():
            shutil.copytree(out / "best", final_dir)
        else:
            shutil.copytree(out / "last", final_dir)
        sha = dir_sha256(final_dir)
        (final_dir / "adapter_sha256.txt").write_text(sha + "\n")
        vlog["final_adapter_sha256"] = sha
        vlog["final_step"] = s
        log_path.write_text(json.dumps(vlog, indent=2))
        print(f"[sft5 DONE] step={s} best_step={vlog.get('best_step')} best_loss={vlog.get('best_loss'):.4f} adapter_sha256={sha}", flush=True)


if __name__ == "__main__":
    main()
