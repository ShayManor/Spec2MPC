"""SFT3 training: continue the SFT2 LoRA adapter on the SFT3 train rows, with heldout val loss every EVAL_STEPS.

Runs on any 1xH100 host (Colab VM or Modal, see sft3_modal.py) with the SFT training stack (trl, peft, fla).
Rows are built as in SFT2 (sft.to_sft_row with the config prompt, sft.tokenize_row: prompt masked, completion =
program JSON + end of turn, rows over sft.max_length dropped). The adapter starts from --init (SFT2 final) unless
--out holds a checkpoint, which resumes (weights, optimizer, scheduler, data order, val log).
Every EVAL_STEPS optimizer steps (and once before step 1, the SFT2 baseline): completion-token loss on --val, overall
and by family, appended to OUT/val_log.json; then a checkpoint is saved. The lowest val loss adapter is copied to
OUT/best. Training stops early after PATIENCE consecutive val-loss increases, or at --deadline (unix s) at the next
eval. With HF_PUSH_REPO set (private repo), every checkpoint, best/ and val_log.json are uploaded (newest 2
checkpoints kept), and an empty --out first pulls the newest checkpoint from there, so a lost host resumes elsewhere.

  python scripts/v2/sft3_train.py --config CFG --train TRAIN.jsonl --val VAL.jsonl --init SFT2_ADAPTER --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from spec2mpc.executor.sft import (filter_kwargs, last_checkpoint, load_backbone, read_jsonl,  # noqa: E402
                                   time_checkpoint_callback, to_sft_row, tokenize_row)


def hf_api():
    from huggingface_hub import HfApi

    return HfApi()


def hf_pull(repo: str, out: Path) -> None:
    # newest run/checkpoint-N plus best/ and val_log.json into out (only when out has no checkpoint)
    from huggingface_hub import snapshot_download

    a = hf_api()
    try:
        files = a.list_repo_files(repo)
    except Exception as e:  # repo missing: fresh start
        print(f"[sft3] hf pull skipped: {type(e).__name__}", flush=True)
        return
    names = sorted({f.split("/")[1] for f in files if f.startswith("run/checkpoint-")}, key=lambda n: int(n.split("-")[1]))
    if not names:
        return
    pats = [f"run/{names[-1]}/*", "run/best/*", "run/val_log.json"]
    tmp = out / "_pull"
    snapshot_download(repo, allow_patterns=pats, local_dir=str(tmp))
    for p in (tmp / "run").iterdir():
        shutil.move(str(p), str(out / p.name))
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"[sft3] pulled {names[-1]} from HF", flush=True)


class Pusher:
    """Uploads in a background thread, one upload at a time; wait() before exit."""

    def __init__(self, repo: str | None) -> None:
        self.repo, self.t = repo, None

    def push(self, out: Path, ckpt: str | None) -> None:
        if not self.repo:
            return
        self.wait()
        stage = out / "_push"
        shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir()
        if ckpt:
            shutil.copytree(out / ckpt, stage / ckpt)
        for n in ("best",):
            if (out / n).is_dir():
                shutil.copytree(out / n, stage / n)
        if (out / "val_log.json").exists():
            shutil.copy(out / "val_log.json", stage / "val_log.json")

        def run() -> None:
            try:
                a = hf_api()
                a.upload_folder(folder_path=str(stage), path_in_repo="run", repo_id=self.repo,
                                commit_message=f"sft3 {ckpt or 'log'}")
                names = sorted({f.split("/")[1] for f in a.list_repo_files(self.repo)
                                if f.startswith("run/checkpoint-")}, key=lambda n: int(n.split("-")[1]))
                for old in names[:-2]:
                    a.delete_folder(path_in_repo=f"run/{old}", repo_id=self.repo)
                print(f"[sft3] pushed {ckpt} to HF", flush=True)
            except Exception as e:
                print(f"[sft3] HF push failed: {e!r}", flush=True)

        self.t = threading.Thread(target=run, daemon=False)
        self.t.start()

    def wait(self) -> None:
        if self.t is not None:
            self.t.join()


def val_loss(model, rows: list[tuple]) -> dict:
    import torch

    was = model.training
    model.eval()
    tot, ntok, per = 0.0, 0, {}
    with torch.no_grad():
        for tid, fam, ids, lab in rows:
            ids, lab = ids.to(model.device), lab.to(model.device)
            loss = float(model(input_ids=ids, labels=lab).loss)  # mean over this row's completion tokens
            n = int((lab[:, 1:] != -100).sum())
            tot, ntok = tot + loss * n, ntok + n
            f = per.setdefault(fam, [0.0, 0])
            f[0], f[1] = f[0] + loss * n, f[1] + n
    torch.cuda.empty_cache()  # eval activations fragment the cache the training step needs
    if was:
        model.train()
    return {"loss": tot / max(ntok, 1), "tokens": ntok,
            "by_family": {k: v[0] / max(v[1], 1) for k, v in sorted(per.items())}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=-1)  # smoke
    ap.add_argument("--deadline", type=float, default=0.0)
    a = ap.parse_args()

    import torch
    import yaml
    from datasets import Dataset
    from peft import PeftModel
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    cfg = yaml.safe_load(Path(a.config).read_text())
    sc = cfg["sft"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    repo = os.environ.get("HF_PUSH_REPO") or None
    if repo and last_checkpoint(out) is None:
        hf_pull(repo, out)
    resume = last_checkpoint(out)
    print(f"[sft3] resume from {resume}", flush=True)

    model, proc = load_backbone(cfg)
    tok = getattr(proc, "tokenizer", proc)
    t0 = time.time()
    rows = [tokenize_row(tok, to_sft_row(r, cfg.get("prompt"))["messages"]) for r in read_jsonl(a.train)]
    n = len(rows)
    rows = [r for r in rows if len(r["input_ids"]) <= sc["max_length"]]
    vrows = []
    for r in read_jsonl(a.val):
        t = tokenize_row(tok, to_sft_row(r, cfg.get("prompt"))["messages"])
        if len(t["input_ids"]) <= sc["max_length"]:
            vrows.append((r["task_id"], r["family"], torch.tensor([t["input_ids"]]), torch.tensor([t["labels"]])))
    print(f"[sft3] {len(rows)}/{n} train rows, {len(vrows)} val rows within {sc['max_length']} "
          f"({time.time() - t0:.0f} s)", flush=True)

    model.enable_input_require_grads()
    model = PeftModel.from_pretrained(model, a.init, is_trainable=True)  # resume overwrites these weights
    model.print_trainable_parameters()
    model.to("cuda")

    log_path = out / "val_log.json"
    vlog = json.loads(log_path.read_text()) if log_path.exists() else {"evals": [], "train": []}
    if resume:  # a log written after the checkpoint (host lost before the next save): keep what the checkpoint saw
        cs = int(Path(resume).name.split("-")[1])
        vlog["evals"] = [e for e in vlog["evals"] if e["step"] <= cs]
        vlog["train"] = [e for e in vlog["train"] if e["step"] <= cs]
    pusher = Pusher(repo)
    every, patience = int(sc["eval_steps"]), int(sc["patience"])

    def do_eval(step: int) -> bool:
        t = time.time()
        r = val_loss(model, vrows)
        r.update({"step": step, "wall_s": time.time() - t, "ts": time.time()})
        vlog["evals"].append(r)
        best = min(vlog["evals"], key=lambda e: e["loss"])
        if best is r:
            shutil.rmtree(out / "best", ignore_errors=True)
            model.save_pretrained(str(out / "best"))
            (out / "best" / "step.txt").write_text(str(step))
        vlog["best_step"] = best["step"]
        ev = vlog["evals"]
        stop = len(ev) > patience and all(ev[-i]["loss"] > ev[-i - 1]["loss"] for i in range(1, patience + 1))
        log_path.write_text(json.dumps(vlog, indent=1))
        print(f"[sft3] val step {step} loss {r['loss']:.4f} {json.dumps({k: round(v, 4) for k, v in r['by_family'].items()})} "
              f"best {best['step']} ({r['wall_s']:.0f} s){' EARLY STOP' if stop else ''}", flush=True)
        return stop

    class ValCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            if logs and "loss" in logs:
                vlog["train"].append({"step": state.global_step, "loss": logs["loss"],
                                      "lr": logs.get("learning_rate")})

        def on_step_end(self, args, state, control, **kw):
            s = state.global_step
            late = bool(a.deadline) and time.time() > a.deadline
            if (s % every == 0 or late) and not any(e["step"] == s for e in vlog["evals"]):
                if do_eval(s):
                    control.should_training_stop = True
                if late:
                    print("[sft3] deadline reached", flush=True)
                    control.should_training_stop = True
                control.should_save = True
            return control

        def on_save(self, args, state, control, **kw):
            pusher.push(out, f"checkpoint-{state.global_step}")
            return control

    if not any(e["step"] == 0 for e in vlog["evals"]):  # SFT2 baseline on the same val rows
        do_eval(0)
        pusher.push(out, None)
    if vlog.get("stopped") in ("early", "done"):
        print("[sft3] already stopped early", flush=True)
        return
    args = SFTConfig(**filter_kwargs(SFTConfig, dict(
        output_dir=str(out), num_train_epochs=sc["epochs"], max_steps=a.max_steps, learning_rate=sc["lr"],
        lr_scheduler_type="cosine", warmup_steps=sc["warmup_steps"],
        per_device_train_batch_size=sc["batch_size"], gradient_accumulation_steps=sc["grad_accum"],
        max_length=sc["max_length"], bf16=sc.get("bf16", True), gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=10,
        save_strategy="steps", save_steps=10**9, save_total_limit=2, report_to="none",
        assistant_only_loss=False, completion_only_loss=True, seed=sc.get("seed", 0))))
    trainer = SFTTrainer(model=model, args=args, train_dataset=Dataset.from_list(rows), processing_class=proc,
                         callbacks=[ValCallback()] + ([time_checkpoint_callback(sc["checkpoint_minutes"])]
                                                      if sc.get("time_checkpoints") else []))
    trainer.train(resume_from_checkpoint=resume)
    ev = vlog["evals"]
    if len(ev) > patience and all(ev[-i]["loss"] > ev[-i - 1]["loss"] for i in range(1, patience + 1)):
        vlog["stopped"] = "early"
    elif a.deadline and time.time() > a.deadline:
        vlog["stopped"] = "deadline"
    else:
        vlog["stopped"] = "done"
    s = trainer.state.global_step
    if not any(e["step"] == s for e in ev):
        do_eval(s)
    log_path.write_text(json.dumps(vlog, indent=1))
    trainer.save_model(str(out / "final"))
    pusher.push(out, None)
    pusher.wait()
    print(f"[sft3] done step {s} best {vlog['best_step']} stopped {vlog['stopped']}", flush=True)


if __name__ == "__main__":
    main()
