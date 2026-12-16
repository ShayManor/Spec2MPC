"""SFT1 driver on a GPU VM (Colab H100): spec2mpc.executor.sft.main with checkpoints mirrored to a private HF repo.

  HF_TOKEN=... python scripts/v2/sft1_run.py --data train.jsonl --out /content/sft1 --prefix run [--limit 64]
      [--grad-accum 16] [--epochs 2] [--ckpt-min 30]

Resume: when --out holds no checkpoint, the newest <prefix>/checkpoint-* in the repo is downloaded first, so a fresh
VM continues where the last one stopped. Every save uploads the new checkpoint (background thread) and progress.json
(trainer log history); remote checkpoints older than the newest two are deleted. The final adapter goes to
<prefix>/final. The repo is private: the data includes non-commercial sources (locomujoco, scenarionet).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", required=True)  # run | smoke
    ap.add_argument("--repo", default="ShayManor/languagespec-sft1")
    ap.add_argument("--config", default="configs/v2/executor.yaml")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=0)
    ap.add_argument("--ckpt-min", type=float, default=0)
    a = ap.parse_args()

    import yaml
    from huggingface_hub import HfApi, snapshot_download

    from spec2mpc.executor import sft

    api, out = HfApi(token=os.environ["HF_TOKEN"]), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(a.data)
    if a.limit:
        data = out / f"data_{a.limit}.jsonl"
        sft.write_jsonl(sft.read_jsonl(a.data)[: a.limit], data)

    def remote_ckpts() -> list[str]:
        fs = api.list_repo_files(a.repo)
        names = {f.split("/")[1] for f in fs if f.startswith(f"{a.prefix}/checkpoint-") and f.count("/") >= 2}
        return sorted(names, key=lambda n: int(n.split("-")[1]))

    if sft.last_checkpoint(out) is None and remote_ckpts():
        last = remote_ckpts()[-1]
        snapshot_download(a.repo, allow_patterns=[f"{a.prefix}/{last}/*"], local_dir=str(out / "_dl"),
                          token=os.environ["HF_TOKEN"])
        (out / "_dl" / a.prefix / last).rename(out / last)
        print(f"[sft1] resumed from {a.repo}/{a.prefix}/{last}", flush=True)

    cfg = yaml.safe_load((ROOT / a.config).read_text())
    cfg["sft"].update(data=str(data), output_dir=str(out))
    if a.grad_accum:
        cfg["sft"]["grad_accum"] = a.grad_accum
    if a.epochs:
        cfg["sft"]["epochs"] = a.epochs
    if a.ckpt_min:
        cfg["sft"]["checkpoint_minutes"] = a.ckpt_min

    lock = threading.Lock()

    def push(path: Path, dest: str) -> None:
        with lock:  # one upload at a time, in save order
            api.upload_folder(folder_path=str(path), path_in_repo=dest, repo_id=a.repo,
                              commit_message=f"sft1 {dest}")
            st = path / "trainer_state.json"
            if st.exists():
                api.upload_file(path_or_fileobj=str(st), path_in_repo=f"{a.prefix}/progress.json", repo_id=a.repo)
            for old in remote_ckpts()[:-2]:
                api.delete_folder(path_in_repo=f"{a.prefix}/{old}", repo_id=a.repo)
            print(f"[sft1] uploaded {dest}", flush=True)

    def on_save() -> None:
        ck = sft.last_checkpoint(out)
        if ck:
            threading.Thread(target=push, args=(Path(ck), f"{a.prefix}/{Path(ck).name}"), daemon=False).start()

    final = sft.main(cfg, on_save=on_save)
    push(Path(final), f"{a.prefix}/final")
    print(f"[sft1] done {final}", flush=True)


if __name__ == "__main__":
    main()
