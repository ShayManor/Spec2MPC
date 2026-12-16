#!/bin/bash
# upload the VLA pipeline's durable state to the HF repo every 2 min (colab_vla.sh restores it on a new VM):
# rollouts once done, norm stats, each finished checkpoint step (params + optimizer state, newest KEEP kept), eval chunks
exec python3 - <<'EOF'
import os, subprocess, time
from huggingface_hub import HfApi
api, R, P = HfApi(), "ShayManor/Spec2MPC", os.environ.get("VLA_RUN", "vla_run")
CK, NORM = "/content/openpi/checkpoints/pi0_kart_lora/run1", "/content/openpi/assets/pi0_kart_lora"
KEEP = int(os.environ.get("KEEP", "2"))


def log(m: str) -> None:
    with open("/content/backup.log", "a") as f:
        f.write(time.strftime("%H:%M:%S ") + m + "\n")


def up(path: str, dest: str) -> None:
    t = time.time()
    if os.path.isdir(path):
        api.upload_folder(folder_path=path, path_in_repo=f"{P}/{dest}", repo_id=R, repo_type="dataset")
    else:
        api.upload_file(path_or_fileobj=path, path_in_repo=f"{P}/{dest}", repo_id=R, repo_type="dataset")
    size = subprocess.run(["du", "-sh", path], capture_output=True, text=True).stdout.split()[0]
    log(f"uploaded {dest} {size} in {time.time() - t:.0f} s")


def remote() -> set:
    return {f[len(P) + 1:] for f in api.list_repo_files(R, repo_type="dataset") if f.startswith(P + "/")}


n_chunks = -1
while True:
    try:
        have = remote()
        if "vla_rec.pt" not in have and "rollouts_done" in open("/content/vla.log").read():
            up("/content/vla_rec.pt", "vla_rec.pt")
        if os.path.isdir(NORM) and not any(f.startswith("norm/") for f in have):
            up(NORM, "norm")
        steps = sorted(int(s) for s in os.listdir(CK) if s.isdigit()) if os.path.isdir(CK) else []
        for s in steps:
            if not any(f.startswith(f"ckpt/{s}/") for f in have):
                up(f"{CK}/{s}", f"ckpt/{s}")
        on_hf = sorted({int(f.split("/")[1]) for f in remote() if f.startswith("ckpt/")})
        for old in on_hf[:-KEEP]:
            api.delete_folder(path_in_repo=f"{P}/ckpt/{old}", repo_id=R, repo_type="dataset")
            log(f"dropped ckpt {old}")
        d = "/content/eval_nav/chunks"
        n = sum(len(fs) for _, _, fs in os.walk(d)) if os.path.isdir(d) else 0
        if n != n_chunks:
            up(d, "eval_nav/chunks")
            n_chunks = n
    except Exception as e:
        log(f"error {e!r}")
    time.sleep(120)
EOF
