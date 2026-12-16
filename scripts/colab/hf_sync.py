"""Mirror a local directory to the private HF Hub repo every PERIOD_S seconds, so a lost Colab runtime loses at most
one period of work. Only the newest numbered subdirectory of an openpi checkpoint dir is uploaded (--latest).

Usage: python hf_sync.py LOCAL_DIR REPO_PATH [PERIOD_S] [--latest] [--once]
"""
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi

REPO = "ShayManor/spec2mpc-baselines"


def sync(api: HfApi, local: Path, remote: str, latest: bool) -> None:
    if latest:
        steps = sorted((d for d in local.glob("*") if d.is_dir() and d.name.isdigit()), key=lambda d: int(d.name))
        if not steps:
            return
        local, remote = steps[-1], f"{remote}/{steps[-1].name}"
    api.upload_folder(repo_id=REPO, folder_path=str(local), path_in_repo=remote, repo_type="model")
    print(f"{time.strftime('%H:%M:%S')} synced {local} -> {remote}", flush=True)


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    local, remote = Path(args[0]), args[1]
    period = float(args[2]) if len(args) > 2 else 1500.0
    api = HfApi()
    api.create_repo(REPO, private=True, exist_ok=True)
    while True:
        try:
            sync(api, local, remote, "--latest" in sys.argv)
        except Exception as e:  # a failed upload retries next period
            print(f"sync failed: {e!r}", flush=True)
        if "--once" in sys.argv:
            break
        time.sleep(period)


if __name__ == "__main__":
    main()
