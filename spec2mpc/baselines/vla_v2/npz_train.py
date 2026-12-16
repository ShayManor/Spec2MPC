"""VLA3: pi0.5 LoRA fine-tune straight from closed_loop.py demos (no LeRobot conversion), with a done flag.

Each sample is one demo frame: image, per-embodiment z-scored state (dataset.normalize_state), the next HORIZON
z-scored actions (repeating the last frame past the episode end) with the done flag in action dim DONE_DIM, and the
prompt (dataset.prompt_text). openpi's quantile normalization runs on top with stats fitted to these padded arrays
(the done dim maps 0/1 to -1/1). The model, LoRA and optimizer are modal_train.train_config.

Run in the openpi venv (cwd = the openpi checkout, PYTHONPATH includes the Spec2MPC repo):
  python npz_train.py stats DEMO_DIR OUT_DIR             norm.json (per embodiment) + openpi norm_stats.json
  python npz_train.py train DEMO_DIR OUT_DIR STEPS        LoRA fine-tune; resumes from OUT_DIR/checkpoints
  python npz_train.py serve OUT_DIR STEP [PORT]           policy over HTTP (executor.RemotePolicy); STEP base = untuned
Env: VLA_INIT (base params), BATCH (32), WORKERS (8), SAVE_EVERY (modal_train.SAVE_EVERY).
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys
from pathlib import Path

import numpy as np

from spec2mpc.baselines.vla_v2.dataset import (ACTION_DIM, HORIZON, STATE_DIM, compute_stats, episodes,
                                               normalize_actions, normalize_state)

DONE_DIM = ACTION_DIM - 1
ASSET_ID = "vla3_npz"


class NpzChunks:
    # torch-style map dataset over every frame of every kept demo episode
    def __init__(self, demo_dir: str | Path, stats: dict):
        self.eps, starts = [], [0]
        for m, npz in episodes(demo_dir):
            z = np.load(npz)
            emb = m["embodiment"]
            a = normalize_actions(stats, emb, z["actions"])  # [T, ACTION_DIM]
            a[:, DONE_DIM] = z["done"].astype(np.float32)
            self.eps.append({"img": str(npz).replace(".npz", ".img.npy"), "prompt": m["prompt"],
                             "state": normalize_state(stats, emb, z["state"]), "actions": a})
            starts.append(starts[-1] + len(a))
        self.starts = np.asarray(starts)

    def __len__(self) -> int:
        return int(self.starts[-1])

    def locate(self, i: int) -> tuple[dict, int]:
        e = int(np.searchsorted(self.starts, i, side="right") - 1)
        return self.eps[e], int(i - self.starts[e])

    def __getitem__(self, i) -> dict:
        ep, t = self.locate(int(i))
        n = len(ep["actions"])
        idx = np.minimum(np.arange(t, t + HORIZON), n - 1)
        img = np.load(ep["img"], mmap_mode="r")[t]
        return {"image": np.ascontiguousarray(img), "state": ep["state"][t], "actions": ep["actions"][idx],
                "prompt": ep["prompt"]}


def norm_stats(ds: NpzChunks) -> dict:
    # openpi NormStats fields of the padded state and action arrays; constant (padding) dims get q01 = q99
    st = np.concatenate([e["state"] for e in ds.eps]).astype(np.float64)
    ac = np.concatenate([e["actions"] for e in ds.eps]).astype(np.float64)

    def f(x):
        return {"mean": x.mean(0).tolist(), "std": x.std(0).tolist(), "q01": np.quantile(x, 0.01, axis=0).tolist(),
                "q99": np.quantile(x, 0.99, axis=0).tolist()}
    s, a = f(st), f(ac)
    a["q01"][DONE_DIM], a["q99"][DONE_DIM] = 0.0, 1.0
    assert st.shape[1] == STATE_DIM and ac.shape[1] == ACTION_DIM
    return {"norm_stats": {"state": s, "actions": a}}


def cmd_stats(demo: str, out: str) -> None:
    o = Path(out)
    (o / "assets" / ASSET_ID).mkdir(parents=True, exist_ok=True)
    stats = compute_stats(demo)  # also <demo>/norm.json
    (o / "norm.json").write_text(json.dumps(stats, indent=1))
    ds = NpzChunks(demo, stats)
    (o / "assets" / ASSET_ID / "norm_stats.json").write_text(json.dumps(norm_stats(ds), indent=1))
    print(len(ds.eps), "episodes", len(ds), "frames", sorted(stats), flush=True)


def config(out: str, steps: int, resume: bool):
    import openpi.training.config as _config
    from spec2mpc.baselines.vla_v2 import modal_train as MT
    o = Path(out)
    base = MT.train_config(steps, resume)
    data = MT.V2DataConfig(repo_id=ASSET_ID, base_config=_config.DataConfig(prompt_from_task=False),
                           assets=_config.AssetsConfig(assets_dir=str(o / "assets"), asset_id=ASSET_ID))
    return dataclasses.replace(base, exp_name="vla3", data=data, assets_base_dir=str(o / "assets_cfg"),
                               checkpoint_base_dir=str(o / "checkpoints"),
                               num_workers=int(os.environ.get("WORKERS", "8")),
                               save_interval=int(os.environ.get("SAVE_EVERY", MT.SAVE_EVERY)),
                               keep_period=int(os.environ.get("SAVE_EVERY", MT.SAVE_EVERY)))


def cmd_train(demo: str, out: str, steps: int) -> None:
    import openpi.training.data_loader as DL
    stats = json.loads((Path(out) / "norm.json").read_text())
    ds = NpzChunks(demo, stats)
    DL.create_torch_dataset = lambda *a, **k: ds  # the demos, already chunked and prompted
    ck = Path(out) / "checkpoints" / "pi05_vla_v2" / "vla3"
    resume = ck.is_dir() and any(p.name.isdigit() for p in ck.iterdir())
    sys.path.insert(0, str(Path.cwd() / "scripts"))
    import train  # openpi scripts/train.py
    print(f"train {len(ds)} frames, {len(ds.eps)} episodes, steps {steps}, resume {resume}", flush=True)
    train.main(config(out, steps, resume))


def cmd_serve(out: str, step: str, port: int = 8765) -> None:
    from openpi.policies import policy_config
    from spec2mpc.baselines.vla_v2 import modal_train as MT
    cfg, norm = config(out, 1, True), None
    if step == "base":  # untuned pi0.5: base weights without LoRA, same transforms and norm stats as the fine-tune
        from openpi.training import checkpoints as _ck
        cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, paligemma_variant="gemma_2b",
                                                                 action_expert_variant="gemma_300m"))
        ck, norm = Path(os.environ["VLA_INIT"]).parent, _ck.load_norm_stats(Path(out) / "assets", ASSET_ID)
    else:
        ck = Path(out) / "checkpoints" / "pi05_vla_v2" / "vla3" / step
    pol = policy_config.create_trained_policy(cfg, str(ck), norm_stats=norm)
    srv = MT.policy_server(pol, port)
    print(f"serving {ck} on :{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "stats":
        cmd_stats(a[1], a[2])
    elif a[0] == "train":
        cmd_train(a[1], a[2], int(a[3]))
    elif a[0] == "serve":
        cmd_serve(a[1], a[2], *(int(x) for x in a[3:4]))
