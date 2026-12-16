"""SFT2 val loss on Modal: completion token loss of Qwen3.8-27B + each SFT2 adapter on the val oracle programs.

Val rows are built like the SFT2 train rows (sft.to_sft_row with the SFT2 prompt, sft.tokenize_row: prompt masked,
only the program and end-of-turn tokens in the loss) from the SFT1 val records data/v2/sft1/val_sft.jsonl (same 40
cards), and only rows within sft.max_length tokens count, as in training. Adapters are read from the Modal volume.
Runs on the training image (fla) through the budget guard.

Usage: PYTHONPATH=. ~/.local/bin/uv run --with modal --with pyyaml modal run scripts/v2/sft2_valloss_modal.py::valloss \
           --config ~/languagespec-ops/sft2/sft2.yaml --adapters /vol/executor/sft2/checkpoint-50,/vol/executor/sft2/final
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from spec2mpc.executor.modal_app import ROOT, VOL_DIR, app, log_cost, reserve, train_image, vol

VAL = ROOT / "data" / "v2" / "sft1" / "val_sft.jsonl"
OUT = ROOT / "data" / "v2" / "sft2" / "val_loss.json"
GPU, TIMEOUT_H = "H100", 1.0


@app.function(image=train_image, gpu=GPU, timeout=int(TIMEOUT_H * 3600), volumes={VOL_DIR: vol})
def val_loss(cfg: dict, recs: list[dict], adapters: list[str]) -> dict:
    import torch
    from peft import PeftModel

    from spec2mpc.executor.sft import load_backbone, to_sft_row, tokenize_row

    vol.reload()
    model, proc = load_backbone(cfg)
    model.to("cuda").eval()
    tok = getattr(proc, "tokenizer", proc)
    rows = []
    for r in recs:
        t = tokenize_row(tok, to_sft_row(r, cfg.get("prompt"))["messages"])
        if len(t["input_ids"]) <= cfg["sft"]["max_length"]:
            rows.append((r["task_id"], r["family"], torch.tensor([t["input_ids"]]), torch.tensor([t["labels"]])))
    out: dict = {"n": len(rows), "n_total": len(recs), "adapters": {}}
    pm = None
    for i, a in enumerate(adapters):
        name = f"a{i}"
        if pm is None:
            pm = PeftModel.from_pretrained(model, a, adapter_name=name)
        else:
            pm.load_adapter(a, adapter_name=name)
        pm.set_adapter(name)
        pm.eval()
        tot, ntok, per = 0.0, 0, {}
        with torch.no_grad():
            for tid, fam, ids, lab in rows:
                ids, lab = ids.to("cuda"), lab.to("cuda")
                loss = float(pm(input_ids=ids, labels=lab).loss)  # mean over this row's completion tokens
                n = int((lab[:, 1:] != -100).sum())
                tot, ntok = tot + loss * n, ntok + n
                f = per.setdefault(fam, [0.0, 0])
                f[0], f[1] = f[0] + loss * n, f[1] + n
        out["adapters"][a] = {"loss": tot / max(ntok, 1), "tokens": ntok,
                              "by_family": {k: v[0] / max(v[1], 1) for k, v in sorted(per.items())}}
        print(a, out["adapters"][a], flush=True)
    return out


@app.local_entrypoint()
def valloss(adapters: str, config: str = "~/languagespec-ops/sft2/sft2.yaml") -> None:
    import yaml

    cfg = yaml.safe_load(Path(config).expanduser().read_text())
    mc = cfg["modal"]
    recs = [json.loads(l) for l in VAL.read_text().splitlines() if l.strip()]
    rate = mc["usd_per_gpu_hour"][GPU] + mc["usd_per_cpu_hour"]
    run = reserve("sft2_valloss", rate * TIMEOUT_H * mc["margin"], mc["cap_usd"], ROOT / mc["budget_path"],
                  f"1x{GPU} <= {TIMEOUT_H} h")
    t0 = time.time()
    try:
        res = val_loss.remote(cfg, recs, adapters.split(","))
    finally:
        el = time.time() - t0
        log_cost(run, rate * el / 3600 * mc["margin"], "final", f"measured {el:.0f} s", ROOT / mc["budget_path"])
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
