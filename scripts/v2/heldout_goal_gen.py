"""HELDOUT-GOAL generation on one Scholar GB10 node (no Modal): runs the unchanged bodies of
scripts/v2/sft2_gen_modal.py::sft2_generate (SFT3) and scripts/v2/few_shot_gen_modal.py::few_shot_generate (Qwen
few-shot) in this process. spec2mpc.executor.modal_app is replaced by a stub (identity decorators, a no-op volume,
VOL_DIR = --out-dir), so the bodies run as they do on Modal. Only vLLM engine settings that the hardware needs change
(--vllm JSON, e.g. gpu_memory_utilization and safetensors_load_strategy as sfthr gen_job.sbatch); decoding, prompts and
validation do not.

  python heldout_goal_gen.py sft3     --recs R.jsonl --config sft3.yaml --adapter DIR --out-dir D --name N [--vllm '{}']
  python heldout_goal_gen.py few_shot --recs R.jsonl --arm-config executor.yaml --nonarm-config sft2.yaml --out-dir D
                                      --name N [--vllm '{}']
few_shot recs already carry "examples" and "examples_ids" (few_shot_gen_modal.retrieve, run on the mini PC).
"""
from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v2"))


def stub_modal_app(out_dir: Path) -> None:
    m = types.ModuleType("spec2mpc.executor.modal_app")

    class _App:
        def function(self, *a, **k):
            return lambda f: f

        def local_entrypoint(self, *a, **k):
            return lambda f: f

    m.ROOT, m.VOL_DIR, m.app, m.image = ROOT, str(out_dir), _App(), None
    m.vol = types.SimpleNamespace(commit=lambda: None)
    m.reserve = m.log_cost = lambda *a, **k: None
    sys.modules["spec2mpc.executor.modal_app"] = m


def main() -> None:
    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("method", choices=("sft3", "few_shot"))
    ap.add_argument("--recs", required=True)
    ap.add_argument("--config", default="")
    ap.add_argument("--arm-config", default="")
    ap.add_argument("--nonarm-config", default="")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--vllm", default="{}", help="extra vLLM engine kwargs (JSON)")
    ap.add_argument("--max-seqs", type=int, default=256)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stub_modal_app(out)
    recs = [json.loads(l) for l in Path(a.recs).read_text().splitlines() if l.strip()]
    eng = json.loads(a.vllm)
    if a.method == "sft3":
        import sft2_gen_modal as G

        G.MAX_SEQS = a.max_seqs
        cfg = yaml.safe_load(Path(a.config).read_text())
        cfg["decode"]["temperature"] = 0.0  # greedy, as every stored SFT3 eval (--temperature 0)
        cfg["vllm"] = {**cfg.get("vllm", {}), **eng}
        rows = G.sft2_generate(cfg, recs, a.adapter, a.name)  # writes VOL_DIR/sft2/<name>
    else:
        import few_shot_gen_modal as G

        G.MAX_SEQS = a.max_seqs
        cfgs = {"arm": yaml.safe_load(Path(a.arm_config).read_text()),
                "nonarm": yaml.safe_load(Path(a.nonarm_config).read_text())}
        cfgs["arm"]["vllm"] = {**cfgs["arm"].get("vllm", {}), **eng}  # the engine is built from the arm config
        rows = G.few_shot_generate(cfgs, recs, a.name)  # writes VOL_DIR/few_shot/<name>
    (out / a.name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps({"method": a.method, "n": len(rows), "valid": sum(r["valid"] for r in rows)}), flush=True)


if __name__ == "__main__":
    main()
