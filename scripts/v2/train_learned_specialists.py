#!/usr/bin/env python3
"""Training-readiness, preflight validation, and launch-command emitter for learned specialists.

Validates configs, seed disjointness (EVAL_SEEDS=(0,1,2,3,4) vs PLAN_SEEDS=(100,101)), upstream
repositories, checkpoint paths, and dataset paths, and emits ready-to-run Scholar Slurm and local
commands WITHOUT executing any training.

Usage:
  python scripts/v2/train_learned_specialists.py --check-ready --specialist all
  python scripts/v2/train_learned_specialists.py --check-ready --specialist tdmpc2 --json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spec2mpc.baselines.learned_specialists import EVAL_SEEDS, PLAN_SEEDS, validate_eval_seed  # noqa: E402

SPECIALISTS: tuple[str, ...] = ("appld", "applr", "tdmpc2", "commonroad_rl")
DEFAULT_CFG = REPO_ROOT / "configs" / "v2" / "baselines" / "learned_specialists.yaml"
SCHOLAR_POOL_ROOT = "/scratch/scholar/manors/languagespec"


def _resolve_existing(rel_or_abs: str | Path | None) -> tuple[Path | None, bool]:
    if not rel_or_abs:
        return None, False
    p = Path(rel_or_abs)
    if p.exists():
        return p, True
    for base in (REPO_ROOT, Path("/Users/shay/PycharmProjects/Spec2MPC")):
        cand = base / p
        if cand.exists():
            return cand, True
    return REPO_ROOT / p, False


def _asset_root() -> Path:
    return Path(os.environ.get("LANGUAGESPEC_ASSETS", str(Path.home() / "languagespec-assets")))


def _build_launch_commands(name: str, cfg: dict[str, Any]) -> dict[str, str]:
    scfg = cfg["specialists"][name]
    upstream = cfg["upstream"]
    if name == "appld":
        local_cmd = (
            f"python3 {upstream['applr_repo']}/jackal_navi_envs/APPLX/classifier.py "
            f"-t {upstream['applr_repo']}/jackal_navi_envs/APPLX/train_scan_classifier.yaml"
        )
        scholar_cmd = (
            f"python3 scripts/v2/scholar_pool.py submit --id train_appld_classifier "
            f"--cwd {SCHOLAR_POOL_ROOT}/code_repo_head --gpu -- \"{local_cmd}\""
        )
        return {"local": local_cmd, "scholar_slurm": scholar_cmd}

    if name == "applr":
        t = scfg["training"]
        local_cmd = (
            f"python3 {upstream['applr_repo']}/continuous/offpolicy.py "
            f"--config {upstream['applr_repo']}/continuous/configs/{t['algorithm']}_8param.json "
            f"--seed 0 --total-steps {t['total_steps']}"
        )
        scholar_cmd = (
            f"python3 scripts/v2/scholar_pool.py submit --id train_applr_{t['algorithm']} "
            f"--cwd {SCHOLAR_POOL_ROOT}/code_repo_head --gpu -- \"{local_cmd}\""
        )
        return {"local": local_cmd, "scholar_slurm": scholar_cmd}

    if name == "tdmpc2":
        t = scfg["training"]
        local_cmd = (
            f"python3 {upstream['tdmpc2_repo']}/tdmpc2/train.py "
            f"task={scfg['task_set']} model_size={scfg['model_size']} "
            f"steps={t['steps']} batch_size={t['batch_size']} lr={t['lr']} seed=0"
        )
        scholar_cmd = (
            f"python3 scripts/v2/scholar_pool.py submit --id train_tdmpc2_{scfg['model_preset']} "
            f"--cwd {SCHOLAR_POOL_ROOT}/code_repo_head --gpu --priority high -- \"{local_cmd}\""
        )
        return {"local": local_cmd, "scholar_slurm": scholar_cmd}

    if name == "commonroad_rl":
        t = scfg["training"]
        local_cmd = (
            f"python3 -m commonroad_rl.train_model --algo {t['algo']} --env commonroad-v1 "
            f"-n {t['total_timesteps']} --n_envs {t['n_envs']} --seed 0 "
            f"-f {scfg['checkpoint_dir']}"
        )
        scholar_cmd = (
            f"python3 scripts/v2/scholar_pool.py submit --id train_commonroad_rl_{t['algo']} "
            f"--cwd {SCHOLAR_POOL_ROOT}/code_repo_head -- \"{local_cmd}\""
        )
        return {"local": local_cmd, "scholar_slurm": scholar_cmd}

    raise ValueError(f"Unknown specialist: {name}")


def check_readiness(specialist: str = "all", config_path: str | Path = DEFAULT_CFG) -> dict[str, Any]:
    """Validate configs, seed splits, upstream repos, and training paths without executing training."""
    cfg_path = Path(config_path)
    if not cfg_path.exists():
        cfg_path, ok = _resolve_existing(config_path)
        if not ok or cfg_path is None:
            raise FileNotFoundError(f"Config file not found: {config_path}")

    cfg = yaml.safe_load(cfg_path.read_text())
    eval_seeds = tuple(int(s) for s in cfg["seeds"]["eval_seeds"])
    plan_seeds = tuple(int(s) for s in cfg["seeds"]["plan_seeds"])
    if eval_seeds != EVAL_SEEDS:
        raise ValueError(f"Expected eval_seeds {EVAL_SEEDS}, got {eval_seeds}")
    if plan_seeds != PLAN_SEEDS:
        raise ValueError(f"Expected plan_seeds {PLAN_SEEDS}, got {plan_seeds}")
    if set(eval_seeds) & set(plan_seeds):
        raise ValueError(f"Seed leakage between eval_seeds={eval_seeds} and plan_seeds={plan_seeds}")
    for s in eval_seeds:
        validate_eval_seed(s)

    selected = list(SPECIALISTS) if specialist == "all" else [specialist]
    for name in selected:
        if name not in SPECIALISTS:
            raise ValueError(f"Unknown specialist {name!r}; expected 'all' or one of {SPECIALISTS}")

    assets = _asset_root()
    upstream_cfg = cfg["upstream"]
    upstream_checks = {
        k: {"path": str(_resolve_existing(v)[0]), "exists": _resolve_existing(v)[1]}
        for k, v in upstream_cfg.items()
    }

    specialist_reports: dict[str, Any] = {}
    for name in selected:
        scfg = cfg["specialists"][name]
        checks: dict[str, dict[str, Any]] = {}
        if name == "appld":
            p, ok = _resolve_existing(scfg["checkpoint_path"])
            checks["pretrained_classifier_pickle"] = {"path": str(p), "exists": ok, "required_for_eval": False}
            barn_dir = assets / "barn" / "BARN_dataset" / "world_files"
            checks["barn_world_dataset"] = {"path": str(barn_dir), "exists": barn_dir.exists(), "required_for_training": True}
            checks["upstream_applx_dir"] = {
                "path": str(_resolve_existing(f"{upstream_cfg['applr_repo']}/jackal_navi_envs/APPLX")[0]),
                "exists": _resolve_existing(f"{upstream_cfg['applr_repo']}/jackal_navi_envs/APPLX")[1],
                "required_for_training": True,
            }
        elif name == "applr":
            p_td3, ok_td3 = _resolve_existing(scfg["td3_checkpoint_path"])
            p_sac, ok_sac = _resolve_existing(scfg["sac_checkpoint_path"])
            checks["td3_checkpoint"] = {"path": str(p_td3), "exists": ok_td3, "required_for_eval": False}
            checks["sac_checkpoint"] = {"path": str(p_sac), "exists": ok_sac, "required_for_eval": False}
            barn_dir = assets / "barn" / "BARN_dataset" / "world_files"
            checks["barn_world_dataset"] = {"path": str(barn_dir), "exists": barn_dir.exists(), "required_for_training": True}
            cfg_json = f"{upstream_cfg['applr_repo']}/continuous/configs/{scfg['training']['algorithm']}_8param.json"
            p_cfg, ok_cfg = _resolve_existing(cfg_json)
            checks["upstream_rl_config"] = {"path": str(p_cfg), "exists": ok_cfg, "required_for_training": True}
        elif name == "tdmpc2":
            p_48, ok_48 = _resolve_existing(scfg["checkpoint_path"])
            p_5, ok_5 = _resolve_existing(scfg["fallback_5m_checkpoint_path"])
            checks["mt80_48m_checkpoint"] = {"path": str(p_48), "exists": ok_48, "required_for_eval": False}
            checks["mt80_5m_checkpoint"] = {"path": str(p_5), "exists": ok_5, "required_for_eval": False}
            p_train, ok_train = _resolve_existing(f"{upstream_cfg['tdmpc2_repo']}/tdmpc2/train.py")
            checks["upstream_train_script"] = {"path": str(p_train), "exists": ok_train, "required_for_training": True}
        elif name == "commonroad_rl":
            ckpt_dir, ok_dir = _resolve_existing(scfg["checkpoint_dir"])
            model_p = (ckpt_dir / scfg["model_filename"]) if ckpt_dir else None
            vn_p = (ckpt_dir / scfg["vecnormalize_filename"]) if ckpt_dir else None
            checks["ppo_model_zip"] = {"path": str(model_p), "exists": bool(model_p and model_p.exists()), "required_for_eval": False}
            checks["vecnormalize_pkl"] = {"path": str(vn_p), "exists": bool(vn_p and vn_p.exists()), "required_for_eval": False}
            cr_dir = assets / "commonroad"
            checks["commonroad_xml_dataset"] = {"path": str(cr_dir), "exists": cr_dir.exists(), "required_for_training": True}
            p_tr, ok_tr = _resolve_existing(f"{upstream_cfg['commonroad_rl_repo']}/commonroad_rl/train_model.py")
            checks["upstream_train_script"] = {"path": str(p_tr), "exists": ok_tr, "required_for_training": True}

        code_ready = all(
            c["exists"] for k, c in checks.items() if "upstream_" in k or "upstream/" in c["path"]
        )
        cluster_data_ready = all(c["exists"] for c in checks.values() if c.get("required_for_training"))
        specialist_reports[name] = {
            "variant": scfg["variant_label"],
            "benchmarks": list(scfg["benchmarks"]),
            "config_valid": True,
            "code_and_upstream_ready": code_ready,
            "cluster_datasets_present_locally": cluster_data_ready,
            "checks": checks,
            "commands": _build_launch_commands(name, cfg),
        }

    # Also validate shared Scholar pool & APPLV reference training script existence
    pool_p, pool_ok = _resolve_existing("scripts/v2/scholar_pool.py")
    applv_cfg_p, applv_cfg_ok = _resolve_existing("configs/train/applv.yaml")
    return {
        "check_ready_passed": True,
        "training_executed": False,
        "config_path": str(cfg_path),
        "eval_seeds": list(eval_seeds),
        "plan_seeds": list(plan_seeds),
        "seeds_disjoint": True,
        "upstream": upstream_checks,
        "infra": {
            "scholar_pool_script": {"path": str(pool_p), "exists": pool_ok},
            "applv_train_config": {"path": str(applv_cfg_p), "exists": applv_cfg_ok},
        },
        "specialists": specialist_reports,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Learned specialists training-readiness & command emitter (no training run).")
    ap.add_argument("--check-ready", action="store_true", help="Validate configs, seeds, upstream repos, and paths without running training.")
    ap.add_argument("--specialist", default="all", choices=["all", *SPECIALISTS], help="Specialist to inspect.")
    ap.add_argument("--config", default=str(DEFAULT_CFG), help="Path to learned_specialists.yaml.")
    ap.add_argument("--target", default="both", choices=["both", "scholar", "local"], help="Which launch commands to print.")
    ap.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = ap.parse_args(argv)

    if not args.check_ready:
        ap.error("Refusing to run training directly; pass --check-ready to validate readiness and emit launch commands.")

    report = check_readiness(specialist=args.specialist, config_path=args.config)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(f"Learned specialists preflight check PASSED (training_executed={report['training_executed']})")
    print(f"  Config: {report['config_path']}")
    print(f"  Evaluation seeds: {report['eval_seeds']} (disjoint from planning seeds {report['plan_seeds']})")
    for name, info in report["specialists"].items():
        print(f"\n[{name}] {info['variant']}")
        print(f"  Benchmarks: {', '.join(info['benchmarks'])}")
        print(f"  Cluster datasets present locally: {info['cluster_datasets_present_locally']}")
        for ck_name, ck in info["checks"].items():
            status = "FOUND" if ck["exists"] else "MISSING"
            print(f"    - {ck_name}: {status} ({ck['path']})")
        if args.target in ("both", "local"):
            print(f"  Local command:   {info['commands']['local']}")
        if args.target in ("both", "scholar"):
            print(f"  Scholar command: {info['commands']['scholar_slurm']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
