"""Export the approved labels to the private HF dataset ShayManor/spec2mpc-v2-labels (one row per approved label).

  python scripts/v2/export_hf.py               # build data/v2/hf_export/ and upload it (private repo only)
  python scripts/v2/export_hf.py --no-upload   # build only
  python scripts/v2/export_hf.py --drop-non-commercial --no-upload   # build without locomujoco/scenarionet rows

Idempotent: rows are rebuilt from the repo state on every run and sorted by id, files are rewritten whole, and the
upload replaces the remote data/ and rollouts/ trees (stale files are deleted). Labels come from the sft0 join
(latest_verdicts, local_record): the latest verdict per approved task id and the oracle record it names. Approved
labels without a local record are skipped and counted. Only train/val cards are opened; a label whose split is not
train/val, or whose card exists only under a heldout_* dir (a stat, never a read), is skipped and counted.
The dataset card (README.md) is written to the gitignored staging dir, never into the git tree.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

from sft0 import CARDS, SPLITS, latest_verdicts, local_record, sha1, stem  # noqa: E402

REPO_ID = "ShayManor/spec2mpc-v2-labels"
STAGE = ROOT / "data" / "v2" / "hf_export"
CARD_REVIEWS = ROOT / "data" / "v2" / "card_reviews"
FIG = ROOT / "data" / "previews" / "v2_hf" / "counts.png"
MAX_ASSET_BYTES = 1 << 20  # search-rollout parquet per label is uploaded only below this size

# source -> (license note, non_commercial); from spec2mpc/tasks/sources/* docstrings and LICENSES tables
LICENSES = {
    "generated": ("Spec2MPC procedural cards (project license)", False),
    "barn": ("BARN dataset (Perille et al. 2020); upstream terms unverified", False),
    "commonroad": ("CommonRoad public scenario repos; upstream terms unverified", False),
    "dmcontrol": ("Apache-2.0 (dm_control)", False),
    "highway": ("MIT (highway-env)", False),
    "locomujoco": ("code MIT; reference motions CC BY-NC-ND 4.0 (loco-mujoco-datasets)", True),
    "metaworld": ("MIT (Meta-World)", False),
    "playground": ("Apache-2.0 (MuJoCo Playground)", False),
    "playground_legged": ("Apache-2.0 (MuJoCo Playground)", False),
    "robocasa": ("MIT (RoboCasa)", False),
    "robosuite": ("MIT (robosuite)", False),
    "scenarionet": ("MetaDrive Apache-2.0; Waymo Open Motion and nuScenes scenarios, non-commercial terms", True),
    "tracks": ("racetrack-database, f1tenth_racetracks, rpg_time_optimal; upstream terms unverified", False),
}
COLUMNS = ["id", "split", "family", "robot", "goal", "style", "command", "scene_id", "scene_seed", "source",
           "source_license", "non_commercial", "oracle_program", "oracle_program_text", "oracle_round",
           "oracle_snapshot", "oracle_pool_item", "rubric_score", "success", "n_success", "n_seeds", "success_rate",
           "min_clearance_m", "release_clr_m", "obstacle_contacts", "eval_replay_ok", "review_verdict", "reviewer",
           "review_reason", "review_reasons", "reviewed_at", "card_review_verdict", "card_reviewer", "card_sha1",
           "robot_spec", "rollouts_path"]


def scene_id(task_id: str, scene_seed: int) -> str:
    # sourced cards: <source>/<scene>/<seed> -> <scene>; generated cards (<goal>-<style>-...-s<seed>) -> s<seed>
    parts = task_id.split("/")
    return parts[1] if len(parts) == 3 else f"s{scene_seed}"


def style_of(task_id: str, source: str) -> str | None:
    # generated ids carry the style (spec2mpc.tasks.cards.task_id); sourced cards keep it in the rubric only
    return task_id.split("-")[1] if source == "generated" and task_id.count("-") >= 4 else None


def build_row(verdict: dict, card: dict, rec: dict, rec_round: str, rec_sha1: str, card_sha1: str,
              card_review: dict | None, rollouts_path: str | None) -> dict:
    """One label -> one row. verdict: latest review record; card: train/val card json (only "public" and "source"
    are read); rec: oracle record json; card_review: latest card review record or None."""
    pub, bs = card["public"], rec.get("best_score") or {}
    src = card["source"]
    lic, nc = LICENSES.get(src, ("unknown", False))
    per_seed = bs.get("per_seed") or []
    n_seeds = bs.get("n_seeds", len(per_seed) or None)
    n_succ = bs.get("n_success", sum(bool(s.get("success")) for s in per_seed) if per_seed else None)
    clr = [s["min_clear_m"] for s in per_seed if s.get("min_clear_m") is not None]
    if bs.get("min_clearance_m") is not None:
        clr.append(bs["min_clearance_m"])
    er = bs.get("eval_replay")
    return {
        "id": pub["task_id"], "split": card["split"], "family": pub["family"], "robot": pub["robot"]["name"],
        "goal": pub["goal"], "style": style_of(pub["task_id"], src), "command": pub["command"],
        "scene_id": scene_id(pub["task_id"], int(pub["scene_seed"])), "scene_seed": int(pub["scene_seed"]),
        "source": src, "source_license": lic, "non_commercial": nc,
        "oracle_program": json.dumps(rec["best_program_json"], sort_keys=True),
        "oracle_program_text": rec.get("best_program"), "oracle_round": rec_round, "oracle_snapshot": rec_sha1,
        "oracle_pool_item": rec.get("pool_item"),
        "rubric_score": None if bs.get("score") is None else float(bs["score"]),
        "success": None if bs.get("success") is None else bool(bs["success"]),
        "n_success": n_succ, "n_seeds": n_seeds,
        "success_rate": n_succ / n_seeds if n_succ is not None and n_seeds else None,
        "min_clearance_m": float(min(clr)) if clr else None,
        "release_clr_m": (rec.get("t47") or {}).get("release_clr_m"),
        "obstacle_contacts": bs.get("obstacle_contacts"),
        "eval_replay_ok": all(e.get("ok") for e in er) if isinstance(er, list) and er else None,
        "review_verdict": verdict.get("verdict", "approve" if verdict.get("approved") else None),
        "reviewer": verdict.get("reviewer"), "review_reason": verdict.get("note"),
        "review_reasons": json.dumps(verdict.get("reasons") or []), "reviewed_at": verdict.get("reviewed_at"),
        "card_review_verdict": (card_review or {}).get("card_verdict"),
        "card_reviewer": (card_review or {}).get("reviewer"), "card_sha1": card_sha1,
        "robot_spec": json.dumps(pub["robot"], sort_keys=True), "rollouts_path": rollouts_path,
    }


def card_reviews() -> dict[str, dict]:
    # latest card review per task id (files in name order, records in file order)
    out = {}
    for p in sorted(CARD_REVIEWS.rglob("*.jsonl")):
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["task_id"]] = r
    return out


def collect(drop_nc: bool) -> tuple[list[dict], Counter, dict[str, Path]]:
    from spec2mpc.baselines.vla_v2.dataset import approved_ids

    heldout_dirs = [d for d in CARDS.iterdir() if d.is_dir() and d.name.startswith(("heldout", "test"))]
    lv, crev = latest_verdicts(), card_reviews()
    rows, skips, assets = [], Counter(), {}
    for t in sorted(approved_ids()):
        v, _ = lv[t]
        sp = v.get("split")
        cp = CARDS / str(sp) / f"{stem(t)}.json"
        if sp not in SPLITS or not cp.exists():
            heldout = (sp not in SPLITS and str(sp).startswith(("heldout", "test"))) or \
                any((d / f"{stem(t)}.json").exists() for d in heldout_dirs)
            skips["heldout" if heldout else "no_card"] += 1
            continue
        rp = local_record(v.get("record"))
        if rp is None:
            skips["no_record"] += 1
            continue
        card, rec = json.loads(cp.read_text()), json.loads(rp.read_text())
        assert card["split"] == sp and stem(rec["task_id"]) == stem(t), (t, rp)
        if drop_nc and LICENSES.get(card["source"], ("", False))[1]:
            skips["non_commercial_dropped"] += 1
            continue
        roll = rp.parent / "rollouts" / f"{stem(t)}.parquet"
        hf_roll = None
        if roll.exists() and roll.stat().st_size <= MAX_ASSET_BYTES:
            hf_roll = f"rollouts/{rp.parent.name}/{roll.name}"
            assets[hf_roll] = roll
        rows.append(build_row(v, card, rec, rp.parent.name, sha1(rp), sha1(cp), crev.get(t), hf_roll))
    return rows, skips, assets


def write_parquet(rows: list[dict], path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    # explicit schema so every family file has the same column types (a column that is all null in one file
    # would otherwise be typed null there and break the "all" config)
    typed = {"scene_seed": pa.int64(), "non_commercial": pa.bool_(), "rubric_score": pa.float64(),
             "success": pa.bool_(), "n_success": pa.int64(), "n_seeds": pa.int64(), "success_rate": pa.float64(),
             "min_clearance_m": pa.float64(), "release_clr_m": pa.float64(), "obstacle_contacts": pa.int64(),
             "eval_replay_ok": pa.bool_()}
    schema = pa.schema([(c, typed.get(c, pa.string())) for c in COLUMNS])
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist([{c: r[c] for c in COLUMNS} for r in rows], schema=schema), path)


def table(counter: Counter, head: str) -> str:
    lines = [f"| {head} | rows |", "|---|---|"] + [f"| {k} | {v} |" for k, v in sorted(counter.items())]
    return "\n".join(lines)


def readme(rows: list[dict], configs: dict[str, list[str]], skips: Counter) -> str:
    yaml = ["---", "license: other", "pretty_name: Spec2MPC v2 labels", "tags: [robotics, mpc, language]",
            "configs:"]
    for name, splits in configs.items():
        fam = "*" if name == "all" else name
        yaml += [f"- config_name: {name}"] + (["  default: true"] if name == "all" else []) + ["  data_files:"]
        yaml += [f"  - split: {sp}\n    path: data/{fam}/{sp}.parquet" for sp in splits]
    yaml.append("---")
    n_nc = sum(r["non_commercial"] for r in rows)
    by_split = Counter(r["split"] for r in rows)
    fam_split = Counter(f"{r['family']} / {r['split']}" for r in rows)
    lic = "\n".join(f"| {s} | {l} | {nc} |" for s, (l, nc) in sorted(LICENSES.items()))
    cols = "\n".join(f"- `{c}`" for c in COLUMNS)
    return "\n".join(yaml) + f"""

# Spec2MPC v2 labels

Each row is one approved label: a task card (robot, goal, command, scene), the oracle program that solves it, the
release-check results, and the review verdicts. {len(rows)} rows ({by_split['train']} train, {by_split['val']} val).
Configs: `all` plus one config per robot family.

## How labels are made

1. Oracle search finds a STAGE/TERM/UNTIL program for the card with access to the card's rubric.
2. The release check re-runs that program over several seeds and requires success on every seed, zero obstacle
   contacts, and logged clearance at or above `release_clr_m` where that rule applies.
3. An agent review reads the release rows, replay grades and program text and approves or rejects the label.
   Only approved labels are exported. Generated cards also carry a separate card review (`card_review_verdict`).

Heldout cards (heldout_goal, heldout_robot, heldout_type) are never exported. Skipped labels on this build:
{", ".join(f"{k} {v}" for k, v in sorted(skips.items())) or "none"}.

## Schema

{cols}

`oracle_program` is the program as JSON text; `oracle_program_text` is the same program in the DSL.
`oracle_round` is the oracle output directory and `oracle_snapshot` the sha1 of the record file.
`min_clearance_m` is null where the record does not log it. `style` is null for sourced cards.
`rollouts_path` points to the search rollouts (one row per tried program) in this repo.

## Counts

{table(fam_split, "family / split")}

{table(Counter(r['goal'] for r in rows), "goal")}

{table(Counter(r['source'] for r in rows), "source")}

## License

Each row carries `source_license` and `non_commercial`. {n_nc} rows come from non-commercial sources (locomujoco,
scenarionet). Drop them before any public release:

```python
ds = ds.filter(lambda r: not r["non_commercial"])
```

or drop the ids in `filters/non_commercial_ids.txt`, or rebuild with
`python scripts/v2/export_hf.py --drop-non-commercial`.

| source | license | non_commercial |
|---|---|---|
{lic}
"""


def figure(rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fams = sorted({r["family"] for r in rows})
    srcs = sorted({r["source"] for r in rows}, key=lambda s: -sum(r["source"] == s for r in rows))
    m = np.zeros((len(fams), len(srcs)), int)
    for r in rows:
        m[fams.index(r["family"]), srcs.index(r["source"])] += 1
    fig, ax = plt.subplots(figsize=(1.0 * len(srcs) + 2.2, 0.55 * len(fams) + 1.2))
    ax.imshow(np.log1p(m), cmap="Blues", aspect="auto")
    for i in range(len(fams)):
        for j in range(len(srcs)):
            if m[i, j]:
                ax.text(j, i, m[i, j], ha="center", va="center", fontsize=9,
                        color="white" if np.log1p(m[i, j]) > 0.6 * np.log1p(m.max()) else "black")
    ax.set_xticks(range(len(srcs)), srcs, rotation=30, ha="right")
    for lab in ax.get_xticklabels():  # non-commercial sources in red
        if LICENSES.get(lab.get_text(), ("", False))[1]:
            lab.set_color("#c0392b")
    ax.set_yticks(range(len(fams)), fams)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG, dpi=150)
    plt.close(fig)


def upload() -> None:
    from huggingface_hub import HfApi

    api = HfApi()  # token from the HF cache; never printed
    api.create_repo(REPO_ID, repo_type="dataset", private=True, exist_ok=True)
    if api.repo_info(REPO_ID, repo_type="dataset").private is not True:
        raise SystemExit(f"{REPO_ID} is not private; refusing to upload")
    api.upload_folder(repo_id=REPO_ID, repo_type="dataset", folder_path=str(STAGE),
                      delete_patterns=["data/**", "rollouts/**", "filters/**"],
                      commit_message="export_hf: refresh approved labels")
    print(f"uploaded to https://huggingface.co/datasets/{REPO_ID} (private verified)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--drop-non-commercial", action="store_true", help="leave out locomujoco and scenarionet rows")
    a = ap.parse_args()
    rows, skips, assets = collect(a.drop_non_commercial)
    if STAGE.exists():
        shutil.rmtree(STAGE)  # staging dir is rebuilt from scratch on every run
    configs: dict[str, list[str]] = {"all": [sp for sp in SPLITS if any(r["split"] == sp for r in rows)]}
    for fam in sorted({r["family"] for r in rows}):
        configs[fam] = []
        for sp in SPLITS:
            part = [r for r in rows if r["family"] == fam and r["split"] == sp]
            if part:
                write_parquet(part, STAGE / "data" / fam / f"{sp}.parquet")
                configs[fam].append(sp)
    for hf, src in assets.items():
        (STAGE / hf).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, STAGE / hf)
    (STAGE / "filters").mkdir(parents=True, exist_ok=True)
    (STAGE / "filters" / "non_commercial_ids.txt").write_text(
        "".join(r["id"] + "\n" for r in rows if r["non_commercial"]))
    (STAGE / "README.md").write_text(readme(rows, configs, skips))
    figure(rows)
    summary = {"rows": len(rows), "ids_sha1": hashlib.sha1("".join(r["id"] + "\n" for r in rows).encode()).hexdigest(),
               "by_family_split": dict(sorted(Counter(f"{r['family']}/{r['split']}" for r in rows).items())),
               "non_commercial": sum(r["non_commercial"] for r in rows), "skips": dict(skips),
               "assets": len(assets), "figure": str(FIG)}
    (STAGE / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    if not a.no_upload:
        upload()


if __name__ == "__main__":
    main()
