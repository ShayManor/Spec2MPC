"""Stage leak-free Kart/CommonRoad + RoboLab unused (quadruped/mobile_base/humanoid) train tasks on minipc."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
os.environ.setdefault("LANGUAGESPEC_ASSETS", "/home/shay/languagespec-assets")
os.environ.setdefault("MENAGERIE_PATH", "/home/shay/languagespec-assets/mujoco_menagerie")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/v2"))

import numpy as np  # noqa: E402
from sft_gate import initial_scene, remap_robot  # noqa: E402
from spec2mpc.core import from_jsonable, to_jsonable  # noqa: E402
from spec2mpc.tasks.sources import commonroad as cr_src  # noqa: E402
from vlcv5_holdout import CR_FORBIDDEN_BENCHES, HoldoutGuard, card_stem, norm_tid  # noqa: E402

CR_STYLES = [
    ("neutral", "Drive to the destination and do not hit any other road user."),
    ("fast", "Drive quickly along the road to the destination while avoiding all other vehicles."),
    ("careful", "Carefully follow the road to the goal area, keeping wide clearance from all traffic."),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-dir", default=str(ROOT / "data/v2"))
    ap.add_argument("--ops-bench", default="/home/shay/languagespec-ops/benchmarks")
    ap.add_argument("--sft4-clean", default=str(ROOT / "data/v2/sft5/parts/sft4_clean.jsonl"))
    ap.add_argument("--out-dir", default=str(ROOT / "data/v2/sft5/staged"))
    ap.add_argument("--max-per-robolab-fam", type=int, default=280)
    a = ap.parse_args()

    out = Path(a.out_dir)
    kart_cards_dir = out / "rft_kart" / "cards"
    rlab_cards_dir = out / "rft_robolab" / "cards"
    kart_cards_dir.mkdir(parents=True, exist_ok=True)
    rlab_cards_dir.mkdir(parents=True, exist_ok=True)

    guard = HoldoutGuard(a.v2_dir, a.ops_bench if Path(a.ops_bench).exists() else None)

    # Already-covered task_ids from sft4_clean so we harvest genuinely new cards
    already = set()
    if Path(a.sft4_clean).exists():
        for l in Path(a.sft4_clean).read_text().splitlines():
            if l.strip():
                already.add(norm_tid(json.loads(l)["task_id"]))

    # 1. Disjoint CommonRoad XML scenarios (30 clean XMLs x 3 styles)
    kart_prompts = []
    cr_files = cr_src.scenario_files()
    disj_benches = sorted(set(cr_files) - guard.forb_cr_benches)
    assert not (set(disj_benches) & CR_FORBIDDEN_BENCHES)
    cr_ok = 0
    rng = np.random.default_rng(202605)
    for bench in disj_benches:
        try:
            # Use commonroad.cards-style generation for each planning problem in this XML
            parsed = cr_src.parse(bench)
            for prob in parsed["problems"]:
                pid = f"{bench}:{prob['id']}"
                if pid in cr_src.START_OVERLAP:
                    continue
                for style_name, cmd in CR_STYLES:
                    sseed = int(rng.integers(1000, 2**31 - 1))
                    try:
                        card = cr_src._card_for_problem(bench, prob, sseed, cmd) if hasattr(cr_src, "_card_for_problem") else None
                    except Exception:
                        card = None
                    if card is None:
                        continue
                    pub = dataclasses.replace(card.public, robot=remap_robot(card.public.robot))
                    card2 = dataclasses.replace(card, public=pub)
                    if guard.violation({"task_id": pub.task_id, "robot": to_jsonable(pub.robot), "command": pub.command}):
                        continue
                    sc = initial_scene(pub, 0)
                    stem = f"commonroad__{bench}_{prob['id']}__{style_name}__{sseed}"
                    (kart_cards_dir / f"{stem}.json").write_text(json.dumps(to_jsonable(card2)))
                    kart_prompts.append({
                        "task_id": pub.task_id,
                        "stem": stem,
                        "domain": "kart",
                        "family": "kart",
                        "source": "commonroad",
                        "cr_bench": bench,
                        "style": style_name,
                        "command": pub.command,
                        "robot": to_jsonable(pub.robot),
                        "scene": to_jsonable(sc),
                    })
                    cr_ok += 1
        except Exception:
            continue

    # If _card_for_problem wasn't a helper in commonroad.py, use cr_src.cards() filtered strictly to disj_benches!
    if cr_ok == 0:
        for style_idx, (style_name, cmd_override) in enumerate(CR_STYLES):
            try:
                all_cr = cr_src.cards(200, seed=1000 + style_idx)
            except Exception as e:
                print(f"[stage] cr_src.cards failed: {e}", flush=True)
                all_cr = []
            seen_bench_prob = set()
            for card in all_cr:
                tid = norm_tid(card.public.task_id)
                bench = tid.split("/")[1].split(":")[0]
                if bench in guard.forb_cr_benches:
                    continue
                bp = tid.split("/")[1]
                if bp in seen_bench_prob:
                    continue
                seen_bench_prob.add(bp)
                pub = dataclasses.replace(card.public, robot=remap_robot(card.public.robot), command=cmd_override)
                card2 = dataclasses.replace(card, public=pub)
                if guard.violation({"task_id": pub.task_id, "robot": to_jsonable(pub.robot), "command": pub.command}):
                    continue
                try:
                    sc = initial_scene(pub, 0)
                except Exception:
                    continue
                stem = f"commonroad__{bp.replace(':', '_')}__{style_name}__{pub.task_id.rsplit('/', 1)[-1]}"
                (kart_cards_dir / f"{stem}.json").write_text(json.dumps(to_jsonable(card2)))
                kart_prompts.append({
                    "task_id": pub.task_id,
                    "stem": stem,
                    "domain": "kart",
                    "family": "kart",
                    "source": "commonroad",
                    "cr_bench": bench,
                    "style": style_name,
                    "command": pub.command,
                    "robot": to_jsonable(pub.robot),
                    "scene": to_jsonable(sc),
                })
                cr_ok += 1

    print(f"[stage] staged {cr_ok} disjoint CommonRoad dynamic-traffic tasks across {len(disj_benches)} clean XMLs", flush=True)

    # 2. Scan leak-free cards/train for: ALL kart + unused quadruped / mobile_base / humanoid
    cards_train = Path(a.v2_dir) / "cards" / "train"
    by_fam_paths: dict[str, list[Path]] = {"kart": [], "quadruped": [], "mobile_base": [], "humanoid": []}
    for p in sorted(cards_train.glob("*.json")):
        t = norm_tid(p.stem)
        tl = t.lower()
        if any(x in tl for x in ("-spot-", "-ur5e-", "-omni-", "@spot", "@ur5e", "@omni")):
            continue
        if t in guard.forb_ids or card_stem(t) in guard.forb_stems:
            continue
        if t.startswith("commonroad/"):
            b = t.split("/")[1].split(":")[0]
            if b in guard.forb_cr_benches:
                continue
        if t in already:
            continue
        if t.startswith(("commonroad/", "tracks/", "scenarionet/", "highway/")) or "-kart-" in t or "@kart" in t:
            by_fam_paths["kart"].append(p)
        elif "-diffdrive-" in t or "@mobile_base" in t:
            by_fam_paths["mobile_base"].append(p)
        elif "-go2-" in t or "-anymal_c-" in t or "-go1-" in t or "@quadruped" in t or t.startswith("playground_legged/"):
            by_fam_paths["quadruped"].append(p)
        elif "-g1-" in t or "-h1-" in t or t.startswith("locomujoco/") or "@humanoid" in t:
            by_fam_paths["humanoid"].append(p)

    # Shuffle deterministically and cap RoboLab families
    r_py = random.Random(202605)
    rlab_prompts = []
    staged_counts = Counter()

    for fam, paths in by_fam_paths.items():
        r_py.shuffle(paths)
        cap = 9999 if fam == "kart" else a.max_per_robolab_fam
        for p in paths:
            if staged_counts[fam] >= cap:
                break
            try:
                raw = json.loads(p.read_text())
                card = from_jsonable(raw)
                pub = dataclasses.replace(card.public, robot=remap_robot(card.public.robot))
                if pub.robot.family != fam:
                    continue
                if guard.violation({"task_id": pub.task_id, "robot": to_jsonable(pub.robot), "command": pub.command}):
                    continue
                sc = initial_scene(pub, 0)
            except Exception:
                continue
            card2 = dataclasses.replace(card, public=pub)
            stem = p.stem
            rec = {
                "task_id": pub.task_id,
                "stem": stem,
                "domain": "kart" if fam == "kart" else "robolab",
                "family": fam,
                "source": raw.get("source", "robolab"),
                "command": pub.command,
                "robot": to_jsonable(pub.robot),
                "scene": to_jsonable(sc),
            }
            if fam == "kart":
                (kart_cards_dir / f"{stem}.json").write_text(json.dumps(to_jsonable(card2)))
                kart_prompts.append(rec)
            else:
                (rlab_cards_dir / f"{stem}.json").write_text(json.dumps(to_jsonable(card2)))
                rlab_prompts.append(rec)
            staged_counts[fam] += 1

    (out / "rft_kart" / "prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kart_prompts))
    (out / "rft_robolab" / "prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rlab_prompts))
    print(f"[stage] kart_prompts={len(kart_prompts)} (cr={cr_ok}, train_cards={staged_counts['kart']}), robolab_prompts={len(rlab_prompts)} {dict(staged_counts)}", flush=True)


if __name__ == "__main__":
    main()
