"""Stage leak-free BARN train tasks (205 clean worlds x 3 styles = 615 tasks) directly on Scholar."""
from __future__ import annotations

import dataclasses
import json
import os
import sys
from pathlib import Path

L = Path("/scratch/scholar/manors/languagespec")
SPEC_ROOT = Path(os.environ.get("SPEC2MPC_ROOT", str(L / "code_repo_head")))
os.environ.setdefault("LANGUAGESPEC_ASSETS", str(L / "assets"))
os.environ.setdefault("MENAGERIE_PATH", str(L / "assets/mujoco_menagerie"))

sys.path.insert(0, str(L / "vlc_v5/scripts"))
sys.path.insert(0, str(SPEC_ROOT))

import numpy as np  # noqa: E402
from spec2mpc.core import to_jsonable  # noqa: E402
from spec2mpc.tasks.sources import _nav as N  # noqa: E402
from spec2mpc.tasks.sources import barn as barn_src  # noqa: E402
from vlcv5_holdout import BARN_CLEAN_WORLDS, BARN_FORBIDDEN_WORLDS  # noqa: E402

OUT_DIR = L / "vlc_v5/rft_barn"
CARDS_DIR = OUT_DIR / "cards"
FLOOR_M = 0.04


def main() -> None:
    CARDS_DIR.mkdir(parents=True, exist_ok=True)
    assert barn_src.available(), f"BARN assets missing at {barn_src.ROOT}"
    assert len(set(BARN_CLEAN_WORLDS) & set(BARN_FORBIDDEN_WORLDS)) == 0

    rng = np.random.default_rng(202605)
    prompts = []
    for wi in BARN_CLEAN_WORLDS:
        assert wi not in BARN_FORBIDDEN_WORLDS
        ot_s = float(barn_src.optimal_time_s(wi))
        for style in ("default", "fast", "careful"):
            sseed = int(rng.integers(1000, 2**31 - 1))
            rb = N.robot(barn_src.FAMILY, barn_src.MEMBER, sseed)
            # Use floor_m=0.04 matching BARN protocol
            rb = dataclasses.replace(rb, floors={**rb.floors, "min_clearance_m": FLOOR_M})
            cmd = str(N.pick(rng, barn_src.STYLES[style]))
            preds, graded = barn_src._test(wi, style)
            card = N.card(
                barn_src.SOURCE,
                f"world_{wi}",
                sseed,
                rb,
                cmd,
                "go_to",
                preds,
                graded,
                barn_src.TIME_LIMIT_S,
            )
            _, scene = barn_src.scene(card)
            stem = f"barn__world_{wi}__{style}__{sseed}"
            (CARDS_DIR / f"{stem}.json").write_text(json.dumps(to_jsonable(card)))
            prompts.append({
                "task_id": card.public.task_id,
                "stem": stem,
                "domain": "barn",
                "family": "rover2d",
                "source": "barn",
                "world_idx": int(wi),
                "style": style,
                "ot_s": round(ot_s, 3),
                "command": cmd,
                "robot": to_jsonable(rb),
                "scene": to_jsonable(scene),
            })

    (OUT_DIR / "prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in prompts))
    print(f"[stage_barn] wrote {len(prompts)} tasks across {len(BARN_CLEAN_WORLDS)} clean worlds to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
