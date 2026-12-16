"""Strict zero-leakage holdout contract and zero-junk hygiene checks for VLC-v5 (SFT5 + GRPO).

Programmatically enforces EVERY holdout rule from the Phase-2 contract (#105 / #108):
1. Unseen robots held out GLOBALLY: 0 spot, 0 ur5e, 0 omni (on robot.name, mjcf_path, task_id, and prompt text).
2. Heldout/val cards held out GLOBALLY (including seed-sibling stems after '__' -> '/' normalization):
   cards/val, cards/compose, cards/heldout_*, sft3/heldout_ids.txt, c4/subset_{ids,prompts}, eval2/val_meta, eval3/val_meta.
3. BARN: 0 overlap with eval50 U dev10_json U dev10_auditor U extra26_heldout (95 forbidden worlds -> 205 clean worlds).
4. CommonRoad: 0 overlap with eval32 U {C-DEU_B471-1_1_T-1} (33 forbidden scenario XML base names).
5. Meta-World: 0 overlap with ANY of the 10 MT10 tasks.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

UNSEEN_ROBOTS = frozenset({"spot", "ur5e", "omni"})

MT10_TASKS = frozenset({
    "reach-v3",
    "push-v3",
    "pick-place-v3",
    "door-open-v3",
    "drawer-open-v3",
    "drawer-close-v3",
    "button-press-topdown-v3",
    "peg-insert-side-v3",
    "window-open-v3",
    "window-close-v3",
})

# Exact audited BARN forbidden worlds (union of eval50, barn_dev_floor_selection.json, auditor dev10, and 26 heldout/val worlds)
BARN_EVAL50_WORLDS = frozenset({
    2, 30, 62, 80, 98, 103, 114, 121, 127, 137, 140, 147, 151, 157, 162, 169,
    173, 179, 182, 187, 190, 193, 197, 202, 205, 208, 212, 217, 220, 224, 228,
    234, 238, 242, 245, 250, 253, 256, 260, 264, 267, 271, 275, 279, 282, 285,
    288, 293, 296, 299,
})
BARN_DEV_JSON_WORLDS = frozenset({6, 113, 144, 175, 196, 215, 239, 259, 278, 298})
BARN_DEV_AUDITOR_WORLDS = frozenset({6, 23, 55, 58, 66, 70, 76, 81, 95, 99})
BARN_EXTRA_HELDOUT_WORLDS = frozenset({
    21, 22, 25, 63, 67, 68, 83, 87, 94, 105, 119, 124, 132, 136, 146, 171,
    185, 192, 199, 201, 211, 227, 258, 269, 272, 283,
})
BARN_FORBIDDEN_WORLDS = (
    BARN_EVAL50_WORLDS | BARN_DEV_JSON_WORLDS | BARN_DEV_AUDITOR_WORLDS | BARN_EXTRA_HELDOUT_WORLDS
)
BARN_CLEAN_WORLDS = tuple(sorted(set(range(300)) - BARN_FORBIDDEN_WORLDS))

# Exact 39 forbidden CommonRoad scenario XML base names (full eval32 incl. OSC/ZAM/USA + C-DEU_B471-1_1_T-1 from heldout/val)
CR_FORBIDDEN_BENCHES = frozenset({
    "C-DEU_B471-1_1_T-1",
    "DEU_AAH4-0_66_T-1",
    "DEU_Aachen-2_1_I-1",
    "DEU_Aachen-9_50_I-1",
    "DEU_Aachen-9_67_I-1",
    "DEU_Cologne-19_130_I-1",
    "DEU_Cologne-19_162_I-1",
    "DEU_Cologne-23_105_I-1",
    "DEU_Crit-1_1_T-1",
    "DEU_Dresden-49_11_I-1",
    "DEU_Dresden-7_17_I-1",
    "DEU_Flensburg-10_1_T-1",
    "DEU_Frankfurt-3_15_I-1",
    "DEU_Gar-3_2_T-1",
    "DEU_Muc-1_2_T-1",
    "DEU_Stu-1_49_I-1",
    "DEU_Test-1_1_T-1",
    "OSC_PedestrianCollision-1_1_T-1",
    "USA_Lanker-1_2_T-1",
    "USA_Lanker-1_3_T-1",
    "USA_Lanker-2_18_T-1",
    "USA_Lanker-2_26_T-1",
    "USA_Lanker-2_6_T-1",
    "USA_Peach-2_1_T-1",
    "USA_Peach-3_1_T-1",
    "USA_Peach-4_1_T-1",
    "USA_US101-22_1_T-1",
    "USA_US101-29_1_T-1",
    "USA_US101-32_1_T-1",
    "USA_US101-3_4_T-1",
    "USA_US101-4_3_T-1",
    "USA_US101-5_1_T-1",
    "ZAM-Ramp-1_1-T-1",
    "ZAM_Over-1_1",
    "ZAM_Tjunction-1_171_T-1",
    "ZAM_Tjunction-1_42_T-1",
    "ZAM_Tjunction-1_97_T-1",
    "ZAM_Urban-3_3_Repair",
    "ZAM_Zip-1_6_T-1",
})

_UNSEEN_RE = re.compile(r"(^|[^a-z0-9])(spot|ur5e|omni)([^a-z0-9]|$)", re.IGNORECASE)
_BARN_WORLD_RE = re.compile(r"world_(\d+)", re.IGNORECASE)


def norm_tid(tid: str) -> str:
    return str(tid).strip().replace("__", "/")


def card_stem(tid: str) -> str:
    t = norm_tid(tid)
    return t.rsplit("/", 1)[0] if "/" in t else re.sub(r"-s\d+$", "", t)


def barn_world_of(tid: str) -> int | None:
    t = norm_tid(tid)
    if not t.startswith("barn/"):
        return None
    m = _BARN_WORLD_RE.search(t)
    return int(m.group(1)) if m else None


def cr_bench_of(tid: str) -> str | None:
    t = norm_tid(tid)
    if not t.startswith("commonroad/"):
        return None
    parts = t.split("/")
    if len(parts) < 2:
        return None
    return parts[1].split(":")[0]


class HoldoutGuard:
    """Loads every forbidden ID/stem from disk + static benchmark holdouts and asserts zero leakage."""

    def __init__(self, v2_dir: str | Path, ops_benchmarks_dir: str | Path | None = None) -> None:
        self.v2_dir = Path(v2_dir)
        self.cards_dir = self.v2_dir / "cards"
        self.forb_ids: set[str] = set()
        self.forb_stems: set[str] = set()
        self.forb_barn_worlds: set[int] = set(BARN_FORBIDDEN_WORLDS)
        self.forb_cr_benches: set[str] = set(CR_FORBIDDEN_BENCHES)
        self.forb_mt10: set[str] = set(MT10_TASKS)
        self._load_all(ops_benchmarks_dir)

    def _add_tid(self, tid: str) -> None:
        t = norm_tid(tid)
        if not t:
            return
        self.forb_ids.add(t)
        self.forb_stems.add(card_stem(t))
        bw = barn_world_of(t)
        if bw is not None:
            self.forb_barn_worlds.add(bw)
        cb = cr_bench_of(t)
        if cb is not None:
            self.forb_cr_benches.add(cb)

    def _load_all(self, ops_benchmarks_dir: str | Path | None) -> None:
        for dname in (
            "val",
            "compose",
            "heldout_goal",
            "heldout_goal_old",
            "heldout_goal_v2a",
            "heldout_robot",
            "heldout_type",
        ):
            d = self.cards_dir / dname
            if d.exists():
                for p in d.glob("*.json"):
                    self._add_tid(p.stem)
                    try:
                        j = json.loads(p.read_text())
                        if isinstance(j, dict) and "public" in j and "task_id" in j["public"]:
                            self._add_tid(j["public"]["task_id"])
                    except Exception:
                        pass

        for rel in ("sft3/heldout_ids.txt", "c4/subset_ids.txt"):
            p = self.v2_dir / rel
            if p.exists():
                for l in p.read_text().splitlines():
                    self._add_tid(l)

        for rel in ("c4/subset_prompts.jsonl", "eval2/val_meta.jsonl", "eval3/val_meta.jsonl"):
            p = self.v2_dir / rel
            if p.exists():
                for l in p.read_text().splitlines():
                    if not l.strip():
                        continue
                    r = json.loads(l)
                    if "task_id" in r:
                        self._add_tid(r["task_id"])
                    if "stem" in r:
                        self._add_tid(r["stem"])

        if ops_benchmarks_dir is not None:
            ob = Path(ops_benchmarks_dir)
            b_eval = ob / "barn" / "adaptive_vlc_barn_all80.jsonl"
            if b_eval.exists():
                for l in b_eval.read_text().splitlines():
                    if l.strip():
                        self.forb_barn_worlds.add(int(json.loads(l)["world_idx"]))
            b_dev = ob / "barn" / "barn_dev_floor_selection.json"
            if b_dev.exists():
                for w in json.loads(b_dev.read_text()).get("dev_worlds", []):
                    self.forb_barn_worlds.add(int(w))
            cr_ch = ob / "commonroad" / "v2_final" / "adaptive_vlc_r1_chosen.json"
            if cr_ch.exists():
                for tid in json.loads(cr_ch.read_text()):
                    cb = cr_bench_of(tid)
                    if cb:
                        self.forb_cr_benches.add(cb)

    def violation(self, row: dict[str, Any]) -> str | None:
        """Return violation reason string if row leaks ANY holdout, else None."""
        tid = norm_tid(row.get("task_id", ""))
        robot = row.get("robot") or {}
        rname = str(robot.get("name", "")).lower()
        mjcf = str(robot.get("mjcf_path", "")).lower()
        cmd = str(row.get("command", ""))
        fb = str(row.get("feedback") or "")

        if rname in UNSEEN_ROBOTS:
            return f"unseen_robot_name:{rname}"
        if any(u in mjcf for u in UNSEEN_ROBOTS):
            return f"unseen_robot_mjcf:{mjcf}"
        if _UNSEEN_RE.search(tid):
            return f"unseen_robot_tid:{tid}"
        if _UNSEEN_RE.search(cmd) or _UNSEEN_RE.search(fb):
            return f"unseen_robot_text:{tid}"

        if tid in self.forb_ids:
            return f"heldout_id:{tid}"
        if card_stem(tid) in self.forb_stems:
            return f"heldout_stem:{card_stem(tid)}"

        bw = barn_world_of(tid)
        if bw is not None and bw in self.forb_barn_worlds:
            return f"barn_forbidden_world:{bw}"

        cb = cr_bench_of(tid)
        if cb is not None and cb in self.forb_cr_benches:
            return f"cr_forbidden_bench:{cb}"

        if "metaworld" in tid.lower() or row.get("source") == "metaworld":
            parts = [p.lower() for p in tid.split("/")]
            for seg in parts:
                if seg in self.forb_mt10:
                    return f"mt10_forbidden_task:{seg}"
            m_env = str(row.get("mw_env_name", "")).lower()
            if m_env in self.forb_mt10:
                return f"mt10_forbidden_env:{m_env}"

        return None

    def summary(self) -> dict[str, Any]:
        return {
            "n_forbidden_ids": len(self.forb_ids),
            "n_forbidden_stems": len(self.forb_stems),
            "n_forbidden_barn_worlds": len(self.forb_barn_worlds),
            "n_clean_barn_worlds": 300 - len(self.forb_barn_worlds),
            "forbidden_barn_worlds": sorted(self.forb_barn_worlds),
            "n_forbidden_cr_benches": len(self.forb_cr_benches),
            "forbidden_cr_benches": sorted(self.forb_cr_benches),
            "forbidden_mt10_tasks": sorted(self.forb_mt10),
            "forbidden_unseen_robots": sorted(UNSEEN_ROBOTS),
        }


# ---------------------------------------------------------------------------
# Zero-Junk Program Hygiene Helpers
# ---------------------------------------------------------------------------

def has_cmaes_decimals(prog: dict[str, Any], tol: float = 1e-4) -> bool:
    for st in prog.get("stages", []):
        items = list(st.get("terms", []))
        if st.get("until"):
            items.append(st["until"])
        for it in items:
            for v in (it.get("params") or {}).values():
                if isinstance(v, (int, float)) and abs(float(v) - round(float(v), 2)) > tol:
                    return True
    return False


def has_bloated_margin(prog: dict[str, Any], family: str) -> bool:
    if family not in ("rover2d", "mobile_base", "quadruped"):
        return False
    for st in prog.get("stages", []):
        for t in st.get("terms", []):
            if t.get("type") == "clearance" and float((t.get("params") or {}).get("margin_m", 0.0)) >= 0.22:
                return True
    return False


def missing_follow_path(prog: dict[str, Any], scene: dict[str, Any], family: str) -> bool:
    if family not in ("rover2d", "kart"):
        return False
    has_path = any(e.get("kind") == "path" for e in scene.get("entities", []))
    if not has_path:
        return False
    return not any(
        t.get("type") == "follow_path"
        for st in prog.get("stages", [])
        for t in st.get("terms", [])
    )


def is_timeout_only(prog: dict[str, Any]) -> bool:
    stages = prog.get("stages", [])
    return bool(stages) and all((st.get("until") or {}).get("type") == "timeout" for st in stages)


def canonicalize_program_2dec(prog: dict[str, Any]) -> dict[str, Any]:
    """Order params in VOCAB/UNTIL order and round numeric params cleanly to 2 decimals."""
    from spec2mpc.program import UNTIL, VOCAB

    def _item(it: dict[str, Any], table: dict[str, Any]) -> dict[str, Any]:
        spec = table[it["type"]]
        order = list(spec.params)
        params = {}
        for k in sorted(it.get("params") or {}, key=lambda x: order.index(x) if x in order else 999):
            v = it["params"][k]
            if isinstance(v, (int, float)):
                rv = round(float(v), 2)
                # avoid -0.0
                params[k] = 0.0 if rv == 0.0 else rv
            else:
                params[k] = v
        return {"type": it["type"], "args": list(it.get("args") or []), "params": params}

    return {
        "stages": [
            {
                "terms": [_item(t, VOCAB) for t in st["terms"]],
                "until": _item(st["until"], UNTIL),
            }
            for st in prog["stages"]
        ]
    }
