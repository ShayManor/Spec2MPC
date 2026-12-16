"""Unified sharded base Qwen/Qwen3.8-27B-FP8 RFT candidate sampler on Scholar GB10 nodes.

Samples clean, 2-decimal, domain-idiomatic CostScript programs across all 4 train-only domains:
  - barn (N=6)
  - kart / commonroad (N=8)
  - metaworld MT40 non-MT10 (N=10)
  - robolab unused quadruped/mobile_base/humanoid (N=6)

Teacher sampling hints are used ONLY during base-model sampling and NEVER stored in the SFT prompt.
Every candidate is immediately canonicalized to 2 decimals, validated via spec2mpc.program.validate,
and filtered for zero-junk hygiene before MuJoCo rollout verification.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
L = Path("/scratch/scholar/manors/languagespec")
V5 = L / "vlc_v5"
sys.path.insert(0, str(V5 / "scripts"))
sys.path.insert(0, str(L / "code_repo_head"))

from vllm import LLM, SamplingParams  # noqa: E402
from spec2mpc.core import Program, from_jsonable  # noqa: E402
from spec2mpc.executor.decode import THINK_CLOSE, THINK_OPEN, parse_program  # noqa: E402
from spec2mpc.executor.prompt import build_prompt  # noqa: E402
from spec2mpc.program import json_schema, validate  # noqa: E402
from vlcv5_holdout import (  # noqa: E402
    canonicalize_program_2dec,
    has_bloated_margin,
    has_cmaes_decimals,
    is_timeout_only,
    missing_follow_path,
)

TEACHER_HINTS: dict[str, str] = {
    "barn": (
        "\n\nDESIGN RULES (cluttered 2D rover navigation, use clean 2-decimal numbers only):\n"
        "- Stage 1: ALWAYS include follow_path(base, route; w_progress=..., w_contour=...) + "
        "clearance(robot, scene; margin_m=0.10..0.20, w=20.0..50.0) + limit(speed; value=...) + smooth(; w=1.0..4.0), "
        "ending with until: path_progress(base, route; s_frac=0.90..0.95).\n"
        "  * For fast commands: limit(speed; value=0.85..1.0), margin_m=0.10..0.14, w_progress=12.0..20.0.\n"
        "  * For default commands: limit(speed; value=0.60..0.85), margin_m=0.14..0.18, w_progress=10.0..16.0.\n"
        "  * For careful commands: limit(speed; value=0.40..0.60), margin_m=0.18..0.20, w=35.0..60.0.\n"
        "- Stage 2: pose_to(base, goal; w_pos=15.0..25.0) + clearance(robot, scene; margin_m=0.12..0.20, w=25.0..45.0) "
        "+ limit(speed; value=0.35..0.55) until dist_below(base, goal; d=0.45..0.75).\n"
        "- NEVER set clearance margin_m >= 0.22 (narrow BARN gaps are ~0.15m wide!).\n"
        "- Output ONLY valid JSON: {\"stages\": [...]}"
    ),
    "kart": (
        "\n\nDESIGN RULES (dynamic-traffic kart driving, use clean 2-decimal numbers only):\n"
        "- Kart nominal max base speed is 25.0 m/s! NEVER set cruise limit(speed; value=0.1) or the kart will time out.\n"
        "- If a `route` path entity exists, Stage 1 MUST use follow_path(base, route; w_progress=10.0..25.0, w_contour=8.0..20.0) "
        "+ limit(speed; value=0.35..0.80) + clearance(robot, scene; margin_m=0.25..0.50, w=25.0..70.0) + smooth(; w=1.0..4.0) "
        "until path_progress(base, route; s_frac=0.90..0.96, tol_m=2.5).\n"
        "- If no `route` path exists, drive to `goal` with pose_to(base, goal) + clearance(robot, scene; margin_m=0.30..0.45, w=30.0..60.0) + limit(speed; value=0.35..0.70).\n"
        "- Final braking/stop stage inside goal: pose_to(base, goal; w_pos=10.0..20.0, w_rot=10.0..15.0) + "
        "velocity_to(base; vx_mps=0.0, w=20.0..30.0) + clearance(robot, scene; margin_m=0.25..0.40, w=30.0..50.0) "
        "until timeout(; t_s=2.0) (or dist_below(base, goal; d=2.0) then timeout(; t_s=1.5)).\n"
        "- Output ONLY valid JSON: {\"stages\": [...]}"
    ),
    "metaworld": (
        "\n\nDESIGN RULES (Sawyer 4-DOF tabletop manipulation, use clean 2-decimal numbers only):\n"
        "- Use ONLY relative offsets on `obj` and `goal` via pose_to(ee, obj/goal; x_offset_m=..., y_offset_m=..., z_offset_m=..., w_pos=15.0..50.0).\n"
        "- Coordinates: +x=right, +y=forward/away from robot, +z=up. Compute direction vector (goal - obj) from the scene positions!\n"
        "- EVERY pre-final stage MUST use a closed-loop until condition: dist_below(ee, obj/goal; d=0.02..0.04) or gripper_closed().\n"
        "- NEVER write open-loop timeout-only programs! Remember dist_below(ee, entity; d=...) automatically compares ee to entity + pose_to offset of that stage!\n"
        "- Patterns by task type:\n"
        "  * Pick/place/insert/dunk/shelf/box-lid/bin: (1) hover above obj (z_offset_m=0.08..0.12) + gripper(open) until dist_below(ee, obj; d=0.03); "
        "(2) descend onto obj (z_offset_m=0.0..0.02) + gripper(open) until dist_below(ee, obj; d=0.02); "
        "(3) grasp obj + gripper(close; force_N=30.0) until gripper_closed(); "
        "(4) lift above obj/goal (z_offset_m=0.10..0.18) + gripper(close) until dist_below(ee, obj/goal; d=0.03); "
        "(5) carry to goal (w_pos=30.0..50.0) + gripper(close) until dist_below(ee, goal; d=0.02); "
        "(6) hold at goal + gripper(close/open as appropriate) until timeout(; t_s=1.0).\n"
        "  * Push/slide/sweep/soccer/wall: (1) approach behind obj opposite (goal - obj) (offset 0.06..0.10m behind, z_offset_m=0.06) + gripper(close) until dist_below(ee, obj; d=0.03); "
        "(2) lower behind obj (z_offset_m=0.0..0.02) + gripper(close) until dist_below(ee, obj; d=0.02); "
        "(3) push smoothly through obj to goal (w_pos=35.0..50.0) + gripper(close) until dist_below(ee, goal; d=0.02); "
        "(4) hold at goal until timeout(; t_s=1.0).\n"
        "  * Pull/handle/door/faucet/dial/lever/button: align at/behind handle/button with gripper(open or close) until dist_below(ee, obj; d=0.02), "
        "optionally gripper(close) until gripper_closed(), then drive to goal (w_pos=35.0..50.0) until dist_below(ee, goal; d=0.02) and hold.\n"
        "- Keep total stages 3-6, crisp weights w_pos=20.0..50.0, all params clean 2-decimal.\n"
        "- Output ONLY valid JSON: {\"stages\": [...]}"
    ),
    "robolab": (
        "\n\nDESIGN RULES (robot locomotion/navigation, use clean 2-decimal numbers only):\n"
        "- If a `route` path entity exists, Stage 1 MUST use follow_path(base, route; w_progress=8.0..18.0, w_contour=6.0..15.0) until path_progress(base, route; s_frac=0.90..0.96).\n"
        "- For quadruped/humanoid: ALWAYS include balance() and gait(walk/trot).\n"
        "- Include clearance(robot, scene; margin_m=0.10..0.20, w=15.0..40.0) — NEVER set margin_m >= 0.22 on rover2d/mobile_base/quadruped!\n"
        "- Match command style (fast -> higher speed limit; careful -> margin_m=0.18..0.20 & moderate speed; gentle/energy_saving -> smooth + lower speed).\n"
        "- End with a clean settle/hold stage at goal using pose_to(base, goal) until dist_below(base, goal; d=0.25..0.50) or timeout(; t_s=2.0).\n"
        "- Output ONLY valid JSON: {\"stages\": [...]}"
    ),
}

DOMAIN_N = {"barn": 5, "kart": 6, "metaworld": 6, "robolab": 4}
DOMAIN_TEMP = {"barn": 0.70, "kart": 0.75, "metaworld": 0.80, "robolab": 0.70}
DOMAIN_MAX_TOK = {"barn": 448, "kart": 512, "metaworld": 576, "robolab": 448}
MW_HELDOUT_STEMS = frozenset({"faucet-open-v3", "handle-press-v3", "stick-push-v3"})


def compact_schema(robot, scene):
    if len(scene.entities) <= 35:
        return json_schema(robot, scene)
    keep = [e for e in scene.entities if e.kind in ("region", "path", "point") or e.id in ("goal", "route", "finish", "base", "robot")]
    if not keep:
        keep = list(scene.entities[:10])
    return json_schema(robot, dataclasses.replace(scene, entities=keep))


def make_sp(schema, temp: float, n: int, max_tokens: int):
    kw: dict[str, Any] = {"n": n, "temperature": temp, "top_p": 0.92, "max_tokens": max_tokens}
    if schema is not None:
        try:
            from vllm.sampling_params import StructuredOutputsParams
            kw["structured_outputs"] = StructuredOutputsParams(json=schema)
        except ImportError:
            try:
                from vllm.sampling_params import GuidedDecodingParams
                kw["guided_decoding"] = GuidedDecodingParams(json=schema)
            except ImportError:
                pass
    return SamplingParams(**kw)


def render_prompt(tok, messages) -> str:
    flat = [
        {
            "role": m["role"],
            "content": m["content"] if isinstance(m["content"], str) else "".join(
                p["text"] for p in m["content"] if p.get("type") == "text"
            ),
        }
        for m in messages
    ]
    s = tok.apply_chat_template(flat, tokenize=False, add_generation_prompt=True)
    if s.rstrip().endswith(THINK_OPEN):
        return s + "\n" + THINK_CLOSE + "\n\n"
    return s + THINK_OPEN + "\n" + THINK_CLOSE + "\n\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", default="barn,kart,metaworld,robolab")
    ap.add_argument("--shard", required=True)  # e.g. "0/2"
    ap.add_argument("--model-mode", choices=("fp8", "bf16"), default="fp8")
    a = ap.parse_args()
    sh_i, sh_n = (int(x) for x in a.shard.split("/"))
    domains = [d.strip() for d in a.domains.split(",") if d.strip()]

    domain_dirs = {
        "barn": V5 / "rft_barn",
        "kart": V5 / "rft_kart",
        "metaworld": V5 / "rft_mw",
        "robolab": V5 / "rft_robolab",
    }

    t_load = time.time()
    if a.model_mode == "fp8":
        fp8_dir = os.environ.get("FP8_DIR") or str(
            L / "hf/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/017b9c7af6b5689d5dd426a76e0bc077eb5ca20a"
        )
        util = float(os.environ.get("VLLM_UTIL", "0.90"))
        print(f"[vllm sh{sh_i}/{sh_n}] loading FP8 {fp8_dir} (util={util})...", flush=True)
        llm = LLM(
            model=fp8_dir,
            max_model_len=16384,
            max_num_seqs=64,
            gpu_memory_utilization=util,
            gdn_prefill_backend="triton",
            seed=202605 + sh_i,
        )
    else:
        bf16_dir = str(
            L / "hf/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
        )
        util = float(os.environ.get("VLLM_UTIL", "0.65"))
        print(f"[vllm sh{sh_i}/{sh_n}] loading BF16 {bf16_dir} (util={util}, eager=True)...", flush=True)
        llm = LLM(
            model=bf16_dir,
            dtype="bfloat16",
            max_model_len=16384,
            max_num_seqs=64,
            gpu_memory_utilization=util,
            safetensors_load_strategy="eager",
            enforce_eager=True,
            gdn_prefill_backend="triton",
            seed=202605 + sh_i,
        )
    tok = llm.get_tokenizer()
    print(f"[vllm sh{sh_i}/{sh_n}] loaded in {time.time() - t_load:.1f}s", flush=True)

    for dom in domains:
        ddir = domain_dirs[dom]
        pf = ddir / "prompts.jsonl"
        if not pf.exists():
            print(f"[vllm sh{sh_i}] SKIP missing {pf}", flush=True)
            continue
        out_p = ddir / f"samples_sh{sh_i}.jsonl"
        if out_p.exists() and out_p.stat().st_size > 100:
            print(f"[vllm sh{sh_i}] SKIP existing {out_p}", flush=True)
            continue

        all_recs = [json.loads(l) for l in pf.read_text().splitlines() if l.strip()]
        if dom == "metaworld":
            # Exclude the 3 heldout/val MT40 stems upfront and cap to 10 seeds/task (37 x 10 = 370 clean tasks)
            all_recs = [
                r for r in all_recs
                if r.get("mw_env_name") not in MW_HELDOUT_STEMS and int(r.get("seed_idx", 0)) < 10
            ]
        elif dom == "robolab":
            # Balanced 200 per family (quadruped, mobile_base, humanoid = 600 tasks)
            fam_cnt: dict[str, int] = {}
            filt = []
            for r in all_recs:
                f = r["family"]
                if fam_cnt.get(f, 0) < 200:
                    fam_cnt[f] = fam_cnt.get(f, 0) + 1
                    filt.append(r)
            all_recs = filt
        my_recs = [r for idx, r in enumerate(all_recs) if idx % sh_n == sh_i]
        print(f"[vllm sh{sh_i}] domain={dom}: {len(my_recs)}/{len(all_recs)} tasks (N={DOMAIN_N[dom]})", flush=True)
        if not my_recs:
            out_p.write_text("")
            continue

        hint = TEACHER_HINTS[dom]
        n_rep = DOMAIN_N[dom]
        temp = DOMAIN_TEMP[dom]
        max_tok = DOMAIN_MAX_TOK[dom]

        req_prompts, req_sps, meta = [], [], []
        for r in my_recs:
            robot = from_jsonable(r["robot"])
            scene = from_jsonable(r["scene"])
            msgs = build_prompt(r["command"], robot, scene, None, docs=True, n_examples=0, compact=True)
            # Attach teacher sampling hint ONLY during sampling
            msgs[0]["content"] = list(msgs[0]["content"]) + [{"type": "text", "text": hint}]
            pstr = render_prompt(tok, msgs)
            # Skip huge xgrammar FSM for BARN 300-obstacle scenes; compact schema for others
            sch = None if dom == "barn" else compact_schema(robot, scene)
            req_prompts.append(pstr)
            req_sps.append(make_sp(sch, temp, n_rep, max_tok))
            meta.append((r, robot, scene))

        t0 = time.time()
        rows = []
        chunk = 16
        for c0 in range(0, len(req_prompts), chunk):
            c1 = min(len(req_prompts), c0 + chunk)
            outs = llm.generate(req_prompts[c0:c1], req_sps[c0:c1], use_tqdm=False)
            for off, out in enumerate(outs):
                r, robot, scene = meta[c0 + off]
                fam = r["family"]
                valid_progs = []
                seen_hashes = set()
                for comp in out.outputs:
                    p = parse_program(comp.text)
                    if p is None:
                        continue
                    try:
                        canon = canonicalize_program_2dec(p.to_json())
                        p2 = Program.from_json(canon)
                    except Exception:
                        continue
                    if validate(p2, robot, scene):
                        continue
                    if has_cmaes_decimals(canon):
                        continue
                    if has_bloated_margin(canon, fam):
                        continue
                    if missing_follow_path(canon, r["scene"], fam):
                        continue
                    if dom == "metaworld" and is_timeout_only(canon):
                        continue
                    h = json.dumps(canon, sort_keys=True, separators=(",", ":"))
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                    valid_progs.append(canon)
                rows.append({
                    "task_id": r["task_id"],
                    "stem": r["stem"],
                    "domain": dom,
                    "family": fam,
                    "n_raw": len(out.outputs),
                    "n_valid_unique": len(valid_progs),
                    "programs": valid_progs,
                })
            tot_v = sum(x["n_valid_unique"] for x in rows)
            n_any = sum(1 for x in rows if x["n_valid_unique"] > 0)
            print(f"  [vllm sh{sh_i} {dom}] {c1}/{len(req_prompts)} tasks, with>=1valid={n_any}/{len(rows)}, unique_cands={tot_v} ({time.time()-t0:.1f}s)", flush=True)

        out_p.write_text("".join(json.dumps(x) + "\n" for x in rows))
        print(f"[vllm sh{sh_i} {dom} DONE] {len(rows)} tasks -> {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
