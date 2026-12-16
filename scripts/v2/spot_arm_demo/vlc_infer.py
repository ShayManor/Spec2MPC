from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

L = Path("/scratch/scholar/manors/languagespec")
C = Path("/depot/labi/data/manors_vlc_v6/eval/spot_hierfix_v2/code_head_spotfix_v2")
OUT_DIR = Path("/depot/labi/data/manors_vlc_v6/eval/spot_arm_demo")
OUT_DIR.mkdir(parents=True, exist_ok=True)

for p in (str(C),):
    if p not in sys.path:
        sys.path.insert(0, p)

from spec2mpc.core import Entity, Program, RobotSpec, Scene, to_jsonable
from spec2mpc.executor.decode import THINK_CLOSE, THINK_OPEN, parse_program, split_output
from spec2mpc.executor.prompt import build_prompt
from spec2mpc.program import json_schema, validate
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest


def make_sp(schema: dict | None, temp: float = 0.0, n: int = 1, max_tokens: int = 1400, seed: int = 42):
    kw: dict[str, Any] = {"n": n, "temperature": temp, "max_tokens": max_tokens, "seed": seed}
    if temp > 0.0:
        kw["top_p"] = 0.92
    if schema is not None:
        try:
            from vllm.sampling_params import StructuredOutputsParams
            kw["structured_outputs"] = StructuredOutputsParams(json=schema)
        except ImportError:
            from vllm.sampling_params import GuidedDecodingParams
            kw["guided_decoding"] = GuidedDecodingParams(json=schema)
    return SamplingParams(**kw)


def render_prompt(tok, messages: list[dict], think: bool = False) -> str:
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
    if think:
        return s if s.rstrip().endswith(THINK_OPEN) else s + THINK_OPEN + "\n"
    if s.rstrip().endswith(THINK_OPEN):
        return s + "\n" + THINK_CLOSE + "\n\n"
    return s + THINK_OPEN + "\n" + THINK_CLOSE + "\n\n"


def canonical_hash(prog_d: dict | None) -> str:
    if prog_d is None:
        return "NULL"
    return hashlib.md5(json.dumps(prog_d, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]


def build_spot_arm_spec_and_scene() -> tuple[RobotSpec, Scene, str]:
    robot = RobotSpec(
        family="mobile_manipulator",
        name="spot_arm",
        mjcf_path=str(OUT_DIR / "lab_scene.xml"),
        params={"mass_kg": 39.5, "base_half_length_m": 0.42, "base_half_width_m": 0.24},
        frames=["base", "ee"],
        actuators=[
            "fl_hx", "fl_hy", "fl_kn", "fr_hx", "fr_hy", "fr_kn",
            "hl_hx", "hl_hy", "hl_kn", "hr_hx", "hr_hy", "hr_kn",
            "arm_sh0", "arm_sh1", "arm_el0", "arm_el1", "arm_wr0", "arm_wr1", "arm_f1x",
        ],
        limits={"vx_mps": 0.95, "vy_mps": 0.40, "wz_radps": 0.85, "ee_speed_mps": 0.50},
        floors={"min_clearance_m": 0.12, "max_speed_frac": 0.6, "max_force_frac": 0.6},
        runtime={"control_rate_hz": 50.0},
        perception={"range_m": 10.0, "fov_rad": 6.2832},
    )
    scene = Scene(
        entities=[
            Entity(
                id="obstacle_crate",
                label="yellow and black industrial caution crate obstacle",
                kind="fixture",
                pose=np.array([1.45, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0]),
                extent=np.array([0.24, 0.30, 0.25]),
                points=None,
                parent=None,
            ),
            Entity(
                id="pickup_table",
                label="pickup table",
                kind="fixture",
                pose=np.array([3.18, 0.0, 0.28, 1.0, 0.0, 0.0, 0.0]),
                extent=np.array([0.34, 0.52, 0.28]),
                points=None,
                parent=None,
            ),
            Entity(
                id="target_cup",
                label="red cup",
                kind="object",
                pose=np.array([2.98, 0.0, 0.625, 1.0, 0.0, 0.0, 0.0]),
                extent=np.array([0.024, 0.024, 0.065]),
                points=None,
                parent=None,
            ),
            Entity(
                id="dropoff_table",
                label="drop-off table",
                kind="fixture",
                pose=np.array([1.10, 2.15, 0.28, 1.0, 0.0, 0.0, 0.0]),
                extent=np.array([0.48, 0.34, 0.28]),
                points=None,
                parent=None,
            ),
            Entity(
                id="dropoff_tray",
                label="green drop-off tray",
                kind="region",
                pose=np.array([1.10, 1.98, 0.572, 1.0, 0.0, 0.0, 0.0]),
                extent=np.array([0.14, 0.12, 0.006]),
                points=np.array([
                    [0.96, 1.86, 0.572],
                    [1.24, 1.86, 0.572],
                    [1.24, 2.10, 0.572],
                    [0.96, 2.10, 0.572],
                ]),
                parent="dropoff_table",
            ),
        ],
        image=None,
        t_s=0.0,
    )
    command = (
        "Walk carefully around the obstacle crate to the pickup table, pick up the red cup, "
        "carry it across the lab to the green drop-off tray, and set it down gently."
    )
    return robot, scene, command


def main() -> None:
    t0 = time.time()
    fp8_dir = str(sorted((L / "hf/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots").iterdir())[-1])
    adapter_dir = Path("/depot/labi/data/manors_vlc_v6/rft_polish/out/final")
    robot, scene, command = build_spot_arm_spec_and_scene()
    schema = json_schema(robot, scene)
    msgs = build_prompt(command, robot, scene, None, docs=True, n_examples=0, compact=True)

    llm = LLM(
        model=fp8_dir,
        enable_lora=True,
        max_lora_rank=32,
        max_num_seqs=16,
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        tensor_parallel_size=1,
        gdn_prefill_backend="triton",
        enforce_eager=True,
        dtype="auto",
        trust_remote_code=True,
    )
    tok = llm.get_tokenizer()
    lora_req = LoRARequest("vlcv6", 1, str(adapter_dir))

    prompt_str = render_prompt(tok, msgs, think=False)
    print(f"Prompt chars: {len(prompt_str)}", flush=True)

    out_gr = llm.generate([prompt_str], [make_sp(schema, temp=0.0, n=1, max_tokens=1400, seed=42)],
                          lora_request=lora_req, use_tqdm=False)[0]
    out_n8 = llm.generate([prompt_str], [make_sp(schema, temp=0.65, n=8, max_tokens=1400, seed=101)],
                          lora_request=lora_req, use_tqdm=False)[0]

    raw_texts = [out_gr.outputs[0].text] + [c.text for c in out_n8.outputs]
    parsed_list = []
    for idx, txt in enumerate(raw_texts):
        gen = split_output(txt)
        prog = parse_program(gen.text)
        errs = ["unparseable"] if prog is None else validate(prog, robot, scene)
        prog_d = prog.to_json() if (prog is not None and not errs) else None
        parsed_list.append({
            "sample_idx": idx,
            "is_greedy": idx == 0,
            "raw_text": txt,
            "valid": prog_d is not None,
            "errors": errs,
            "hash": canonical_hash(prog_d),
            "program": prog_d,
            "program_text": prog.to_text() if prog is not None else "",
        })
        print(f"[sample {idx}] greedy={idx==0} valid={prog_d is not None} errs={errs} stages={len(prog_d['stages']) if prog_d else 0}", flush=True)

    counts = Counter(item["hash"] for item in parsed_list if item["valid"])
    seen = set()
    unique_cands = []
    for item in parsed_list:
        if not item["valid"]:
            continue
        h = item["hash"]
        if h in seen:
            continue
        seen.add(h)
        unique_cands.append({
            "cid": f"C{len(unique_cands)}",
            "hash": h,
            "sample_count": counts[h],
            "is_greedy": item["is_greedy"],
            "program": item["program"],
            "program_text": item["program_text"],
        })

    out = {
        "command": command,
        "robot": to_jsonable(robot),
        "scene": to_jsonable(scene),
        "model": fp8_dir,
        "adapter": str(adapter_dir),
        "wall_s": round(time.time() - t0, 2),
        "n_total": len(parsed_list),
        "n_valid": sum(1 for x in parsed_list if x["valid"]),
        "n_unique": len(unique_cands),
        "samples": parsed_list,
        "unique_candidates": unique_cands,
    }
    (OUT_DIR / "vlc_candidates.json").write_text(json.dumps(out, indent=2))
    print(f"Saved vlc_candidates.json: valid={out['n_valid']}/{out['n_total']} uniq={out['n_unique']} in {out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
