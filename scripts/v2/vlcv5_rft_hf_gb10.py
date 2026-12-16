"""Sharded HuggingFace Transformers batched RFT sampler on Scholar GB10 nodes (BF16 + gpu_via_ram).

Avoids vLLM's Blackwell GB10 Mamba KV-cache bug by using the exact proven load_backbone(gpu_via_ram=True)
+ model.generate() path from sfthr/vlcv5_grpo_train.py!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

L = Path("/scratch/scholar/manors/languagespec")
V5 = L / "vlc_v5"
sys.path.insert(0, str(V5 / "scripts"))
sys.path.insert(0, str(L / "code_repo_head"))

import torch  # noqa: E402
from spec2mpc.core import Program, from_jsonable  # noqa: E402
from spec2mpc.executor.decode import THINK_CLOSE, THINK_OPEN, parse_program  # noqa: E402
from spec2mpc.executor.prompt import build_prompt  # noqa: E402
from spec2mpc.executor.sft import load_backbone  # noqa: E402
from spec2mpc.program import validate  # noqa: E402
from vlcv5_holdout import (  # noqa: E402
    canonicalize_program_2dec,
    has_bloated_margin,
    has_cmaes_decimals,
    is_timeout_only,
    missing_follow_path,
)
from vlcv5_rft_vllm import DOMAIN_MAX_TOK, DOMAIN_N, DOMAIN_TEMP, TEACHER_HINTS  # noqa: E402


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
    return tok.apply_chat_template(flat, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", default="kart,robolab")
    ap.add_argument("--shard", required=True)
    ap.add_argument("--batch-seqs", type=int, default=24)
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
    cfg = {
        "gpu_via_ram": True,
        "backbone": {
            "model_id": "Qwen/Qwen3.8-27B",
            "revision": "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
        },
    }
    print(f"[hf sh{sh_i}/{sh_n}] loading Qwen/Qwen3.8-27B BF16 (gpu_via_ram=True)...", flush=True)
    model, proc = load_backbone(cfg)
    tok = getattr(proc, "tokenizer", proc)
    model.eval()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_ids = [tok.eos_token_id]
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_ids:
        eos_ids.append(im_end)
    print(f"[hf sh{sh_i}/{sh_n}] loaded in {time.time() - t_load:.1f}s", flush=True)

    torch.manual_seed(202605 + sh_i)

    for dom in domains:
        ddir = domain_dirs[dom]
        pf = ddir / "prompts.jsonl"
        if not pf.exists():
            continue
        out_p = ddir / f"samples_sh{sh_i}.jsonl"
        if out_p.exists() and out_p.stat().st_size > 100:
            print(f"[hf sh{sh_i}] SKIP existing {out_p}", flush=True)
            continue

        all_recs = [json.loads(l) for l in pf.read_text().splitlines() if l.strip()]
        my_recs = [r for idx, r in enumerate(all_recs) if idx % sh_n == sh_i]
        n_rep = DOMAIN_N[dom]
        temp = DOMAIN_TEMP[dom]
        max_tok = DOMAIN_MAX_TOK[dom]
        hint = TEACHER_HINTS[dom]
        tasks_per_batch = max(1, a.batch_seqs // n_rep)
        print(f"[hf sh{sh_i}] domain={dom}: {len(my_recs)}/{len(all_recs)} tasks (N={n_rep}, tasks/batch={tasks_per_batch})", flush=True)

        t0 = time.time()
        rows = []
        for b0 in range(0, len(my_recs), tasks_per_batch):
            batch_recs = my_recs[b0 : b0 + tasks_per_batch]
            prompt_ids_list = []
            meta = []
            for r in batch_recs:
                robot = from_jsonable(r["robot"])
                scene = from_jsonable(r["scene"])
                msgs = build_prompt(r["command"], robot, scene, None, docs=True, n_examples=0, compact=True)
                msgs[0]["content"] = list(msgs[0]["content"]) + [{"type": "text", "text": hint}]
                pstr = render_prompt(tok, msgs)
                pids = tok(pstr, add_special_tokens=False)["input_ids"]
                for _ in range(n_rep):
                    prompt_ids_list.append(pids)
                meta.append((r, robot, scene))

            max_l = max(len(p) for p in prompt_ids_list)
            ids = torch.tensor([[pad_id] * (max_l - len(p)) + p for p in prompt_ids_list], device="cuda")
            mask = torch.tensor([[0] * (max_l - len(p)) + [1] * len(p) for p in prompt_ids_list], device="cuda")

            with torch.inference_mode():
                gen = model.generate(
                    input_ids=ids,
                    attention_mask=mask,
                    max_new_tokens=max_tok,
                    do_sample=True,
                    temperature=temp,
                    top_p=0.92,
                    pad_token_id=pad_id,
                    eos_token_id=eos_ids,
                    use_cache=True,
                )
            comp_ids = gen[:, max_l:].cpu().tolist()
            del ids, mask, gen

            for ti, (r, robot, scene) in enumerate(meta):
                fam = r["family"]
                valid_progs = []
                seen_hashes = set()
                for si in range(n_rep):
                    txt = tok.decode(comp_ids[ti * n_rep + si], skip_special_tokens=True)
                    p = parse_program(txt)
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
                    "n_raw": n_rep,
                    "n_valid_unique": len(valid_progs),
                    "programs": valid_progs,
                })

            tot_v = sum(x["n_valid_unique"] for x in rows)
            n_any = sum(1 for x in rows if x["n_valid_unique"] > 0)
            print(f"  [hf sh{sh_i} {dom}] {len(rows)}/{len(my_recs)} tasks, with>=1valid={n_any}/{len(rows)}, unique_cands={tot_v} ({time.time()-t0:.1f}s)", flush=True)

        out_p.write_text("".join(json.dumps(x) + "\n" for x in rows))
        print(f"[hf sh{sh_i} {dom} DONE] {len(rows)} tasks -> {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
