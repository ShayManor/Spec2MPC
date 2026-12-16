"""SFT-HR: held-out robots (C3). The SFT3 recipe retrained without any ur5e or spot record, compared on the SFT3
heldout tasks of those two robots against baselines whose retrieval pools also exclude them.

  python scripts/v2/sfthr.py split     # filtered train sets, eval ids, prompts -> data/v2/sfthr/ (asserts no leak)
  python scripts/v2/sfthr.py nn        # nn_retrieval-HR programs on the eval prompts
  python scripts/v2/sfthr.py gen --config C --adapter A --prompts P --out O   # SFT-HR programs, local vLLM (GB10)
  python scripts/v2/sfthr.py compare   # closed-loop checks -> data/v2/sfthr/results.json + figure

Recipe: SFT3 continued the SFT2 adapter, so SFT-HR repeats both stages on filtered data. Stage 1 is SFT2
(spec2mpc.executor.sft.main, ~/languagespec-ops/sft2/sft2.yaml) on data/v2/sft2/train_fit.jsonl minus the two robots;
stage 2 is SFT3 (scripts/v2/sft3_train.py, ~/languagespec-ops/sft3/sft3.yaml) from the stage-1 adapter on
data/v2/sft3/train.jsonl minus the two robots, with val loss on val_sub.jsonl minus the two robots.
Eval: SFT3 heldout ids minus eval3/unrun.txt (as sft3_compare.py), robot ur5e or spot; the other heldout ids are the
seen-robot sanity set. Only already-built SFT rows and prompts are read; heldout_* and test_* cards are never opened.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

V2 = ROOT / "data" / "v2"
SFT3 = V2 / "sft3"
OUT = V2 / "sfthr"
FIG = ROOT / "data" / "previews" / "v2_sfthr"
HR_ROBOTS = ("ur5e", "spot")


def robot_name(rec: dict) -> str:
    r = rec["robot"]
    return r["name"] if isinstance(r, dict) else r.name


def is_hr(rec: dict, robots: tuple[str, ...] = HR_ROBOTS) -> bool:
    # a record of a held-out robot: robot name, MJCF path or task id names it
    r = rec["robot"]
    path = (r.get("mjcf_path") if isinstance(r, dict) else getattr(r, "mjcf_path", "")) or ""
    return robot_name(rec) in robots or any(f"/{x}" in path or f"_{x}/" in path or f"-{x}-" in rec["task_id"]
                                            for x in robots)


def exclude_robots(rows: list[dict], robots: tuple[str, ...] = HR_ROBOTS) -> list[dict]:
    return [r for r in rows if not is_hr(r, robots)]


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def write_jsonl(rows: list[dict], p: Path) -> None:
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def eval_ids() -> tuple[list[str], dict[str, dict]]:
    # SFT3 heldout ids with closed-loop checks (as sft3_compare.py) and their val meta
    held = (SFT3 / "heldout_ids.txt").read_text().split()
    unrun = set((V2 / "eval3" / "unrun.txt").read_text().split())
    meta = {}
    for d in ("eval2", "eval3"):
        for l in (V2 / d / "val_meta.jsonl").read_text().splitlines():
            m = json.loads(l)
            meta[m["task_id"]] = {**m, "eval": d}
    return [t for t in held if t not in unrun and meta[t]["stem"] not in unrun], meta


def cmd_split(a: argparse.Namespace) -> None:
    from eval2 import card_stem
    from sft0 import sha1

    OUT.mkdir(parents=True, exist_ok=True)
    ids, meta = eval_ids()
    prompts = {r["task_id"]: r for r in read_jsonl(SFT3 / "heldout_prompts.jsonl")}
    hr = [t for t in ids if is_hr(prompts[t])]
    seen = [t for t in ids if not is_hr(prompts[t])]
    srcs = {"train_stage1": V2 / "sft2" / "train_fit.jsonl", "train": SFT3 / "train.jsonl",
            "val_sub": SFT3 / "val_sub.jsonl"}
    man: dict = {"robots": list(HR_ROBOTS), "sources": {k: {"path": str(p.relative_to(ROOT)), "sha1": sha1(p)}
                                                        for k, p in srcs.items()}}
    held_all = set((SFT3 / "heldout_ids.txt").read_text().split())
    held_stems = {card_stem(t) for t in held_all}
    for k, p in srcs.items():
        rows = read_jsonl(p)
        keep = exclude_robots(rows)
        assert not any(is_hr(r) for r in keep), k
        assert not any(robot_name(r) in HR_ROBOTS for r in keep), k
        sib = [r["task_id"] for r in keep if card_stem(r["task_id"]) in held_stems]
        if k != "val_sub":  # train rows: no heldout id (seed siblings of seen-robot heldout cards came with SFT2)
            assert not {r["task_id"] for r in keep} & held_all, k
        write_jsonl(keep, OUT / f"{k}.jsonl")
        man[k] = {"n_source": len(rows), "n": len(keep), "removed": dict(Counter(robot_name(r) for r in rows
                                                                               if is_hr(r))),
                  "heldout_siblings": len(sib) if k != "val_sub" else None,
                  "by_robot": dict(sorted(Counter(robot_name(r) for r in keep).items())), "sha1": sha1(OUT / f"{k}.jsonl")}
        if k != "val_sub":
            (OUT / f"{k}_ids.txt").write_text("".join(r["task_id"] + "\n" for r in keep))
            man[k]["ids_sha1"] = sha1(OUT / f"{k}_ids.txt")
    tr = set((OUT / "train_ids.txt").read_text().split()) | set((OUT / "train_stage1_ids.txt").read_text().split())
    assert not tr & set(ids)
    for name, ts in (("eval_ids.txt", hr), ("seen_ids.txt", seen)):
        (OUT / name).write_text("".join(t + "\n" for t in ts))
    write_jsonl([prompts[t] for t in hr], OUT / "eval_prompts.jsonl")
    write_jsonl([prompts[t] for t in ids], OUT / "all_prompts.jsonl")
    for fam, fn in (("arm", "stems_arm.txt"), ("nonarm", "stems_nonarm.txt")):
        st = [meta[t]["stem"] for t in hr if (meta[t]["family"] == "arm") == (fam == "arm")]
        (OUT / fn).write_text("".join(s + "\n" for s in st))
    man.update({"eval": {"n": len(hr), "by_robot": dict(Counter(robot_name(prompts[t]) for t in hr)),
                         "ids_sha1": sha1(OUT / "eval_ids.txt"), "prompts_sha1": sha1(OUT / "eval_prompts.jsonl")},
                "seen": {"n": len(seen), "by_robot": dict(sorted(Counter(robot_name(prompts[t]) for t in seen).items())),
                         "ids_sha1": sha1(OUT / "seen_ids.txt")},
                "heldout_sha1": sha1(SFT3 / "heldout_ids.txt"), "unrun_sha1": sha1(V2 / "eval3" / "unrun.txt")})
    (OUT / "split.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


def nn_programs(train: list[dict], recs: list[dict]) -> list[dict]:
    # base_nn_retrieval.py on a robot-filtered pool: nearest command (same family), program as-is, validate
    from omegaconf import OmegaConf

    from spec2mpc.core import from_jsonable
    from spec2mpc.executor.decode import parse_program
    from spec2mpc.program import validate
    from spec2mpc.text.encoder import make_text_encoder

    enc = make_text_encoder(OmegaConf.load(ROOT / "configs/text/default.yaml"))
    et, ev = enc.encode([t["command"] for t in train]), enc.encode([v["command"] for v in recs])  # [Nt, D], [Nv, D]
    sim = ev @ et.T  # [Nv, Nt] cosine
    rows = []
    for i, v in enumerate(recs):
        j = max((k for k, t in enumerate(train) if t["family"] == v["family"]), key=lambda k: float(sim[i, k]))
        p = parse_program(json.dumps(train[j]["program"]))
        errs = ["unparseable"] if p is None else validate(p, from_jsonable(v["robot"]), from_jsonable(v["scene"]))
        rows.append({"task_id": v["task_id"], "family": v["family"], "valid": not errs, "errors": errs,
                     "program": None if errs else p.to_json(), "nn_task_id": train[j]["task_id"],
                     "nn_robot": robot_name(train[j]), "nn_command": train[j]["command"], "command": v["command"],
                     "sim": float(sim[i, j]), "encoder": enc.name})
    return rows


def cmd_nn(a: argparse.Namespace) -> None:
    train = read_jsonl(OUT / "train.jsonl")
    assert not any(is_hr(t) for t in train)
    rows = nn_programs(train, read_jsonl(OUT / "eval_prompts.jsonl"))
    write_jsonl(rows, OUT / "programs_nn_hr.jsonl")
    print(json.dumps({"n": len(rows), "valid": sum(r["valid"] for r in rows),
                      "nn_robots": dict(Counter(r["nn_robot"] for r in rows))}))


# label, check kind, color (sft3_compare.py colors; SFT-HR takes a new one)
METHODS = [("nn_retrieval-HR", "nn_hr", "#a0aec0"), ("Qwen few-shot-HR", "few_shot_hr", "#4fd1c5"),
           ("gpt-6.1-sol few-shot-HR", "frontier_hr", "#319795"), ("default stack", "default_stack", "#5f370e"),
           ("default stack (full speed)", "default_stack_fast", "#c05621"), ("SFT-HR", "sfthr", "#b83280"),
           ("SFT3 (saw these robots)", "sft3", "#d53f8c"), ("oracle", "oracle", "#38a169")]
STACK = {"default_stack": {"eval2": "moveit", "eval3": "nav_stack"},
         "default_stack_fast": {"eval2": "moveit_fast", "eval3": "nav_stack"}}
BASELINES = ["nn_retrieval-HR", "Qwen few-shot-HR", "gpt-6.1-sol few-shot-HR", "default stack",
             "default stack (full speed)", "SFT3 (saw these robots)"]


def check(kind: str, d: str) -> dict:
    p = V2 / d / f"check_{STACK.get(kind, {}).get(d, kind)}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def cmd_compare(a: argparse.Namespace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from eval2_compare import mcnemar, wilson

    ids, meta = eval_ids()
    hr = (OUT / "eval_ids.txt").read_text().split()
    seen = (OUT / "seen_ids.txt").read_text().split()
    assert set(hr) | set(seen) == set(ids)
    robot = {r["task_id"]: robot_name(r) for r in read_jsonl(OUT / "all_prompts.jsonl")}
    src = {t: "eval2" if meta[t]["family"] == "arm" else "eval3" for t in ids}
    res: dict[str, dict[str, bool]] = {}
    for lab, k, _ in METHODS:
        c = {d: check(k, d) for d in ("eval2", "eval3")}
        ts = ids if k in ("sfthr", "sft3", "oracle") else hr
        res[lab] = {t: bool(c[src[t]][t]["pass"]) for t in ts}  # KeyError = a missing check: fail loudly
    groups = {"ur5e": [t for t in hr if robot[t] == "ur5e"], "spot": [t for t in hr if robot[t] == "spot"],
              "held-out robots": hr, "seen robots": seen}
    out: dict = {"n_hr": len(hr), "n_seen": len(seen), "robots": list(HR_ROBOTS), "table": {}, "mcnemar": {}}
    for g, ts in groups.items():
        out["table"][g] = {}
        for lab, _, _ in METHODS:
            tl = [t for t in ts if t in res[lab]]
            if not tl:
                continue
            k = sum(res[lab][t] for t in tl)
            out["table"][g][lab] = {"pass": k, "n": len(tl), "rate": k / len(tl), "ci": wilson(k, len(tl))}
        out["mcnemar"][g] = {f"SFT-HR_vs_{b}": mcnemar([res["SFT-HR"][t] for t in ts], [res[b][t] for t in ts])
                             for b in BASELINES + ["oracle"] if all(t in res[b] for t in ts)}
    (OUT / "results.json").write_text(json.dumps(out, indent=1))
    for g in groups:
        print(g, " ".join(f"{lab} {v['pass']}/{v['n']}" for lab, v in out["table"][g].items()))
        print("   ", " ".join(f"{b.split('_vs_')[1]} {m['a_only']}/{m['b_only']} p={m['p']:.3g}"
                              for b, m in out["mcnemar"][g].items()))

    FIG.mkdir(parents=True, exist_ok=True)
    gl = list(groups)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    w = 0.8 / len(METHODS)
    for i, (lab, _, col) in enumerate(METHODS):
        xs, ys, lo, hi = [], [], [], []
        for gi, g in enumerate(gl):
            v = out["table"][g].get(lab)
            if v is None:
                continue
            xs.append(gi + (i - (len(METHODS) - 1) / 2) * w)
            ys.append(v["rate"])
            lo.append(max(0.0, v["rate"] - v["ci"][0]))
            hi.append(max(0.0, v["ci"][1] - v["rate"]))
        ax.bar(xs, ys, w, color=col, label=lab)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor="#2d3748", lw=0.8, capsize=1.5)
    ax.axvline(2.5, color="#cbd5e0", lw=0.8)
    ax.set_xticks(range(len(gl)))
    ax.set_xticklabels([f"{g}\nn={len(groups[g])}" for g in gl])
    ax.set_ylabel("pass rate")
    ax.set_ylim(0, 1.05)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.25), fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "heldout_robots.png", dpi=150)
    plt.close(fig)


def cmd_gen(a: argparse.Namespace) -> None:
    # sft2_gen_modal.sft2_generate without Modal (Scholar GB10): no-think prompt, guided JSON, validate, one retry
    import os
    import time

    import yaml

    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from spec2mpc.core import from_jsonable
    from spec2mpc.executor.decode import VLLMGenerator, parse_program
    from spec2mpc.executor.prompt import build_prompt
    from spec2mpc.program import json_schema, validate

    cfg = yaml.safe_load(Path(a.config).read_text())
    b, d = cfg["backbone"], cfg["decode"]
    d["temperature"] = a.temperature
    recs = read_jsonl(Path(a.prompts))
    t0 = time.time()
    gen = VLLMGenerator(b["model_id"], b["revision"], d["max_reasoning_tokens"], d["max_program_tokens"],
                        d["temperature"], a.adapter, **{**cfg.get("vllm", {}), "gdn_prefill_backend": "triton",
                                                        "max_num_seqs": a.max_seqs, "max_model_len": a.max_len})
    gen.think = False  # decode.think false: the prompt ends in the empty think block
    t_load = time.time() - t0
    items = []
    for r in recs:
        robot, scene = from_jsonable(r["robot"]), from_jsonable(r["scene"])
        items.append({"rec": r, "robot": robot, "scene": scene,
                      "p": gen._prompt(build_prompt(r["command"], robot, scene, None, **cfg["prompt"])),
                      "schema": json_schema(robot, scene), "errors": [], "out": None, "attempts": 0})
    t1 = time.time()
    todo = items
    for _ in range(1 + d.get("retries", 1)):
        progs = gen.llm.generate([it["p"] for it in todo], [gen._json_params(it["schema"], 1) for it in todo],
                                 use_tqdm=False, lora_request=gen.lora)
        nxt = []
        for it, o in zip(todo, progs):
            text = o.outputs[0].text
            p = parse_program(text)
            errs = ["unparseable"] if p is None else validate(p, it["robot"], it["scene"])
            it["attempts"] += 1
            it["out"] = {"reasoning": "", "text": text, "n_prompt_tokens": len(o.prompt_token_ids),
                         "n_reason_tokens": 0, "n_program_tokens": len(o.outputs[0].token_ids),
                         "program": None if errs else p.to_json()}
            if errs:
                it["errors"] += errs
                nxt.append(it)
        todo = nxt
        if not todo:
            break
    t_gen = time.time() - t1
    rows = [{"task_id": it["rec"]["task_id"], "family": it["rec"]["family"], "sample": 0, "attempts": it["attempts"],
             "valid": it["out"]["program"] is not None, "errors": sorted(set(it["errors"])), **it["out"],
             "error": ",".join(sorted(set(it["errors"]))) if it["out"]["program"] is None else None,
             "model": b["model_id"], "revision": b["revision"], "adapter": a.adapter, "t_load_s": t_load,
             "t_gen_s": t_gen} for it in items]
    write_jsonl(rows, Path(a.out))
    print(json.dumps({"n": len(rows), "valid": sum(r["valid"] for r in rows) / max(len(rows), 1),
                      "t_load_s": t_load, "t_gen_s": t_gen}), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("split").set_defaults(fn=cmd_split)
    sub.add_parser("nn").set_defaults(fn=cmd_nn)
    g = sub.add_parser("gen")
    g.set_defaults(fn=cmd_gen)
    g.add_argument("--config", required=True)
    g.add_argument("--adapter", required=True)
    g.add_argument("--prompts", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--temperature", type=float, default=0.0)  # greedy, as the SFT3 heldout programs
    g.add_argument("--max-len", type=int, default=40960)  # sft2_gen_modal MAX_LEN
    g.add_argument("--max-seqs", type=int, default=256)
    sub.add_parser("compare").set_defaults(fn=cmd_compare)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
