"""few_shot baseline on the SFT3 heldout prompts: base Qwen3.8-27B (no adapter) with K retrieved in-prompt examples.

Retrieval as scripts/v2/base_nn_retrieval.py: command-text embedding (configs/text/default.yaml encoder, frozen),
same robot family, nearest K labels of the SFT3 train set (data/v2/sft3/train.jsonl, no heldout id). Each example is
rendered in the format of the hand-written in-prompt examples (spec2mpc/executor/prompt.py examples_text: robot,
entity ids, command, program JSON) and appended to the system prompt under "examples", where build_prompt puts them.

Prompt and decoding follow the zero_shot bars of sft3_compare.py: arm as EVAL2 zero_shot (configs/v2/executor.yaml:
docs, full scene, reasoning then guided JSON), non-arm as EVAL3 zero_shot (~/languagespec-ops/sft2/sft2.yaml: docs,
compact scene, no reasoning). Greedy, one sample, one retry for invalid outputs, one vLLM engine for both groups.
Runs through the executor budget guard; the function timeout bounds the cost.

Usage: PYTHONPATH=. .venv/bin/python scripts/v2/few_shot_gen_modal.py --dry   (retrieval + prompt token stats)
       PYTHONPATH=. ~/.local/bin/uv run --with modal --with pyyaml modal run scripts/v2/few_shot_gen_modal.py::generate \
           --hours 0.6 --cap 94.0
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from spec2mpc.executor.modal_app import ROOT  # noqa: E402 (repo root locally, / in the container)
D = ROOT / "data" / "v2" / "sft3"
PROMPTS, TRAIN, HELD = D / "heldout_prompts.jsonl", D / "train.jsonl", D / "heldout_ids.txt"
PROGRAMS = D / "programs_few_shot.jsonl"
CFG_ARM, CFG_NONARM = ROOT / "configs/v2/executor.yaml", Path("~/languagespec-ops/sft2/sft2.yaml").expanduser()
K = 4
MAX_LEN = 40960
GPU = "H100"
VLLM_EXTRA = {"gdn_prefill_backend": "triton"}  # as sft2_gen_modal.py
MAX_SEQS = 256


def render_example(i: int, t: dict) -> str:
    # one retrieved label in the examples_text format; numbered entities "<name>:<i>" share one line
    from spec2mpc.core import from_jsonable

    robot, scene = from_jsonable(t["robot"]), from_jsonable(t["scene"])
    ents, groups = [], {}
    for e in scene.entities:
        m = re.fullmatch(r"(.+):(\d+)", e.id)
        if m:
            key = (m.group(1), e.kind, e.label)
            if key not in groups:
                groups[key] = 0
                ents.append(key)
            groups[key] += 1
        else:
            ents.append(f"{e.id} [{e.kind}] label={e.label!r}" + (f" parent={e.parent}" if e.parent else ""))
    ents = [e if isinstance(e, str) else f"{e[0]}:<i> [{e[1]}] label={e[2]!r} x{groups[e]}" for e in ents]
    prog = json.dumps(t["program"], separators=(",", ":"))
    return (f"example {i + 1}\nrobot: {robot.name} (family {robot.family}; frames: {', '.join(robot.frames)})\n"
            f"entities: {'; '.join(ents)}\ncommand: {t['command']}\noutput: {prog}")


def retrieve(k: int = K, prompts: Path = PROMPTS, exclude: tuple[str, ...] = (), any_family: bool = False) -> list[dict]:
    # heldout prompt records with "examples" (text) and "examples_ids"; exclude: robot names left out of the pool;
    # any_family: nearest labels of any family (a held-out family has none of its own)
    from omegaconf import OmegaConf

    from spec2mpc.text.encoder import make_text_encoder

    held = set(HELD.read_text().split())
    train = [json.loads(l) for l in TRAIN.read_text().splitlines() if l.strip()]
    train = [t for t in train if t["robot"]["name"] not in exclude]
    recs = [json.loads(l) for l in Path(prompts).read_text().splitlines() if l.strip()]
    assert not held & {t["task_id"] for t in train}, "heldout id in the example pool"
    enc = make_text_encoder(OmegaConf.load(ROOT / "configs/text/default.yaml"))
    et, ev = enc.encode([t["command"] for t in train]), enc.encode([r["command"] for r in recs])  # [Nt, D], [Nv, D]
    sim = ev @ et.T  # [Nv, Nt] cosine
    for i, r in enumerate(recs):
        same = sorted((j for j, t in enumerate(train) if any_family or t["family"] == r["family"]), key=lambda j: -float(sim[i, j]))
        nn = same[:k]
        r["examples"] = "\n\n".join(render_example(n, train[j]) for n, j in enumerate(nn))
        r["examples_ids"] = [train[j]["task_id"] for j in nn]
        r["examples_sim"] = [float(sim[i, j]) for j in nn]
    return recs


def prompt_kw(family: str, cfgs: dict) -> tuple[dict, bool, int]:
    c = cfgs["arm" if family == "arm" else "nonarm"]
    return c["prompt"], c["decode"].get("think", True), c["decode"]["max_program_tokens"]


def messages(r: dict, cfgs: dict) -> list[dict]:
    from spec2mpc.core import from_jsonable
    from spec2mpc.executor.prompt import build_prompt

    msgs = build_prompt(r["command"], from_jsonable(r["robot"]), from_jsonable(r["scene"]), None,
                        **prompt_kw(r["family"], cfgs)[0])
    msgs[0]["content"][0]["text"] += "\n\nexamples\n" + r["examples"]
    return msgs


try:
    from spec2mpc.executor.modal_app import VOL_DIR, app, image, log_cost, reserve, vol
except ImportError:  # --dry without modal
    app = None

if app is not None:
    @app.function(image=image, gpu=GPU, timeout=3600, volumes={VOL_DIR: vol})
    def few_shot_generate(cfgs: dict, recs: list[dict], out_name: str = "programs_few_shot.jsonl") -> list[dict]:
        import os

        os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
        from vllm import SamplingParams

        from spec2mpc.core import from_jsonable
        from spec2mpc.executor.decode import THINK_CLOSE, VLLMGenerator, parse_program
        from spec2mpc.program import json_schema, validate

        b, d = cfgs["arm"]["backbone"], cfgs["arm"]["decode"]
        t0 = time.time()
        gen = VLLMGenerator(b["model_id"], b["revision"], d["max_reasoning_tokens"], d["max_program_tokens"], 0.0,
                            None, **{**cfgs["arm"].get("vllm", {}), **VLLM_EXTRA, "max_num_seqs": MAX_SEQS,
                                     "max_model_len": MAX_LEN})
        t_load = time.time() - t0
        rows: list[dict] = []
        for grp in ("nonarm", "arm"):
            t1 = time.time()
            _, gen.think, gen.max_program_tokens = prompt_kw("arm" if grp == "arm" else "x", cfgs)
            items = []
            for r in recs:
                if (r["family"] == "arm") != (grp == "arm"):
                    continue
                robot, scene = from_jsonable(r["robot"]), from_jsonable(r["scene"])
                items.append({"rec": r, "robot": robot, "scene": scene, "p": gen._prompt(messages(r, cfgs)),
                              "schema": json_schema(robot, scene), "errors": [], "out": None, "attempts": 0})
            todo = items
            for _ in range(1 + d.get("retries", 1)):  # retry invalid outputs once, as VLMExecutor does
                if gen.think:
                    think = gen.llm.generate([it["p"] for it in todo],
                                             SamplingParams(n=1, temperature=0.0, stop=[THINK_CLOSE],
                                                            max_tokens=d["max_reasoning_tokens"]), use_tqdm=False)
                    reasons = [o.outputs[0].text.split(THINK_CLOSE)[0] for o in think]
                    conts = [dict(it["p"], prompt=f"{it['p']['prompt']}{r}\n{THINK_CLOSE}\n\n")
                             for it, r in zip(todo, reasons)]
                else:
                    think, reasons, conts = [None] * len(todo), [""] * len(todo), [it["p"] for it in todo]
                progs = gen.llm.generate(conts, [gen._json_params(it["schema"], 1) for it in todo], use_tqdm=False)
                nxt = []
                for it, th, r, o in zip(todo, think, reasons, progs):
                    text = o.outputs[0].text
                    p = parse_program(text)
                    errs = ["unparseable"] if p is None else validate(p, it["robot"], it["scene"])
                    it["attempts"] += 1
                    it["out"] = {"reasoning": r.strip(), "text": text,
                                 "n_prompt_tokens": len(th.prompt_token_ids if th is not None else o.prompt_token_ids),
                                 "n_reason_tokens": 0 if th is None else len(th.outputs[0].token_ids),
                                 "n_program_tokens": len(o.outputs[0].token_ids),
                                 "program": None if errs else p.to_json()}
                    if errs:
                        it["errors"] += errs
                        nxt.append(it)
                todo = nxt
                if not todo:
                    break
            t_gen = time.time() - t1
            rows += [{"task_id": it["rec"]["task_id"], "family": it["rec"]["family"], "sample": 0,
                      "attempts": it["attempts"], "valid": it["out"]["program"] is not None,
                      "errors": sorted(set(it["errors"])), **it["out"],
                      "error": ",".join(sorted(set(it["errors"]))) if it["out"]["program"] is None else None,
                      "model": b["model_id"], "revision": b["revision"], "adapter": None,
                      "examples_ids": it["rec"]["examples_ids"], "t_load_s": t_load, "t_gen_s": t_gen}
                     for it in items]
            Path(f"{VOL_DIR}/few_shot").mkdir(parents=True, exist_ok=True)  # partial results survive a timeout
            Path(f"{VOL_DIR}/few_shot/{out_name}").write_text("".join(json.dumps(r) + "\n" for r in rows))
            vol.commit()
        return rows

    @app.local_entrypoint()
    def generate(hours: float = 0.6, cap: float = 94.0, limit: int = 0, prompts: str = "", exclude: str = "",
                 out: str = "", run_name: str = "few_shot_gen", any_family: bool = False) -> None:
        # SFT-HR: --prompts data/v2/sfthr/eval_prompts.jsonl --exclude ur5e,spot --out .../programs_few_shot_hr.jsonl
        import yaml

        cfgs = {"arm": yaml.safe_load(CFG_ARM.read_text()), "nonarm": yaml.safe_load(CFG_NONARM.read_text())}
        recs = retrieve(K, Path(prompts) if prompts else PROMPTS, tuple(x for x in exclude.split(",") if x),
                        any_family)
        dst = Path(out) if out else PROGRAMS
        recs = recs[:limit] if limit else recs
        mc = cfgs["arm"]["modal"]
        rate = mc["usd_per_gpu_hour"][GPU] + mc["usd_per_cpu_hour"]
        run = reserve(run_name, rate * hours * mc["margin"], cap, ROOT / mc["budget_path"], f"1x{GPU} <= {hours} h")
        t0 = time.time()
        try:
            rows = few_shot_generate.with_options(timeout=int(hours * 3600)).remote(cfgs, recs, dst.name)
        finally:
            el = time.time() - t0
            log_cost(run, rate * el / 3600 * mc["margin"], "final", f"measured {el:.0f} s", ROOT / mc["budget_path"])
        dst.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(json.dumps({"n": len(rows), "valid": sum(r["valid"] for r in rows), "wall_s": el}, indent=1))


def dry() -> None:
    # retrieval plus prompt token stats with the local tokenizer (no GPU)
    import yaml
    from transformers import AutoTokenizer

    cfgs = {"arm": yaml.safe_load(CFG_ARM.read_text()), "nonarm": yaml.safe_load(CFG_NONARM.read_text())}
    b = cfgs["arm"]["backbone"]
    tok = AutoTokenizer.from_pretrained(b["model_id"], revision=b["revision"])
    recs = retrieve()
    stats: dict[str, list[int]] = {}
    for r in recs:
        m = messages(r, cfgs)
        chat = [{"role": x["role"], "content": "\n\n".join(p["text"] for p in x["content"])} for x in m]
        stats.setdefault(r["family"], []).append(len(tok(tok.apply_chat_template(chat, tokenize=False))["input_ids"]))
    allv = sorted(v for vs in stats.values() for v in vs)
    for f, vs in sorted(stats.items()) + [("all", allv)]:
        vs = sorted(vs)
        print(f"{f:12s} n={len(vs)} min={vs[0]} median={vs[len(vs) // 2]} p95={vs[int(len(vs) * .95)]} max={vs[-1]} "
              f"sum={sum(vs)}")
    print("sim min/median", min(s for r in recs for s in r["examples_sim"]),
          sorted(r["examples_sim"][0] for r in recs)[len(recs) // 2])
    print(messages(recs[0], cfgs)[0]["content"][0]["text"][-1500:])


if __name__ == "__main__":
    import sys

    if "--dry" in sys.argv:
        dry()
