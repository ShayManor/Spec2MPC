"""Executor server for the RoboLab run: SFT3 (LoRA run/best) on the Qwen3.8-27B FP8 checkpoint, one 48 GB GPU.

Decoding as the SFT3 evaluation (scripts/v2/sft2_gen_modal.py, sfthr.py gen): no-think prompt, guided JSON, greedy,
one retry, compact prompt with docs. The FP8 base replaces bf16 so the 27B fits one A40 beside the simulator GPU.
usage: python serve_executor.py --model <fp8 snapshot dir> --adapter <run/best dir> [--port 8700]
"""
import argparse

import yaml

from spec2mpc.executor.server import main

if __name__ == "__main__":  # vLLM spawns its engine process, which re-imports this module
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/v2/executor.yaml")
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8700)
    p.add_argument("--max-model-len", type=int, default=32768)
    p.add_argument("--gpu-util", type=float, default=0.92)  # lower when the simulator shares the GPU
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config))
    cfg["backbone"].update(model_id=a.model, revision=None)
    cfg["prompt"] = {"docs": True, "n_examples": 0, "compact": True}  # sft3.yaml
    cfg["decode"].update(think=False, max_program_tokens=6144, temperature=0.0, n_samples=1, retries=1)
    cfg["vllm"].update(max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_util, max_num_seqs=4,
                       gdn_prefill_backend="triton")
    cfg["server"].update(host=a.host, port=a.port)
    main(cfg, a.adapter)
