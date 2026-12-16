"""RL-NEWARM eval generation node: spec2mpc.executor.grpo_nodes.gen_node (HF greedy on GB10, one process per node).

  python scripts/v2/rlnewarm_gen.py CONFIG ADAPTER PROMPTS OUT_DIR NODE_INDEX N_NODES
"""
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from spec2mpc.executor.grpo_nodes import gen_node  # noqa: E402

c, ad, pr, od, k, n = sys.argv[1:7]
gen_node(yaml.safe_load(Path(c).read_text()), ad, pr, od, int(k), int(n))
