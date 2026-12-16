"""RL-NEWARM policy node: spec2mpc.executor.grpo_nodes.policy_node on a yaml config (one process per policy node).

  python scripts/v2/rlnewarm_grpo.py CONFIG NODE_INDEX N_POLICY_NODES
"""
import faulthandler
import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from spec2mpc.executor.grpo_nodes import policy_node  # noqa: E402

if os.environ.get("RLNA_TRACE"):  # all-thread stacks every N s, to find where a node stalls
    faulthandler.dump_traceback_later(int(os.environ["RLNA_TRACE"]), repeat=True,
                                      file=open(os.environ.get("RLNA_TRACE_FILE", "/dev/stderr"), "a"))
cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
policy_node(cfg, int(sys.argv[2]), int(sys.argv[3]))
