"""Baseline A: pi0.5 (openpi) fine-tuned on oracle-program demos, run as an action-chunk executor under the
orchestrator. record: demos; dataset: multi-embodiment layout and LeRobot dataset; executor: VLAExecutor;
modal_train: openpi config, training, HF checkpoint sync."""
from spec2mpc.baselines.vla_v2.executor import RemotePolicy, VLAChunks, VLAExecutor, load_executor

__all__ = ["RemotePolicy", "VLAChunks", "VLAExecutor", "load_executor"]
