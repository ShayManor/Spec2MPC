"""VLA3 glue: demo chunks with the done flag, openpi norm stats, and the eval's chunk source."""
import json

import numpy as np

from spec2mpc.baselines.vla_v2 import closed_loop as CL
from spec2mpc.baselines.vla_v2 import npz_train as NT
from spec2mpc.baselines.vla_v2.dataset import ACTION_DIM, HORIZON, STATE_DIM, compute_stats


def _demo(d, name, T, nq=3, nu=2, done_from=None):
    ep = d / "episodes"
    ep.mkdir(parents=True, exist_ok=True)
    done = np.zeros(T, bool)
    if done_from is not None:
        done[done_from:] = True
    np.savez(ep / f"{name}.npz", state=np.arange(T * nq, dtype=np.float32).reshape(T, nq),
             actions=np.arange(T * nu, dtype=np.float32).reshape(T, nu), done=done)
    np.save(ep / f"{name}.img.npy", np.full((T, 4, 4, 3), 7, np.uint8))
    (ep / f"{name}.json").write_text(json.dumps({"task_id": name, "kept": True, "embodiment": "rover2d/rover2d",
                                                 "family": "rover2d", "prompt": f"rover2d rover2d: go {name}",
                                                 "n_frames": T}))


def test_frame_every():
    assert CL.frame_every(0.05) == 1 and CL.frame_every(0.01) == 5 and CL.frame_every(0.002) == 25
    assert CL.frame_every(0.1) == 1


def test_chunks_pad_past_end_and_done_dim(tmp_path):
    _demo(tmp_path, "a", 5, done_from=3)
    _demo(tmp_path, "b", 12)
    stats = compute_stats(tmp_path)
    ds = NT.NpzChunks(tmp_path, stats)
    assert len(ds) == 17
    x = ds[3]  # episode a, frame 3: actions 3, 4, then frame 4 repeated
    assert x["actions"].shape == (HORIZON, ACTION_DIM) and x["state"].shape == (STATE_DIM,)
    assert np.all(x["actions"][:, NT.DONE_DIM] == 1.0)
    assert np.allclose(x["actions"][2:], x["actions"][1])
    assert x["image"].shape == (4, 4, 3) and x["prompt"] == "rover2d rover2d: go a"
    y = ds[5]  # episode b, frame 0
    assert y["prompt"].endswith("go b") and np.all(y["actions"][:, NT.DONE_DIM] == 0.0)
    ns = NT.norm_stats(ds)["norm_stats"]
    assert ns["actions"]["q01"][NT.DONE_DIM] == 0.0 and ns["actions"]["q99"][NT.DONE_DIM] == 1.0
    assert len(ns["state"]["q01"]) == STATE_DIM


class _Pol:
    def __init__(self, a):
        self.a, self.n = a, 0

    def infer(self, obs):
        self.n += 1
        assert obs["observation/state"].shape == (STATE_DIM,) and obs["prompt"].startswith("rover2d rover2d:")
        return {"actions": self.a}


def test_chunk_source_denormalizes_and_reads_done():
    class R:
        family, name = "rover2d", "rover2d"
    stats = {"rover2d/rover2d": {"nq": 2, "nu": 2, "state_mean": [0, 0], "state_std": [1, 1], "act_mean": [1.0, -1.0],
                                 "act_std": [2.0, 0.5]}}
    a = np.zeros((HORIZON, ACTION_DIM), np.float32)
    a[:, 0], a[:, 1] = 1.0, 2.0
    a[3:, NT.DONE_DIM] = 0.9
    pol = _Pol(a)
    src = CL._Chunks(pol, stats, R(), "go", n_exec=5)
    out = [src.next(np.zeros((4, 4, 3), np.uint8), np.zeros(2)) for _ in range(6)]
    assert pol.n == 2  # a new chunk every n_exec frames
    assert np.allclose(out[0][0], [3.0, 0.0])
    assert [d for _, d in out[:5]] == [False, False, False, True, True]
