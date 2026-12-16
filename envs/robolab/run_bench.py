"""RoboLab-120 with the full system: orchestrator (OpenAI agent) -> executor server (SFT3) -> sampling MPC on the
Menagerie Panda replica -> RoboLab worker (Isaac Sim, envs/robolab/robolab_worker.py). Runs in the project venv.

One episode per task (seed 0), resumable: tasks already in <run-dir>/robolab/<executor>.jsonl are skipped.
Per task it also writes <run-dir>/trace/<task>.json (commands, statuses, programs, perception, timing) and
downscaled camera frames <run-dir>/frames/<task>/<k>.jpg for inspection. OpenAI spend is logged per request to
--ledger and the run stops before it would cross --cap-usd.
usage: python run_bench.py --tasks BananaInBowlTask ... --run-dir R --port 8766 --executor-url http://127.0.0.1:8700
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

from spec2mpc.bench.client import run_episode
from spec2mpc.bench.robolab import BENCH, FINGER_OPEN_M, RoboLabWorker, RoboLabWorkerEnv
from spec2mpc.core import Scene
from spec2mpc.orchestrator.agent import DONE, SYSTEM, OpenAIAgent

USD_IN, USD_CACHED, USD_OUT = 2.0e-6, 0.10e-6, 10.0e-6  # gpt-6.1-sol per token (scripts/v2/frontier_gen.py)
STOP = set("a an the and or of to in on into onto from with at by for up down out off it its them they this that "
           "these those there here then than all both each any some one two three four five six first second third "
           "put place pick grab take move set lift push pull open close stack sort turn flip rotate drop insert "
           "leave keep make get give hand bring other others another same different left right front back behind "
           "next near top bottom middle side away together inside outside over under between only every table counter "
           "surface".split())
# what the executor does with a command, added to the orchestrator prompt of this bench only
SYSTEM_BENCH = SYSTEM + """
Each command starts with the hand open, so an object held from an earlier command is dropped. A command that puts an \
object somewhere includes picking it up: send it as one whole command, and send a separate pick command only when the \
goal is just to pick."""


class CapReached(RuntimeError):
    pass


class CostLedger:
    """OpenAI spend: one row per response from r.usage; refuses a request that could cross the cap."""

    def __init__(self, path: Path, cap: float, worst_usd: float):
        self.path, self.cap, self.worst = Path(path), cap, worst_usd
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.spent = sum(json.loads(x)["usd"] for x in self.path.read_text().splitlines() if x.strip()) \
            if self.path.exists() else 0.0
        # exists while a request is in flight; LEDGER_TAG keeps concurrent shards off each other's marker
        self.pending = Path(f"{self.path}.pending{os.environ.get('LEDGER_TAG', '')}")
        if self.pending.exists():  # a killed or failed request may have been billed: count its worst case
            self._row({"ts": time.time(), "task": "lost request", "usd": worst_usd})
            self.pending.unlink()

    def _row(self, row: dict) -> None:
        self.spent += row["usd"]
        with self.path.open("a") as f:
            f.write(json.dumps({**row, "total_usd": round(self.spent, 6)}) + "\n")

    def wrap(self, client, task: list[str]):
        create = client.responses.create

        def logged(**kw):
            if self.spent + self.worst > self.cap:
                raise CapReached(f"OpenAI spend {self.spent:.2f} + worst case {self.worst:.2f} > cap {self.cap}")
            self.pending.touch()
            r = create(**kw)
            u = r.usage
            cached = getattr(getattr(u, "input_tokens_details", None), "cached_tokens", 0) or 0
            usd = (u.input_tokens - cached) * USD_IN + cached * USD_CACHED + u.output_tokens * USD_OUT
            self._row({"ts": time.time(), "task": task[0], "model": r.model, "input": u.input_tokens,
                       "cached": cached, "output": u.output_tokens, "usd": usd})
            self.pending.unlink()
            return r

        client.responses.create = logged
        return client


COLORS = set("red orange yellow green blue purple violet pink white black gray grey brown silver gold beige tan "
              "cyan magenta".split())


def goal_labels(goal: str) -> list[str]:
    # open-vocabulary detector queries: the default list plus the content words of the goal text, plus each color
    # word joined to the next content word after it ("yellow block"), or the last one before it ("the block that is
    # green"); OWLv2 scores color-plus-noun queries higher
    from spec2mpc.perception.v2.image_stack import DEFAULT_LABELS

    words = [w for w in re.findall(r"[a-z]+", goal.lower()) if w not in STOP and len(w) > 2]
    words = [w[:-1] if w.endswith("s") and not w.endswith("ss") else w for w in words]  # plural -> singular
    nouns = [(i, w) for i, w in enumerate(words) if w not in COLORS]
    phrases = [f"{w} {n}" for i, w in enumerate(words) if w in COLORS
               for n in [next((x for j, x in nouns if j > i), None) or next((x for j, x in nouns[::-1] if j < i), None)]
               if n]
    return list(dict.fromkeys(DEFAULT_LABELS + words + phrases))


class Recorder:
    """Perception, agent, and executor wrappers that record one task's trace and frames."""

    def __init__(self, run_dir: Path, task: str, labels: list[str], bench: RoboLabWorkerEnv, save_obs: bool = False,
                 occ_max: int | None = None, prefer: bool = False, color_check: bool = False,
                 keep_hold: bool = False, reach: bool = False):
        self.frames = run_dir / "frames" / task
        self.frames.mkdir(parents=True, exist_ok=True)
        self.obs_dir = run_dir / "obs" / task if save_obs else None  # full RGB-D per perceived frame, for diagnostics
        self.labels, self.bench = labels, bench
        self.trace: dict = {"task": task, "labels": labels, "commands": [], "programs": [], "perception": [],
                            "t_perceive_s": 0.0, "t_executor_s": 0.0, "t_agent_s": 0.0}
        self.n = 0
        self.prev: list = []  # last frame's perceived entities
        self.tracks = Tracks()
        if occ_max is not None:
            self.tracks.OCC_MAX = occ_max
        self.held = Held()
        from spec2mpc.perception.v2.image_stack import DEFAULT_LABELS

        self.prefer = [x for x in labels if x not in DEFAULT_LABELS and x not in COLORS] if prefer else None
        self.color_check, self.keep_hold, self.reach = color_check, keep_hold, reach
        self.refs: set[str] = set()  # objects the current program references: the only ones the occlusion hold keeps

    def perceive(self, obs, robot) -> Scene:
        from PIL import Image

        from spec2mpc.perception.v2 import perceive_images
        from spec2mpc.robots.v2 import robot_frames_as_entities

        t0 = time.time()
        rgb = np.ascontiguousarray(obs.rgb)
        depth = self_mask(np.asarray(obs.depth), obs.K, obs.cam_pose, robot, obs.qpos)  # the robot is no object
        s = perceive_images(rgb, depth, obs.K, obs.cam_pose, self.labels, t_s=obs.t_s, prefer=self.prefer,
                            color_check=self.color_check)
        last = {i: v[1][0] for i, v in self.held.seen.items()  # referenced tracks still at their last detected pose
                if i in self.tracks.pos and i in self.refs and np.linalg.norm(self.tracks.pos[i] - v[1][0].pose[:3]) < 0.01}
        occ = occluded(last, obs.depth, depth, obs.K, obs.cam_pose)
        s = Scene(self.tracks.assign(s.entities, occ), s.image, s.t_s)  # ids stable across frames
        objs = [e for e in s.entities if e.kind == "object"]  # detections, for the trace
        s = Scene(self.held.update(s.entities, getattr(self.bench, "steps", None) or [], obs.t_s, self.tracks),
                  s.image, s.t_s)
        self.trace["t_perceive_s"] += time.time() - t0
        self.trace["perception"].append({"t_s": obs.t_s, "objects": [
            {"id": e.id, "pos": np.round(e.pose[:3], 3).tolist(), "extent": np.round(e.extent, 3).tolist()}
            for e in objs]})
        if occ - {e.id for e in objs}:  # missed while covered; kept at the last detected pose if in tracks.hidden
            self.trace["perception"][-1]["occluded"] = sorted(occ - {e.id for e in objs})
        if self.held.id is not None:  # held object: pose propagated with the hand
            self.trace["perception"][-1]["held"] = {"id": self.held.id, "pos": np.round(
                next(e.pose[:3] for e in s.entities if e.id == self.held.id), 3).tolist()}
        Image.fromarray(rgb).resize((rgb.shape[1] // 4, rgb.shape[0] // 4)).save(self.frames / f"{self.n:04d}.jpg")
        if self.obs_dir is not None:
            self.obs_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self.obs_dir / f"{self.n:04d}.npz", rgb=rgb, depth=np.asarray(obs.depth, np.float16),
                                K=obs.K, cam_pose=obs.cam_pose, qpos=obs.qpos, t_s=obs.t_s)
        if self.n == 0:  # frame check: RoboLab body positions against the replica's at the same joint angles
            self.trace["bodies"] = {"robolab": self.bench.worker.call("bodies"), "replica": replica_bodies(robot, obs.qpos)}
        self.n += 1
        # one-frame track hold (as the MPC env's track_hold_s): an entity missed in this frame keeps last frame's pose
        ids = {e.id for e in s.entities}
        hidden = [e for i in sorted(self.tracks.hidden - ids) for e in self.held.seen[i][1]]  # occluded: last pose
        s = Scene(s.entities + hidden, s.image, s.t_s)
        ids |= {e.id for e in hidden}
        held = [e for e in self.prev if e.id not in ids]
        self.prev = s.entities
        return Scene(s.entities + held + robot_frames_as_entities(robot, obs.qpos), rgb, obs.t_s)

    def agent(self, inner):
        rec = self

        class A:
            def next(self, goal, image, history):
                if rec.bench.done:  # the benchmark ended the episode: no more commands
                    return DONE
                t0 = time.time()
                c = inner.next(goal, image, history)
                rec.trace["t_agent_s"] += time.time() - t0
                rec.trace["commands"].append(c)
                return c

        return A()

    def post(self, url: str, payload: dict):
        from spec2mpc.orchestrator.loop import _urllib_post

        # the executor's training and eval prompts are text only, list the robot frames first and have no grasp entities
        sc = payload["scene"]
        ents = sorted((e for e in sc["entities"] if e["kind"] != "grasp"), key=lambda e: e["kind"] != "robot_frame")
        payload["scene"] = dict(sc, image=None, entities=ents)
        t0 = time.time()
        code, body = _urllib_post(url, payload)
        self.trace["t_executor_s"] += time.time() - t0
        self.trace["programs"].append({"command": payload.get("command"), "code": code,
                                       "program": body.get("program"), "error": body.get("error"),
                                       "message": body.get("message")})
        prog = body.get("program") or {}
        self.refs = {a.split("/")[0] for st in prog.get("stages", []) for t in st["terms"] + [st["until"]]
                     for a in t.get("args", [])}
        if self.keep_hold and self.held.id is not None:  # holding: the command does not start by opening the hand
            self.trace["programs"][-1]["kept_closed"] = keep_closed(prog)
        if self.reach:  # P4: stages that move to a pose_to target end on reaching it
            self.trace["programs"][-1]["reached"] = until_reached(prog)
        return code, body


def keep_closed(prog: dict) -> int:
    # program dict with an object already held: "gripper open" before the first "gripper close" stage (the
    # executor's pick template opens first) becomes "gripper close"; with no close stage, all but the last stage.
    # Returns the number of terms changed
    st = prog.get("stages", [])
    grip = [[t for t in s["terms"] if t["type"] == "gripper"] for s in st]
    first = next((k for k, g in enumerate(grip) if any(t["args"][:1] == ["close"] for t in g)), len(st) - 1)
    n = 0
    for g in grip[:first]:
        for t in g:
            if t["args"][:1] == ["open"]:
                t["args"], n = ["close"] + t["args"][1:], n + 1
    return n


def until_reached(prog: dict, factor: float = 1.5, tol_m: float = 0.015, min_s: float = 0.5) -> int:
    # P4: a timeout stage with a pose_to and no gripper change ends when the pose_to target (offsets included) is
    # within tol_m, or at factor x its timeout. Stages that open or close the hand keep their timeout, since the
    # hand needs it. Returns the number of stages changed
    n, grip = 0, None
    for s in prog.get("stages", []):
        g = next((t["args"][0] for t in s["terms"] if t["type"] == "gripper"), grip)
        pose = next((t for t in s["terms"] if t["type"] == "pose_to"), None)
        if s["until"]["type"] == "timeout" and pose is not None and g == grip:
            off = {k: v for k, v in pose["params"].items() if k in ("x_offset_m", "y_offset_m", "z_offset_m")}
            s["until"] = {"type": "reached", "args": list(pose["args"][:2]), "params": {
                "t_s": factor * float(s["until"]["params"].get("t_s", 0.0)), "tol_m": tol_m, "min_s": min_s, **off}}
            n += 1
        grip = g
    return n


class FixedAgent:
    """Replays a fixed command list (no OpenAI call): a diagnostic of the executor and MPC, not a RoboLab score."""

    def __init__(self, commands: list[str]):
        self.commands = list(commands)

    def next(self, goal, image, history) -> str:
        return self.commands[len(history)] if len(history) < len(self.commands) else DONE


class Tracks:
    """Stable entity ids across frames: each frame's detections (ids by detection order) are matched to the existing
    tracks by position within a class, nearest pairs first, and keep the track's id and label. Hysteresis: a track
    also keeps a detection whose class changed if it is within CROSS_M, a new id is made only for a detection
    farther than GATE_M from every free track of its class, and a missed track keeps its id for MISS_MAX frames.
    Re-acquisition: a track missed in the last frame(s) also takes a detection of another class within REACQ_M of its
    last position (an object back after a short miss, e.g. under the gripper, moved and renamed by the detector).
    A track's label is the class it was detected as most often (the first one on a tie).
    Occlusion: a missed track whose id is in `occluded` (its footprint covered by the arm or a nearer surface) is
    hidden, not missed, for up to OCC_MAX frames in a row (about 1 s each); `hidden` lists this frame's hidden tracks.
    Duplicates: an unmatched detection within DUP_M of a named detection of its class in the same frame (two boxes on
    one object) is dropped instead of starting a track that could take the object's id in a later frame."""

    GATE_M, CROSS_M, MISS_MAX, REACQ_M, OCC_MAX, DUP_M = 0.15, 0.03, 4, 0.08, 20, 0.01

    def __init__(self):
        self.pos: dict[str, np.ndarray] = {}  # track id -> last position [3]
        self.label: dict[str, str] = {}
        self.votes: dict[str, dict[str, int]] = {}  # track id -> detections per label, in first-seen order
        self.miss: dict[str, int] = {}  # frames since the track was last detected
        self.count: dict[str, int] = {}  # class -> next unused index
        self.occ: dict[str, int] = {}  # frames in a row a track has been hidden
        self.hidden: set[str] = set()

    @staticmethod
    def _cls(i: str) -> str:
        return i.rsplit("_", 1)[0]

    def assign(self, entities: list, occluded: set[str] = frozenset()) -> list:
        from spec2mpc.core.types import Entity

        objs = [e for e in entities if e.kind == "object" and e.parent is None]
        pairs = []
        for k, e in enumerate(objs):
            for t, p in self.pos.items():
                dist = float(np.linalg.norm(e.pose[:3] - p))
                cross = self.REACQ_M if self.miss.get(t, 0) > 0 else self.CROSS_M
                if dist < (self.GATE_M if self._cls(t) == self._cls(e.id) else cross):
                    pairs.append((dist, k, t))
        name: dict[int, str] = {}
        for _, k, t in sorted(pairs):
            if k not in name and t not in name.values():
                name[k] = t
        drop = set()
        for k, e in enumerate(objs):
            if k not in name:
                c = self._cls(e.id)
                if any(self._cls(objs[j].id) == c and np.linalg.norm(objs[j].pose[:3] - e.pose[:3]) < self.DUP_M
                       for j in name):
                    drop.add(k)
                    continue
                n = self.count.get(c, 0)
                while f"{c}_{n}" in self.pos:
                    n += 1
                name[k], self.count[c] = f"{c}_{n}", n + 1
                self.label[name[k]] = e.label
        self.hidden = set()
        for t in list(self.pos):
            if t in occluded and t not in name.values() and self.occ.get(t, 0) < self.OCC_MAX:
                self.occ[t] = self.occ.get(t, 0) + 1
                self.hidden.add(t)
                continue
            self.miss[t] = self.miss.get(t, 0) + 1
            if self.miss[t] > self.MISS_MAX:
                del self.pos[t], self.miss[t]
        gone = {objs[k].id for k in drop}
        objs = [e for k, e in enumerate(objs) if k not in drop]
        name = {i: name[k] for i, k in enumerate(k for k in range(len(objs) + len(drop)) if k not in drop)}
        entities = [e for e in entities if e.id not in gone and e.parent not in gone]
        for k, e in enumerate(objs):
            self.pos[name[k]], self.miss[name[k]], self.occ[name[k]] = e.pose[:3].copy(), 0, 0
            v = self.votes.setdefault(name[k], {})
            v[e.label] = v.get(e.label, 0) + 1
            self.label[name[k]] = max(v, key=v.get)
        new = {e.id: name[k] for k, e in enumerate(objs)}

        def rn(i: str | None) -> str | None:  # "<obj>" and "<obj>/grasp_k"
            if i is None:
                return None
            head, _, tail = i.partition("/")
            return new.get(head, head) + ("/" + tail if tail else "")
        return [Entity(rn(e.id), self.label[new[e.id]] if e.id in new else e.label, e.kind, e.pose, e.extent,
                       e.points, rn(e.parent)) for e in entities]


# Occlusion: an object's footprint (its box corners projected into the image) is covered when at least OCC_FRAC of
# its valid raw depth pixels lie more than OCC_M in front of the box's nearest corner, or are robot pixels (removed by
# the self-mask) in front of its farthest corner.
OCC_FRAC, OCC_M = 0.3, 0.03


def occluded(last: dict, raw: np.ndarray, masked: np.ndarray, K: np.ndarray, cam_pose: np.ndarray) -> set[str]:
    # ids of the objects in last (id -> entity) whose footprint is covered in raw [H, W] depth (masked: self_mask(raw))
    from spec2mpc.perception.v2.image_stack import _cam_to_world

    if raw is None or K is None or cam_pose is None:
        return set()
    raw, masked = np.asarray(raw, np.float32), np.asarray(masked, np.float32)
    T = _cam_to_world(np.asarray(cam_pose, dtype=float))
    H, W = raw.shape
    box = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
    out = set()
    for i, e in last.items():
        c = (e.pose[:3] + box * e.extent - T[:3, 3]) @ T[:3, :3]  # corners in the camera frame [8, 3]
        if (c[:, 2] <= 0).any():
            continue
        u, v = K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2], K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2]
        u0, u1 = int(np.clip(np.floor(u.min()), 0, W)), int(np.clip(np.ceil(u.max()), 0, W))
        v0, v1 = int(np.clip(np.floor(v.min()), 0, H)), int(np.clip(np.ceil(v.max()), 0, H))
        r, m = raw[v0:v1, u0:u1], masked[v0:v1, u0:u1]
        ok = np.isfinite(r) & (r > 0)
        cover = ok & ((r < c[:, 2].min() - OCC_M) | (~np.isfinite(m) & (r < c[:, 2].max())))
        if ok.sum() and cover.sum() >= OCC_FRAC * ok.sum():
            out.add(i)
    return out


def _quat_mat(q: np.ndarray) -> np.ndarray:
    # q [4] wxyz -> [3, 3]
    from spec2mpc.bench.robolab import quat_rotate

    return np.stack([quat_rotate(np.asarray(q, float) / np.linalg.norm(q), e) for e in np.eye(3)], 1)


class Held:
    """Held-object persistence. RoboLab's Robotiq finger_joint (live plant state from RoboLabEnv.state(), per step in
    bench.steps) reads 0 open and about pi/4 closed on air. While the finger is commanded closed and has stopped
    short of fully closed, the gripper holds something: of the tracked objects whose box is within NEAR_M of the TCP
    at contact (the hand pose when the close began, or when the object was last detected if later), the
    one whose center is nearest the TCP becomes held; tracks within SAME_M of that distance are duplicates of one
    object, and the one detected most often wins.
    Its entity and grasps then follow the hand rigidly in every frame instead of needing a detection (OWLv2 misses
    objects in the gripper), and detections inside its box are dropped. Released when the finger is commanded open
    or closes fully. Ground-truth object positions in the steps are never read."""

    CLOSED_RAD, FULL_TOL_RAD, STILL_RAD, NEAR_M, SAME_M = np.pi / 4, 0.04, 0.005, 0.03, 0.02

    def __init__(self):
        self.id: str | None = None
        self.rel: list = []  # held entities in the hand frame: (entity, position [3], rotation [3, 3], points [N, 3])
        self.seen: dict[str, tuple[float, list]] = {}  # object id -> (t_s last detected, [object, its grasps])

    @staticmethod
    def _hand(st: dict) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(st["ee"][:3], float), _quat_mat(st["ee"][3:])  # panda_link8 = replica hand, base frame

    def update(self, ents: list, steps: list, t_s: float, tracks: "Tracks") -> list:
        from spec2mpc.core.types import Entity

        for e in ents:
            if e.kind == "object" and e.parent is None:
                self.seen[e.id] = (t_s, [e] + [g for g in ents if g.parent == e.id])
        st = [s for s in steps if s.get("finger") and s.get("ee")]
        if not st:
            return ents
        f, target = st[-1]["finger"][0], st[-1]["finger"][1]
        closed, full = target > 0.5 * self.CLOSED_RAD, f > self.CLOSED_RAD - self.FULL_TOL_RAD
        if self.id is not None and (not closed or full):
            self.id, self.rel = None, []
        if self.id is None and closed and not full and abs(f - st[max(0, len(st) - 3)]["finger"][0]) < self.STILL_RAD:
            k = len(st) - 1  # contact: first step of the trailing stretch commanded closed and short of full
            while k > 0 and st[k - 1]["finger"][1] > 0.5 * self.CLOSED_RAD \
                    and st[k - 1]["finger"][0] <= self.CLOSED_RAD - self.FULL_TOL_RAD:
                k -= 1
            ts = np.array([s["t_s"] for s in st])
            cand = []
            for i in tracks.pos:
                if i not in self.seen:
                    continue
                t_ref = max(self.seen[i][0], st[k]["t_s"])
                h, R = self._hand(st[int(np.argmin(np.abs(ts - t_ref)))])
                o = self.seen[i][1][0]
                gap = np.maximum(np.abs(h + R[:, 2] * TCP_M - o.pose[:3]) - o.extent, 0.0)
                d = float(np.linalg.norm(h + R[:, 2] * TCP_M - o.pose[:3]))  # a bin's box can reach the TCP too
                if np.linalg.norm(gap) <= self.NEAR_M:
                    cand.append((d, i, h, R))
            if cand:
                d0 = min(c[0] for c in cand)
                _, self.id, h, R = max((c for c in cand if c[0] <= d0 + self.SAME_M),
                                       key=lambda c: sum(tracks.votes.get(c[1], {}).values()))
                self.rel = [(e, R.T @ (e.pose[:3] - h), R.T @ _quat_mat(e.pose[3:]),
                             None if e.points is None else (e.points - h) @ R) for e in self.seen[self.id][1]]
        if self.id is None:
            return ents
        import mujoco

        h, R = self._hand(st[-1])
        held = []
        for e, p, Rr, pts in self.rel:
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, (R @ Rr).reshape(-1))
            held.append(Entity(e.id, e.label, e.kind, np.r_[R @ p + h, q], e.extent,
                               None if pts is None else pts @ R.T + h, e.parent))
        o = held[0]
        tracks.pos[self.id], tracks.miss[self.id] = o.pose[:3].copy(), 0
        inside = {e.id for e in ents if e.kind == "object" and e.parent is None
                  and (e.id == self.id or (np.abs(e.pose[:3] - o.pose[:3]) <= o.extent + 0.01).all()
                       and (e.label == o.label or (e.extent <= o.extent + 0.01).all()))}
        return [e for e in ents if e.id not in inside and e.parent not in inside] + held


# Self-mask: depth pixels on the arm and gripper are set invalid before detection, so no entity is extracted from the
# robot. Points within about ARM_TOL_M of the replica's link 0 to 7 meshes, a cylinder around the Robotiq palm (pose
# from the replica at the frame's joint angles; panda_link8 matches the replica hand), a box over the Robotiq knuckles,
# and two finger slabs. The Robotiq fingers open along the replica hand's x axis turned by ROBOTIQ_YAW_RAD about its z
# axis (the replica hand is panda_link8 turned by -45 deg; fitted to the unmasked gripper points of the round 6
# frames); each slab spans the pad (|u| from the opening - FINGER_IN_M to the opening + FINGER_SHELL_M, |w| <
# FINGER_W_M on the pad width axis), so an object held between the pads keeps its points when closed.
ROBOTIQ_OPEN_M, PALM_M, FINGER_Z_M, FINGER_SHELL_M = 0.085, (0.11, 0.055), (0.10, 0.18), 0.03
FINGER_IN_M, FINGER_W_M = 0.003, 0.02
ROBOTIQ_YAW_RAD, KNUCKLE_M = -np.pi / 4, (0.125, 0.08, 0.03)  # knuckle box: along < 0.125, |u| < 0.08, |w| < 0.03
ARM_LINKS, ARM_TOL_M = tuple(f"link{i}" for i in range(8)), 0.02
_MJ: dict = {}
_ARM_VERTS: dict = {}  # mjcf path -> [(body id, [N, 3] mesh surface points in the body frame, 5 mm voxel sample)]


def _arm_verts(m) -> list:
    import mujoco

    out, rng = [], np.random.default_rng(0)
    for name in ARM_LINKS:
        b = m.body(name).id
        vs = []
        for g in np.nonzero(m.geom_bodyid == b)[0]:
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]].astype(float)
            f = v[m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]]  # [F, 3 corners, 3]
            w = rng.dirichlet(np.ones(3), (len(f), 8))  # 8 surface points per triangle: large flat faces are covered
            v = np.concatenate([v, np.einsum("fkc,fcd->fkd", w, f).reshape(-1, 3)])
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            vs.append(v @ R.reshape(3, 3).T + m.geom_pos[g])
        if vs:
            v = np.concatenate(vs)
            out.append((b, v[np.unique(np.floor(v / 0.005).astype(np.int64), axis=0, return_index=True)[1]]))
    return out


def _near(p: np.ndarray, verts: np.ndarray, tol: float) -> np.ndarray:
    # [N] bool: points p [N, 3] within about tol of any of verts [M, 3] (voxel grid of size tol, one-voxel dilation)
    def key(c: np.ndarray) -> np.ndarray:
        return (c[:, 0] * 4096 + c[:, 1]) * 4096 + c[:, 2]
    c = np.floor(verts / tol).astype(np.int64)
    off = np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3, indexing="ij"), -1).reshape(-1, 3)
    occ = np.unique(key((c[:, None, :] + off[None]).reshape(-1, 3) + 2048))
    return np.isin(key(np.floor(p / tol).astype(np.int64) + 2048), occ)


def _seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # distance of points p [N, 3] to segment a-b and their position along it (0..1)
    ab = b - a
    t = np.clip((p - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1), t


def self_mask(depth: np.ndarray, K: np.ndarray, cam_pose: np.ndarray, robot, qpos: np.ndarray) -> np.ndarray:
    # [H, W] depth with the robot's own pixels set to NaN
    import mujoco

    from spec2mpc.perception.v2.image_stack import _cam_to_world

    if depth is None or K is None or cam_pose is None:
        return depth
    if robot.mjcf_path not in _MJ:
        m = mujoco.MjModel.from_xml_path(robot.mjcf_path)
        _MJ[robot.mjcf_path] = (m, mujoco.MjData(m))
    m, d = _MJ[robot.mjcf_path]
    d.qpos[:len(qpos)] = qpos
    mujoco.mj_kinematics(m, d)
    T = _cam_to_world(np.asarray(cam_pose, dtype=float))
    v, u = np.nonzero(np.isfinite(depth) & (depth > 0))
    z = depth[v, u]
    pc = np.stack([(u + 0.5 - K[0, 2]) * z / K[0, 0], (v + 0.5 - K[1, 2]) * z / K[1, 1], z], axis=1)
    p = pc @ T[:3, :3].T + T[:3, 3]
    hit = np.zeros(len(p), bool)
    if robot.mjcf_path not in _ARM_VERTS:
        _ARM_VERTS[robot.mjcf_path] = _arm_verts(m)
    arm = np.concatenate([v @ d.xmat[b].reshape(3, 3).T + d.xpos[b] for b, v in _ARM_VERTS[robot.mjcf_path]])
    hit |= _near(p, arm, ARM_TOL_M)
    h, Rh = d.xpos[m.body("hand").id], d.xmat[m.body("hand").id].reshape(3, 3)
    ax = Rh[:, 2]
    along = (p - h) @ ax
    radial = np.linalg.norm(p - h - along[:, None] * ax, axis=1)
    hit |= (along > -0.01) & (along < PALM_M[0]) & (radial < PALM_M[1])
    half = 0.5 * ROBOTIQ_OPEN_M * float(np.clip(qpos[7] / FINGER_OPEN_M, 0.0, 1.0))  # replica finger -> Robotiq
    c, s = np.cos(ROBOTIQ_YAW_RAD), np.sin(ROBOTIQ_YAW_RAD)
    across = np.abs((p - h) @ (c * Rh[:, 0] + s * Rh[:, 1]))  # opening axis
    side = np.abs((p - h) @ (c * Rh[:, 1] - s * Rh[:, 0]))  # pad width axis
    hit |= (along > -0.01) & (along < KNUCKLE_M[0]) & (across < KNUCKLE_M[1]) & (side < KNUCKLE_M[2])
    hit |= (along > FINGER_Z_M[0]) & (along < FINGER_Z_M[1]) & (across > half - FINGER_IN_M) \
        & (across < half + FINGER_SHELL_M) & (side < FINGER_W_M)
    out = np.array(depth, dtype=np.float32, copy=True)
    out[v[hit], u[hit]] = np.nan
    return out


# Tool length: RoboLab's Robotiq 2F-85 fingertips sit 0.168 m below the flange (USD collision bounds at the start
# pose), the replica Panda's 0.113 m (MJCF finger geoms): the Robotiq tool is 0.055 m longer.
TOOL_DZ_M = 0.055


# Tool frame: the replica's ee is its flange (body:hand), but the executor's arm programs place ee at the grasp
# point (pose_to(ee, obj/grasp_k) with z about 0; on the arms it trained on ee is a TCP site, and grasp entities are
# finger-contact midpoints). The bench ee is therefore a site on the hand at the Franka TCP (0.1034 m along the hand
# axis) extended by TOOL_DZ_M, so it follows the gripper axis at any approach direction.
TCP_M = 0.1034 + TOOL_DZ_M


# Plant match: RoboLab's DROID arm (robolab/robots/droid.py) is an Isaac implicit PD drive, stiffness 400 and damping 80
# on all seven joints, with robot gravity disabled. A position servo moving at steady speed lags its target by
# speed * kv / kp: 0.2 s on the DROID arm, 0.06 s (joints 1 to 4) and 0.013 s (5 to 7) on the registry panda servos,
# so the planner's replica arrived seconds ahead of the Isaac arm. The bench copy takes the DROID drive and gravity.
ISAAC_KP, ISAAC_KV = 400.0, 80.0


def tool_tcp_robot(base, out_dir: Path):
    # base with ee = site "bench_tcp" on the hand at TCP_M and the arm servos of the Isaac DROID drive; the MJCF copy
    # (absolute meshdir) is written to out_dir
    from spec2mpc.robots.v2.registry import _member, robot_mjspec

    src = Path(base.mjcf_path)
    spec = robot_mjspec(str(src))  # with the registry's load-time sites and servo gains, baked into the copy
    spec.meshdir = str(src.parent / (spec.meshdir or ""))
    yaw = -0.5 * ROBOTIQ_YAW_RAD  # site y = the fingers' opening axis, as on the registry panda's tcp
    spec.body("hand").add_site(name="bench_tcp", pos=[0.0, 0.0, TCP_M], quat=[np.cos(yaw), 0.0, 0.0, np.sin(yaw)])
    for i in range(1, 8):
        a = spec.actuator(f"actuator{i}")
        a.gainprm[0], a.biasprm[1], a.biasprm[2] = ISAAC_KP, -ISAAC_KP, -ISAAC_KV
        spec.joint(f"joint{i}").damping[0] = 0.0
    spec.option.gravity = [0.0, 0.0, 0.0]
    spec.compile()
    dst = out_dir / "panda_bench_tcp.xml"
    dst.write_text(spec.to_xml())
    _member(base.family, base.name)["frames"]["ee"] = "site:bench_tcp"  # registry frames are read per name
    return dataclasses.replace(base, mjcf_path=str(dst))


def bench_solver(robot, seed: int = 0, backend: str | None = None):
    # eval_solver's planner at the benchmark rate (15 Hz). Its coarse rollout step is one control period: 1/15 s of
    # the panda servos predicts 2.3 to 2.9 rad/s after a 0.01 rad target step where the plant moves 0.1 to 0.33, so
    # the speed limit rejected every moving sample. Rollouts therefore run at the plant timestep (plan_coarse off),
    # and the sample step servo_lead_s, one plan period (0.02 s) at the oracle's 50 Hz plans, is one bench period
    from spec2mpc.oracle.batch import Batcher, OracleMPC, eval_plan

    mpc = OracleMPC(robot, Batcher(robot, plan_coarse=False, backend=backend or eval_plan(robot)["backend"]),
                    replan_every=eval_plan(robot)["replan_every"], seed=seed)
    mpc.cfg = dict(mpc.cfg, servo_lead_s=1.0 / float(robot.runtime["control_rate_hz"]))
    return mpc


def replica_bodies(robot, qpos) -> dict:
    # world positions of every replica body at qpos (the replica's world frame is its base frame)
    import mujoco

    m = mujoco.MjModel.from_xml_path(robot.mjcf_path)
    d = mujoco.MjData(m)
    d.qpos[:len(qpos)] = qpos
    mujoco.mj_kinematics(m, d)
    return {m.body(i).name: d.xpos[i].tolist() for i in range(m.nbody)}


def task_names(robolab_dir: Path) -> list[str]:
    # RoboLab-120 task class names from RoboLab's own metadata table (evaluation side only)
    with (robolab_dir / "robolab" / "tasks" / "_metadata" / "task_table.csv").open() as f:
        return [r["task_name"].split(" ")[0] for r in csv.DictReader(f)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="*", default=None, help="task class names; default: all of RoboLab-120")
    p.add_argument("--robolab-dir", default="RoboLab")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--executor-url", default="http://127.0.0.1:8700")
    p.add_argument("--executor-name", default="spec2mpc")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ledger", required=True)
    p.add_argument("--cap-usd", type=float, default=30.0)
    p.add_argument("--effort", default="high")
    p.add_argument("--max-commands", type=int, default=12)
    p.add_argument("--perceive-every", type=int, default=15)
    p.add_argument("--commands", help="JSON {task: [command, ...]}: replay these instead of calling OpenAI")
    p.add_argument("--save-obs", action="store_true", help="save each perceived RGB-D frame to <run-dir>/obs/<task>/")
    p.add_argument("--occlusion-hold", type=int, default=None, help="frames an occluded track is held (0: off)")
    p.add_argument("--prefer-goal-labels", action=argparse.BooleanOptionalAction, default=True,
                   help="a goal-word label on a near-tie detection names it")
    p.add_argument("--color-check", action=argparse.BooleanOptionalAction, default=True,
                   help="a color phrase names a box only if the box has that hue")
    p.add_argument("--keep-hold", action=argparse.BooleanOptionalAction, default=True,
                   help="a command issued while an object is held does not start by opening the gripper")
    p.add_argument("--until-reached", action=argparse.BooleanOptionalAction, default=True,
                   help="a pose_to stage ends on reaching its target, or at 1.5x its timeout")
    a = p.parse_args()

    from spec2mpc.robots.v2 import load_robot

    run_dir = Path(a.run_dir)
    rows = run_dir / BENCH / f"{a.executor_name}.jsonl"
    done = {json.loads(x)["task"] for x in rows.read_text().splitlines() if x.strip()} if rows.exists() else set()
    tasks = [t for t in (a.tasks or task_names(Path(a.robolab_dir))) if t not in done]
    print(f"{len(done)} done, {len(tasks)} to run", flush=True)
    current = [""]
    ledger = CostLedger(Path(a.ledger), a.cap_usd, worst_usd=16000 * USD_OUT + 20000 * USD_IN)
    if a.commands:
        commands = json.loads(Path(a.commands).read_text())
    else:
        from openai import OpenAI
        client = ledger.wrap(OpenAI(max_retries=0), current)  # a hidden retry would not be in the ledger
    worker = RoboLabWorker(a.port)
    (run_dir / "trace").mkdir(parents=True, exist_ok=True)
    mpc: dict = {}  # one planner for every command (as MjSimEnv), so its compiled plans are reused

    def planner(r):
        k = r.runtime["control_rate_hz"]
        if k not in mpc:
            mpc[k] = bench_solver(r, seed=a.seed)
        return mpc[k]
    for task in tasks:
        current[0] = task
        t0 = time.time()
        base = tool_tcp_robot(load_robot("arm", "panda", None), run_dir)
        bench = RoboLabWorkerEnv(worker, task, base, seed=a.seed)
        # runtime: the MPC runs at the benchmark's control rate (one replica control per RoboLab step)
        bench.robot = dataclasses.replace(base, runtime={**base.runtime,
                                                         "control_rate_hz": round(1.0 / bench.control_dt_s, 6)})
        rec = Recorder(run_dir, task, goal_labels(bench.instruction), bench, save_obs=a.save_obs,
                       occ_max=a.occlusion_hold, prefer=a.prefer_goal_labels, color_check=a.color_check,
                       keep_hold=a.keep_hold, reach=a.until_reached)
        try:
            out = run_episode(bench, a.executor_url, a.executor_name, bench.instruction, bench=BENCH, seed=a.seed,
                              perceive=rec.perceive,
                              make_controller=planner,
                              agent=rec.agent(FixedAgent(commands[task]) if a.commands
                                              else OpenAIAgent(client=client, effort=a.effort, system=SYSTEM_BENCH)),
                              max_commands=a.max_commands, perceive_every=a.perceive_every, post=rec.post,
                              results_dir=run_dir)
        except CapReached as e:
            print(f"STOP {e}", flush=True)
            break
        rec.trace.update(result=out, wall_s=time.time() - t0, goal=bench.instruction,
                         usd_total=round(ledger.spent, 4), steps=bench.steps)
        (run_dir / "trace" / f"{task}.json").write_text(json.dumps(rec.trace))
        print(f"TASK {task} success={out['success']} score={out['score']:.2f} cmds={out['info']['n_commands']} "
              f"steps={out['info']['bench_steps']} wall={time.time() - t0:.0f}s usd={ledger.spent:.2f}", flush=True)
    worker.close()


if __name__ == "__main__":
    sys.exit(main())
