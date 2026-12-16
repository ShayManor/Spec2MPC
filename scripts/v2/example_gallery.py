"""Example gallery of solved train cards: re-run an oracle record's best program with the record's seed and search
config, keep the closed loop's states, render a strip of frames, and draw one PNG per example plus an overview.

  python scripts/v2/example_gallery.py run --oracle-dir DIR --out DIR --examples r0/<task_id>,r0b4/<task_id>,...
      (GPU node, MUJOCO_GL=egl; resumable: examples with an output JSON are skipped; --rerender redraws the
      frames of finished examples from their saved states without re-simulating)
  python scripts/v2/example_gallery.py figure --out DIR --png-dir data/previews/v2_examples [--order a,b,...]

run writes <out>/<stem>.json (command, robot, program, the record's score and the re-run's score) and <out>/<stem>.npz
(qpos [T, nq], mocap [T, k], t_s [T], frames [F, H, W, 3] uint8, frame_t [F]). Only train-split cards are accepted.

Card review (train and val cards only; an audit: nothing here becomes a model input except the verdict):
  python scripts/v2/example_gallery.py review --cards <task_id>,... --records DIR[,DIR...] --out DIR
      (GPU node, MUJOCO_GL=egl; resumable) re-runs the newest (mtime) record found as <DIR>/<stem>.json
      on its seed with the current code; a card with no record gets the reset scene only (t = 0), so
      feasibility can still be judged. Writes <out>/<stem>.json + .npz (frames, including the last step, the
      top-down geometry, and every predicate's truth per step).
  python scripts/v2/example_gallery.py sheet --out DIR --png-dir data/previews/v2_review [--cards ...]
      one PNG per card, <png-dir>/<split>/<stem>.png: command, record vs re-run, card start vs actual spawn, a
      top-down scene, rollout frames ending at the last step, per-predicate truth over time, program text.
  python scripts/v2/example_gallery.py verdict --task-id ID --verdict approve|reject|fix [--reasons a,b]
      --note TEXT --reviewer NAME --sheet PNG [--record PATH]
      writes data/v2/reviews/<split>/<stem>.json, validated (validate_verdict); load_verdicts / approved read them.

Verdicts: approve (use for SFT/GRPO/VLA training as is; no reasons), fix (salvageable with a named change: card
edit or re-oracle; >= 1 reason), reject (drop the card; >= 1 reason). Reason codes (REASONS):
  infeasible               the card cannot be done as stated (target unreachable, goal inside an obstacle)
  command_test_mismatch    the test checks something the command does not ask for, or misses what it asks
  wrong_spawn              the robot does not start at the card's start pose (position or heading)
  passes_for_wrong_reason  the test passes without the commanded behavior (true at t = 0, transient, trivial)
  side_effect              unscored harm the command forbids (knocked or moved objects, collisions)
  rubric_gap               a tolerance or graded term is wrong (too loose or tight, misses the command's adverb)
  program_unnatural        the oracle program works through behavior a demo should not teach (unrelated
                           anchors, flailing, ending mid-motion)
  not_reproduced           the re-run on the record's seed with the current code disagrees with the record
  render_issue             the sheet cannot show what is needed to judge (camera, missing entity)
  other                    anything else; say what in the note
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import textwrap
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

CARDS = ROOT / "data" / "v2" / "cards" / "train"
N_FRAMES = 5
W, H = 480, 360
FOVY = 45.0
# camera per family: elevation (deg), azimuth offset (deg) from the reference heading, minimum distance (m)
CAM = {"arm": (-30.0, 150.0, 1.0), "mobile_manipulator": (-30.0, 150.0, 1.6)}
CAM_GROUND = (-88.0, 90.0, 3.0)
REVIEW_SPLITS = ("train", "val")  # the only card splits a review may open
REVIEWS = ROOT / "data" / "v2" / "reviews"
VERDICTS = ("approve", "reject", "fix")
REASONS = ("infeasible", "command_test_mismatch", "wrong_spawn", "passes_for_wrong_reason", "side_effect",
           "rubric_gap", "program_unnatural", "not_reproduced", "render_issue", "other")
VERDICT_KEYS = ("task_id", "split", "verdict", "reasons", "note", "reviewer", "record", "sheet", "reviewed_at")


def stem(task_id: str) -> str:
    return task_id.replace("/", "__")


def _atomic(path: Path, write) -> None:
    tmp = path.with_name(".tmp-" + path.name)
    write(tmp)
    os.replace(tmp, path)


# ---- closed loop ----

def plan_settings(cfg: dict, pub, test) -> dict:
    """The planner and episode settings oracle.search.search derives from a record's config (run_oracle.py's
    argument mapping): EVAL_FAMILIES plan as batch.eval_plan and run to the card horizon, others use PLAN.
    -> {plan_coarse, plan_dt, backend, replan_every, horizon}."""
    from spec2mpc.oracle.batch import EVAL_PLAN_HZ, eval_plan
    from spec2mpc.oracle.search import EVAL_FAMILIES, PLAN, PLAN_GROUND
    robust = pub.family in EVAL_FAMILIES
    ep = eval_plan(pub.robot) if robust else None
    dc, dd = (ep["plan_coarse"], ep["plan_dt"]) if robust else PLAN.get(pub.family, PLAN_GROUND)
    plan_coarse = dc if cfg["plan_coarse"] < 0 else bool(cfg["plan_coarse"])
    plan_dt = cfg["plan_dt"] if cfg["plan_dt"] != 0 else None
    plan_dt = dd if plan_dt is not None and plan_dt < 0 else plan_dt
    backend = ep["backend"] if robust and cfg["backend"] == "mjx" else cfg["backend"]
    rate = float(pub.robot.runtime.get("control_rate_hz", 50.0))
    replan_every = max(1, round(rate / cfg["plan_hz"])) if cfg["plan_hz"] else 1
    if robust and cfg["plan_hz"] == EVAL_PLAN_HZ:
        replan_every = ep["replan_every"]
    horizon = min(test.horizon_s, cfg["max_s"]) if cfg.get("max_s") and not robust else test.horizon_s
    return {"plan_coarse": plan_coarse, "plan_dt": plan_dt, "backend": backend, "replan_every": replan_every,
            "horizon": horizon}


def rerun(rec: dict, card) -> tuple[dict, dict, object]:
    """The record's best program on the record's seed, set up as oracle.search.search sets up its episodes.
    -> (score dict, trace, env); env.qpos_log / env.mocap_log hold the full sim state at every logged step."""
    from spec2mpc.core import Program
    from spec2mpc.mpc.sampling.env import MjSimEnv
    from spec2mpc.oracle.batch import Batcher, fall_rule, run_episode
    from spec2mpc.rubric.v2 import score
    cfg = rec["config"]
    pub, test = card.public_view(), card.test
    ps = plan_settings(cfg, pub, test)
    batcher = Batcher(pub.robot, plan_coarse=ps["plan_coarse"], plan_dt=ps["plan_dt"], backend=ps["backend"],
                      nthread=cfg["nthread"] or None)
    replan_every, horizon = ps["replan_every"], ps["horizon"]
    cap: dict = {}
    orig = MjSimEnv._log

    def _log(self, log):  # read-only: the full state after every logged step, for rendering
        orig(self, log)
        if cap.get("env") is not self:
            cap.update(env=self, qpos=[], mocap=[])
        cap["qpos"].append(self.d.qpos.copy())
        cap["mocap"].append(np.r_[self.d.mocap_pos.ravel(), self.d.mocap_quat.ravel()])

    MjSimEnv._log = _log
    try:
        trace, status, sim_s = run_episode(pub, Program.from_json(rec["best_program_json"]), int(cfg["seed"]),
                                           horizon, batcher, replan_every=replan_every, stall_s=cfg["stall_s"],
                                           fall=fall_rule(test, pub.family))
    finally:
        MjSimEnv._log = orig
    s = score(test, trace)
    env = cap["env"]
    env.qpos_log, env.mocap_log = np.asarray(cap["qpos"]), np.asarray(cap["mocap"])
    return {"success": bool(s["success"]), "score": float(s["score"]), "status": status, "sim_s": sim_s}, trace, env


# ---- frames ----

def pick_frames(trace: dict, n: int = N_FRAMES) -> np.ndarray:
    # indices at equal shares of the total motion (robot frames and objects), so the strip follows what moves
    keys = [k for k in trace if k.startswith("entity_pose/")]
    T = len(trace["t_s"])
    step = np.zeros(T)
    for k in keys:
        step[1:] += np.linalg.norm(np.diff(trace[k][:, :3], axis=0), axis=1)
    cum = np.cumsum(step)
    if cum[-1] < 1e-6:
        return np.linspace(0, T - 1, n).round().astype(int)
    idx = [int(np.searchsorted(cum, q * cum[-1])) for q in np.linspace(0.0, 1.0, n)]
    return np.clip(np.maximum.accumulate(idx), 0, T - 1)


def _yaw(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def robot_points(m, bodies, qpos: np.ndarray, mocap: np.ndarray, idx) -> np.ndarray:
    # [len(idx) * nb, 3] world positions of the robot's bodies at the rendered steps (the whole arm, not just ee)
    import mujoco
    d = mujoco.MjData(m)
    b = sorted(bodies)
    out = []
    for i in idx:
        d.qpos[:] = qpos[i]
        if m.nmocap:
            d.mocap_pos[:] = mocap[i, :3 * m.nmocap].reshape(-1, 3)
            d.mocap_quat[:] = mocap[i, 3 * m.nmocap:].reshape(-1, 4)
        mujoco.mj_kinematics(m, d)
        out.append(d.xpos[b].copy())
    return np.concatenate(out)


def _blocked(cam_pos: np.ndarray, fwd: np.ndarray, dist: float, gt) -> bool:
    # does a large fixture taller than the look-at point (a person, a shelf) stand in the image in front of the
    # scene? any point of a 5 x 5 x 5 grid over the box that projects into the image nearer than 0.85 * dist counts
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    cup = np.cross(right, fwd)
    ty = math.tan(math.radians(FOVY / 2))
    tx = ty * W / H
    look_z = (cam_pos + dist * fwd)[2]
    for e in gt.entities:
        if e.kind != "fixture" or e.extent is None or not 0.1 <= np.max(e.extent) <= 5.0:
            continue
        c, h = np.asarray(e.pose[:3]), np.asarray(e.extent)
        if c[2] + h[2] <= look_z:
            continue
        g = np.linspace(-1.0, 1.0, 5)
        for sgn in np.array(np.meshgrid(g, g, g)).reshape(3, -1).T:
            v = c + sgn * h - cam_pos
            depth = float(v @ fwd)
            if 0.0 < depth < 0.85 * dist and abs(v @ right) < tx * depth and abs(v @ cup) < ty * depth:
                return True
    return False


def camera(trace: dict, robot, gt, extra: np.ndarray | None = None) -> dict:
    # a fixed free camera that keeps every robot frame, object and goal region of the episode in view
    pts = [trace[f"entity_pose/{f}"][:, :3] for f in robot.frames if f"entity_pose/{f}" in trace]
    if extra is not None:
        pts.append(extra)
    for e in gt.entities:
        if e.kind == "object" and f"entity_pose/{e.id}" in trace:
            pts.append(trace[f"entity_pose/{e.id}"][:, :3])
        elif e.kind == "region":
            pts.append(np.asarray(e.pose[:3])[None])
    p = np.concatenate(pts)
    lo, hi = p.min(0), p.max(0)
    center = (lo + hi) / 2
    radius = max(float(np.linalg.norm(hi - lo)) / 2, 0.1)
    elev, az_off, dmin = CAM.get(robot.family, CAM_GROUND)
    base = trace["robot_base_pose"]
    if robot.family in CAM:  # look at the arm from in front of its base heading
        az = math.degrees(_yaw(base[0, 3:7])) + az_off
    else:  # ground: from above, turned so the robot moves left to right across the image
        d = base[-1, :2] - base[0, :2]
        az = (math.degrees(math.atan2(d[1], d[0])) if np.linalg.norm(d) > 0.2 else math.degrees(_yaw(base[0, 3:7]))) \
            + az_off
        center[2] = 0.0
    dist = max(dmin, 1.15 * radius / math.tan(math.radians(FOVY / 2)))
    if robot.family in CAM:  # turn the camera around the arm until no fixture (a person, a shelf) blocks the view
        el = math.radians(elev)
        for turn in (0.0, 60.0, -60.0, 120.0, -120.0, 180.0):
            a = math.radians(az + turn)
            fwd = np.array([math.cos(el) * math.cos(a), math.cos(el) * math.sin(a), math.sin(el)])
            if not _blocked(center - dist * fwd, fwd, dist, gt):
                az += turn
                break
    return {"lookat": center.tolist(), "distance": dist, "elevation": elev, "azimuth": az}


def trail_of(trace: dict, robot) -> np.ndarray:
    # [T, 3] the point whose path is drawn: the base for ground robots, else the end effector (or the base)
    key = "entity_pose/ee" if robot.family in CAM and "entity_pose/ee" in trace else None
    return trace[key][:, :3] if key else trace["robot_base_pose"][:, :3]


def render(m, gt, family: str, qpos: np.ndarray, mocap: np.ndarray, idx, cam: dict,
           trail: np.ndarray | None = None) -> np.ndarray:
    import mujoco
    from spec2mpc.baselines.vla_v2.record import GROUND, MAX_GEOM, _draw
    m.vis.global_.offwidth, m.vis.global_.offheight = max(W, m.vis.global_.offwidth), max(H, m.vis.global_.offheight)
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, H, W, max_geom=MAX_GEOM)
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:], c.distance, c.elevation, c.azimuth = cam["lookat"], cam["distance"], cam["elevation"], cam["azimuth"]
    static = [e for e in gt.entities if e.kind in ("path", "region")]
    if family in GROUND and family not in CAM:  # flat goal regions, so a tall region box does not hide the robot
        static = [dataclasses.replace(e, pose=np.r_[e.pose[:2], 0.005, e.pose[3:]],
                                      extent=np.r_[e.extent[:2], 0.005]) if e.kind == "region" and e.extent is not None
                  else e for e in static]
    out = []
    for i in idx:
        d.qpos[:] = qpos[i]
        nm = m.nmocap
        if nm:
            d.mocap_pos[:] = mocap[i, :3 * nm].reshape(nm, 3)
            d.mocap_quat[:] = mocap[i, 3 * nm:].reshape(nm, 4)
        mujoco.mj_forward(m, d)
        r.update_scene(d, camera=c)
        _draw(r.scene, static, family in GROUND)
        if trail is not None:  # the path so far as a thin amber line
            rad = 0.003 * cam["distance"]
            pts = np.asarray(trail[: i + 1: max(1, (i + 1) // 150)], np.float64)
            for p0, p1 in zip(pts[:-1], pts[1:]):
                if r.scene.ngeom >= r.scene.maxgeom:
                    break
                g = r.scene.geoms[r.scene.ngeom]
                mujoco.mjv_initGeom(g, int(mujoco.mjtGeom.mjGEOM_CAPSULE), np.zeros(3), np.zeros(3),
                                    np.eye(3).flatten(), np.array([1.0, 0.65, 0.1, 0.9], np.float32))
                mujoco.mjv_connector(g, int(mujoco.mjtGeom.mjGEOM_CAPSULE), rad, p0, p1)
                r.scene.ngeom += 1
        out.append(r.render().copy())
    if r._gl_context:  # free in its own GL context: freed in another one it corrupts the live renderer's frames
        r._gl_context.make_current()
    r.close()
    return np.stack(out)


# ---- program text ----

_SHORT = {"x_offset_m": "x", "y_offset_m": "y", "z_offset_m": "z", "t_s": "t"}
_DROP = ("w", "w_pos", "w_rot")


def _term(t) -> str:
    ps = [f"{_SHORT.get(k, k)}={round(float(v), 2) + 0.0:g}" for k, v in t.params.items() if k not in _DROP]
    inner = "; ".join(x for x in (",".join(t.args), ",".join(ps)) if x)
    return f"{t.type}({inner})"


def short_program(prog, max_stages: int = 8, width: int = 46) -> str:
    """STAGE/TERM/UNTIL text with rounded params, weights dropped, one TERM line per stage."""
    lines = []
    shown = prog.stages if len(prog.stages) <= max_stages else prog.stages[:max_stages - 1]
    for k, st in enumerate(shown, 1):
        rows: list[str] = []
        for t in map(_term, st.terms):  # whole terms per line
            if rows and len(rows[-1]) + 2 + len(t) <= width:
                rows[-1] += "  " + t
            else:
                rows.append(t)
        lines += [f"STAGE {k}"] + [("  TERM " if i == 0 else "       ") + r for i, r in enumerate(rows)]
        lines.append(f"  UNTIL {_term(st.until)}")
    if len(shown) < len(prog.stages):
        lines.append(f"... {len(prog.stages) - len(shown)} more stages")
    return "\n".join(lines)


# ---- commands ----

def cmd_run(a) -> int:
    from spec2mpc.core import Program, load_json
    from spec2mpc.mpc.sampling.env import MjSimEnv, compose
    from spec2mpc.oracle.search import localize_card
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ex in a.examples.split(","):
        rnd, tid = ex.split("/", 1)
        js, nz = out / f"{stem(tid)}.json", out / f"{stem(tid)}.npz"
        rec = json.loads((Path(a.oracle_dir) / rnd / f"{stem(tid)}.json").read_text())
        card = localize_card(load_json(CARDS / f"{stem(tid)}.json"))
        if card.split != "train" or rec.get("split") != "train":
            raise SystemExit(f"{tid}: not a train card")
        pub = card.public
        if js.exists():
            if not a.rerender:
                print(f"{tid}: done, skipped", flush=True)
                continue
            z = dict(np.load(nz))
            meta = json.loads(js.read_text())
            xml, gt = MjSimEnv(pub.robot).world_of(pub)
            m, _, mp = compose(xml, pub.robot)
            trace = {k[len("tr/"):]: v for k, v in z.items() if k.startswith("tr/")}
            idx = z["frame_idx"]
            cam = camera(trace, pub.robot, gt, robot_points(m, mp.bodies, z["qpos"], z["mocap"], idx))
            z["frames"] = render(m, gt, pub.family, z["qpos"], z["mocap"], idx, cam, trail_of(trace, pub.robot))
            meta["camera"] = cam
            meta["program_short"] = short_program(Program.from_json(rec["best_program_json"]))
            _atomic(nz, lambda p: np.savez_compressed(open(p, "wb"), **z))
            _atomic(js, lambda p: p.write_text(json.dumps(meta, indent=1)))
            print(f"{tid}: re-rendered", flush=True)
            continue
        s, trace, env = rerun(rec, card)
        idx = pick_frames(trace)
        cam = camera(trace, pub.robot, env.gt0,
                     robot_points(env.m, env.map.bodies, env.qpos_log, env.mocap_log, idx))
        frames = render(env.m, env.gt0, pub.family, env.qpos_log, env.mocap_log, idx, cam,
                        trail_of(trace, pub.robot))
        keep = ("t_s", "robot_base_pose", *[k for k in trace if k.startswith("entity_pose/")])
        z = {"qpos": env.qpos_log, "mocap": env.mocap_log, "frames": frames, "frame_idx": idx,
             "frame_t": trace["t_s"][idx], **{f"tr/{k}": trace[k] for k in keep}}
        prog = Program.from_json(rec["best_program_json"])
        meta = {"task_id": tid, "round": rnd, "family": pub.family, "robot": pub.robot.name, "goal": pub.goal,
                "command": pub.command, "split": card.split, "seed": rec["config"]["seed"],
                "backend": rec["config"]["backend"], "program": prog.to_text(), "program_short": short_program(prog),
                "n_stages": len(prog.stages),
                "oracle": {k: rec["best_score"].get(k) for k in ("success", "score", "status", "sim_s")},
                "rerun": s, "camera": cam}
        _atomic(nz, lambda p: np.savez_compressed(open(p, "wb"), **z))
        _atomic(js, lambda p: p.write_text(json.dumps(meta, indent=1)))
        print(f"{tid}: oracle {meta['oracle']} rerun {s}", flush=True)
    return 0


def _fmt(s: dict) -> str:
    return f"{'success' if s['success'] else 'failure'}, score {s['score']:.2f}"


def figure_one(meta: dict, z: dict, path: Path, cols: int = 4) -> None:
    import matplotlib.pyplot as plt
    frames, ft = z["frames"], z["frame_t"]
    n = len(frames)
    # the program in stage blocks, dealt round-robin into at most `cols` text columns under the frame strip
    blocks = ["STAGE" + b for b in meta["program_short"].split("STAGE")[1:]] or [meta["program_short"]]
    tail = blocks[-1].split("\n... ")
    if len(tail) > 1:
        blocks[-1], extra = tail[0], "... " + tail[1]
        blocks.append(extra)
    k = min(cols, len(blocks))
    per = math.ceil(len(blocks) / k)
    texts = ["\n".join(x.rstrip("\n") for x in blocks[c * per:(c + 1) * per]) for c in range(k)]
    lines = max(t.count("\n") + 1 for t in texts)
    fw = 3.2 * n
    ph = 0.16 * lines + 0.2
    fh = 0.95 + fw / n * H / W + ph
    fig = plt.figure(figsize=(fw, fh))
    gs = fig.add_gridspec(3, n, height_ratios=[0.95, fw / n * H / W, ph], wspace=0.03, hspace=0.06, left=0.01,
                          right=0.99, top=0.99, bottom=0.01)
    head = fig.add_subplot(gs[0, :])
    head.axis("off")
    head.text(0.0, 0.72, f"\u201c{meta['command']}\u201d", fontsize=17, va="center")
    rr = meta["rerun"]
    same = "reproduced" if rr["success"] == meta["oracle"]["success"] else "not reproduced"
    head.text(0.0, 0.2, f"{meta['robot']} ({meta['family']}), goal {meta['goal']}    oracle {_fmt(meta['oracle'])}"
              f"    re-run {_fmt(rr)} ({same})    card {meta['task_id']}", fontsize=10.5, color="0.35",
              va="center")
    for j in range(n):
        a = fig.add_subplot(gs[1, j])
        a.imshow(frames[j])
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
        a.text(0.03, 0.04, f"t = {ft[j]:.1f} s", transform=a.transAxes, fontsize=10, color="white",
               bbox=dict(facecolor="black", alpha=0.45, lw=0, pad=2))
    prog = fig.add_subplot(gs[2, :])
    prog.axis("off")
    for c, t in enumerate(texts):
        prog.text(c / k, 1.0, t, family="monospace", fontsize=8.2, va="top", ha="left", transform=prog.transAxes,
                  color="0.15")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def figure_overview(items: list[tuple[dict, dict]], path: Path, cols: int = 5) -> None:
    import matplotlib.pyplot as plt
    rows = math.ceil(len(items) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.25 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (meta, z) in zip(axes.flat, items):
        ax.imshow(z["frames"][-2])
        ax.set_title("\n".join(textwrap.wrap(meta["command"], 34)), fontsize=10, loc="left")
        ax.text(0.0, -0.05, f"{meta['robot']} ({meta['family']})   score {meta['oracle']['score']:.2f}",
                transform=ax.transAxes, fontsize=9, color="0.35", va="top")
    fig.tight_layout(h_pad=1.6, w_pad=0.6)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def cmd_figure(a) -> int:
    import matplotlib
    matplotlib.use("Agg")
    out, png = Path(a.out), Path(a.png_dir)
    png.mkdir(parents=True, exist_ok=True)
    metas = {p.stem: json.loads(p.read_text()) for p in sorted(out.glob("*.json"))}
    order = [stem(t) for t in a.order.split(",")] if a.order else sorted(metas)
    items = []
    for i, s in enumerate(order, 1):
        meta, z = metas[s], dict(np.load(out / f"{s}.npz"))
        figure_one(meta, z, png / f"{i:02d}_{meta['family']}_{meta['goal']}_{meta['robot']}.png")
        items.append((meta, z))
    figure_overview(items, png / "00_overview.png")
    return 0


# ---- card review ----

def card_split(task_id: str) -> str:
    # the review split whose card folder holds this card; no other split is ever opened
    for sp in REVIEW_SPLITS:
        if (ROOT / "data" / "v2" / "cards" / sp / f"{stem(task_id)}.json").exists():
            return sp
    raise SystemExit(f"{task_id}: not a train or val card")


def review_card(task_id: str):
    from spec2mpc.core import load_json
    from spec2mpc.oracle.search import localize_card
    sp = card_split(task_id)
    card = localize_card(load_json(ROOT / "data" / "v2" / "cards" / sp / f"{stem(task_id)}.json"))
    if card.split != sp:
        raise SystemExit(f"{task_id}: split {card.split!r} in the {sp} folder")
    return card


def _base_pose(env) -> np.ndarray:
    # [7] the trace's robot_base_pose rule (frame "base", else the first robot frame) on the env's current state
    fr = {e.id: e.pose for e in env.robot_frames()}
    return np.asarray(fr.get("base", next(iter(fr.values()))), np.float64)


def rerun_spawn(rec: dict, card) -> tuple[dict, dict, object, np.ndarray]:
    """rerun() plus the robot's base pose right after reset (the actual spawn), [7]."""
    from spec2mpc.mpc.sampling.env import MjSimEnv
    spawn: list[np.ndarray] = []
    orig = MjSimEnv.reset_world

    def _reset(self, *a, **k):  # read-only
        out = orig(self, *a, **k)
        spawn.append(_base_pose(self))
        return out

    MjSimEnv.reset_world = _reset
    try:
        s, trace, env = rerun(rec, card)
    finally:
        MjSimEnv.reset_world = orig
    return s, trace, env, spawn[-1]


def reset_only(card) -> tuple[dict, object]:
    """No record: the reset scene only, as a one-step trace at t = 0 (env._log format) and the env."""
    from spec2mpc.mpc.sampling.env import MjSimEnv
    env = MjSimEnv(card.public.robot, seed=0)
    env.reset(card.public, 0)
    log = env._log_init()
    env._log(log)
    trace = env._log_done(log, {})
    env.qpos_log = env.d.qpos.copy()[None]
    env.mocap_log = np.r_[env.d.mocap_pos.ravel(), env.d.mocap_quat.ravel()][None]
    return trace, env


def _hull(p: np.ndarray) -> np.ndarray:
    # convex hull of xy points [N, 2] (monotone chain) -> [M, 2]
    p = np.unique(np.round(p, 6), axis=0)
    if len(p) < 3:
        return p

    def half(pts):
        h: list = []
        for q in pts:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (q[1] - h[-2][1])
                                   - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(q)
        return h[:-1]
    return np.array(half(p) + half(p[::-1]))


def scene_geoms(env, qpos: np.ndarray, mocap: np.ndarray) -> list[dict]:
    """Top-down footprints of every visible non-robot geom except planes, at one state:
    {"id": entity id, "ztop": m, "rgba": [4], and "xy": [[x, y], ...] polygon or "c": [x, y] + "r": m}."""
    import mujoco
    m = env.m
    d = mujoco.MjData(m)
    d.qpos[:] = qpos
    if m.nmocap:
        d.mocap_pos[:] = mocap[:3 * m.nmocap].reshape(-1, 3)
        d.mocap_quat[:] = mocap[3 * m.nmocap:].reshape(-1, 4)
    mujoco.mj_kinematics(m, d)
    out = []
    sg = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T  # [8, 3] box corner signs
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if b in env.map.bodies or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE or m.geom_rgba[g, 3] <= 0.0:
            continue
        R, x = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
        c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        w = (c + sg * h) @ R.T + x  # [8, 3] world corners of the local bounding box
        if np.ptp(w[:, :2], axis=0).max() > 60.0:  # ground slabs and arena boxes
            continue
        e = {"id": env._entity_of_body(b), "ztop": float(w[:, 2].max()), "rgba": m.geom_rgba[g].tolist()}
        round_ = m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CYLINDER,
                                    mujoco.mjtGeom.mjGEOM_CAPSULE)
        if round_ and (m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE or abs(R[2, 2]) > 0.9):
            e.update(c=x[:2].tolist(), r=float(m.geom_size[g, 0]))
        else:
            e["xy"] = _hull(w[:, :2]).tolist()
        out.append(e)
    return out


def _params_text(params: dict) -> str:
    def f(v):
        if isinstance(v, (list, tuple)):
            return "[" + ",".join(f(x) if isinstance(x, (list, tuple)) else f"{float(x):.2f}" for x in v) + "]"
        return f"{round(float(v), 3):g}" if isinstance(v, (int, float)) else str(v)
    return "; ".join(f"{k}={f(v)}" for k, v in params.items())


def predicate_rows(test, trace: dict) -> tuple[list[dict], np.ndarray, dict]:
    """-> (rows {"text", "kind": state|invariant|time, "t0", "final"}, truth per step [P, T] bool, score dict)."""
    from spec2mpc.rubric.v2 import INVARIANTS, completion_index, evaluate, normalize, score
    from spec2mpc.rubric.v2.predicates import run
    T, t = len(trace["t_s"]), np.asarray(trace["t_s"])
    final = evaluate(test.predicates, trace)
    rows, series = [], []
    for dct, fin in zip(test.predicates, final):
        name, args, params = normalize(dct)
        if name == "time_below" and len(test.predicates) > 1:  # true from completion on, if completion was in time
            done, v = completion_index(test.predicates, trace), np.zeros(T, bool)
            if done is not None and t[done] < float(params["t_s"]):
                v[done:] = True
        else:
            v = run(dct, trace)
        kind = "invariant" if name in INVARIANTS else "time" if name == "time_below" else "state"
        txt = f"{name}({', '.join(args)})" + (f"  {_params_text(params)}" if params else "")
        rows.append({"text": txt, "kind": kind, "t0": bool(v[0]), "final": bool(fin)})
        series.append(v)
    s = score(test, trace)
    sc = {"success": bool(s["success"]), "score": float(s["score"]),
          "graded": {f"{k}({', '.join(normalize(test.graded[int(k.split(':')[0])])[1])})": float(v)
                     for k, v in s["graded"].items()},
          "penalties": {f"{k}({', '.join(normalize(test.graded[int(k.split(':')[0])])[1])})": float(v)
                        for k, v in s["penalties"].items()}}
    return rows, np.array(series, bool).reshape(len(rows), T), sc


def cmd_review(a) -> int:
    from spec2mpc.core import Program
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dirs = [Path(x) for x in a.records.split(",") if x]
    for tid in a.cards.split(","):
        js, nz = out / f"{stem(tid)}.json", out / f"{stem(tid)}.npz"
        if js.exists():
            print(f"{tid}: done, skipped", flush=True)
            continue
        card = review_card(tid)
        pub = card.public
        rp = max((d / f"{stem(tid)}.json" for d in dirs if (d / f"{stem(tid)}.json").exists()),
                 key=lambda p: p.stat().st_mtime, default=None)  # newest record across rounds
        rec = json.loads(rp.read_text()) if rp else None
        if rec is not None and rec.get("task_id") != pub.task_id:
            raise SystemExit(f"{tid}: record {rp} is for {rec.get('task_id')}")
        if rec is not None:
            s, trace, env, spawn = rerun_spawn(rec, card)
            idx = np.unique(np.r_[pick_frames(trace), len(trace["t_s"]) - 1])  # always ends on the last step
        else:
            s, (trace, env) = None, reset_only(card)
            spawn, idx = trace["robot_base_pose"][0], np.array([0])
        cam = camera(trace, pub.robot, env.gt0, robot_points(env.m, env.map.bodies, env.qpos_log, env.mocap_log, idx))
        frames = render(env.m, env.gt0, pub.family, env.qpos_log, env.mocap_log, idx, cam,
                        trail_of(trace, pub.robot) if rec is not None else None)
        rows, series, sc = predicate_rows(card.test, trace)
        start = next((e for e in env.gt0.entities if e.id == "start"), None)
        named = sorted({x for dct in card.test.predicates + card.test.graded for x in dct.get("args", [])})
        keep = ("t_s", "robot_base_pose", *[k for k in trace if k.startswith("entity_pose/")])
        z = {"frames": frames, "frame_idx": idx, "frame_t": trace["t_s"][idx], "pred_series": series,
             **{f"tr/{k}": trace[k] for k in keep}}
        prog = Program.from_json(rec["best_program_json"]) if rec is not None else None
        meta = {"task_id": tid, "split": card.split, "source": card.source, "family": pub.family,
                "robot": pub.robot.name, "goal": pub.goal, "command": pub.command, "horizon_s": card.test.horizon_s,
                "record": str(rp) if rp else None, "seed": rec["config"]["seed"] if rec else None,
                "backend": rec["config"]["backend"] if rec else None,
                "oracle": {k: rec["best_score"].get(k) for k in ("success", "score", "status", "sim_s")} if rec else None,
                "rerun": s, "rubric": sc, "predicates": rows, "named": named,
                "program": prog.to_text() if prog else None, "program_short": short_program(prog) if prog else None,
                "start": None if start is None else np.asarray(start.pose).tolist(), "spawn": np.asarray(spawn).tolist(),
                "targets": [{"xyz": list(dct["pose"][:3]), "tol_m": float(dct.get("tol_m", 0.02))}
                            for dct in card.test.predicates if dct.get("pred") == "at_pose" and "pose" in dct],
                "entities": [{"id": e.id, "kind": e.kind, "pose": np.asarray(e.pose).tolist(),
                              "extent": None if e.extent is None else np.asarray(e.extent).tolist(),
                              "points": None if e.points is None else np.asarray(e.points)[:, :2].tolist()}
                             for e in env.gt0.entities if e.kind in ("object", "fixture", "region", "path")],
                "geoms": scene_geoms(env, env.qpos_log[0], env.mocap_log[0]), "camera": cam}
        _atomic(nz, lambda p: np.savez_compressed(open(p, "wb"), **z))
        _atomic(js, lambda p: p.write_text(json.dumps(meta)))
        print(f"{tid}: record {meta['oracle']} rerun {s} rubric {sc['success']}", flush=True)
    return 0


def spawn_check(meta: dict) -> tuple[str, bool]:
    # -> (text, ok): the card's start pose vs the base pose right after reset
    sp = np.asarray(meta["spawn"])
    txt = f"spawn ({sp[0]:.2f}, {sp[1]:.2f}, yaw {math.degrees(_yaw(sp[3:7])):.0f} deg)"
    if meta["start"] is None:
        return f"card has no start pose; {txt}", True
    st = np.asarray(meta["start"])
    dxy = float(np.linalg.norm(sp[:2] - st[:2]))
    dyaw = abs((math.degrees(_yaw(sp[3:7]) - _yaw(st[3:7])) + 180.0) % 360.0 - 180.0)
    ok = dxy <= 0.15 and dyaw <= 15.0
    return (f"card start ({st[0]:.2f}, {st[1]:.2f}, yaw {math.degrees(_yaw(st[3:7])):.0f} deg) vs {txt}: "
            f"off by {dxy:.2f} m, {dyaw:.0f} deg"), ok


def draw_topdown(ax, meta: dict, z: dict) -> None:
    from matplotlib.patches import Circle, Polygon
    named = set(meta["named"])
    for g in sorted(meta["geoms"], key=lambda g: g["ztop"]):
        kw = dict(facecolor=(*g["rgba"][:3], 0.55), edgecolor="black" if g["id"] in named else "none", lw=0.8)
        ax.add_patch(Circle(g["c"], g["r"], **kw) if "c" in g else Polygon(g["xy"], closed=True, **kw))
    pts = []
    for e in meta["entities"]:
        if e["kind"] == "region" and e["id"] != "start":
            if e["points"] is not None:
                poly = np.asarray(e["points"])
            else:  # oriented box footprint
                y, (hx, hy) = _yaw(e["pose"][3:7]), e["extent"][:2]
                c, s = math.cos(y), math.sin(y)
                poly = np.array([[sx * hx, sy * hy] for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]) @ \
                    np.array([[c, s], [-s, c]]) + np.asarray(e["pose"][:2])
            col = "#2ca02c" if e["id"] in named else "0.6"
            ax.add_patch(Polygon(poly, closed=True, fill=False, ls="--", lw=1.6, edgecolor=col))
            ax.text(*poly.mean(0), e["id"], color=col, fontsize=8, ha="center", va="center", clip_on=True)
            if e["id"] in named:
                pts.append(poly)
        elif e["kind"] == "path" and e["points"] is not None:
            p = np.asarray(e["points"])
            ax.plot(p[:, 0], p[:, 1], ":", color="0.45", lw=1.0)
        elif e["kind"] in ("object", "fixture") and e["id"] in named:
            ax.text(e["pose"][0], e["pose"][1], " " + e["id"], fontsize=7.5, color="0.1", va="bottom", clip_on=True)
            pts.append(np.asarray(e["pose"][:2])[None])
    for k in [k for k in z if k.startswith("tr/entity_pose/")]:  # named objects that moved: their paths
        i, p = k[len("tr/entity_pose/"):], z[k][:, :2]
        if i in named and np.ptp(p, axis=0).max() > 0.005 and i not in ("base", "ee"):
            ax.plot(p[:, 0], p[:, 1], "-", color="0.15", lw=1.0)
            ax.plot(*p[-1], "o", color="0.15", ms=3.5)
    for tg in meta.get("targets", []):  # at_pose targets given as a pose, with their tolerance
        ax.add_patch(Circle(tg["xyz"][:2], tg["tol_m"], fill=False, edgecolor="#2ca02c", lw=1.4))
        ax.plot(*tg["xyz"][:2], "*", color="#2ca02c", ms=11, label="at_pose target")
        pts.append(np.asarray(tg["xyz"][:2])[None])
    base = z["tr/robot_base_pose"][:, :2]
    pts += [base]
    if len(base) > 1:
        ax.plot(base[:, 0], base[:, 1], "-", color="#ff7f0e", lw=1.8)
    if meta["family"] in CAM and "tr/entity_pose/ee" in z:
        ee = z["tr/entity_pose/ee"][:, :2]
        ax.plot(ee[:, 0], ee[:, 1], "-", color="#9467bd", lw=1.4)
        ax.plot(*ee[-1], "s", color="#9467bd", ms=4)
        pts.append(ee)
    if meta["start"] is not None:
        pts.append(np.asarray(meta["start"][:2])[None])
    p = np.concatenate(pts)
    lo, hi = p.min(0), p.max(0)
    half = max(float((hi - lo).max()) / 2 * 1.2, 0.35 if meta["family"] in CAM else 2.0)
    mid = (lo + hi) / 2
    L = 0.12 * half
    for pose, col, lab in ((meta["start"], "#1f77b4", "card start"), (meta["spawn"], "#d62728", "actual spawn")):
        if pose is None:
            continue
        y = _yaw(pose[3:7])
        ax.annotate("", xy=(pose[0] + L * math.cos(y), pose[1] + L * math.sin(y)), xytext=(pose[0], pose[1]),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=2.2))
        ax.plot(pose[0], pose[1], "o", color=col, ms=6, mfc="none" if lab == "card start" else col, label=lab)
    if len(base) > 1:
        ax.plot(*base[-1], "x", color="#d62728", ms=8, mew=2, label="final base")
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=7, length=2)
    ax.legend(loc="upper right", fontsize=7, frameon=False)


def figure_sheet(meta: dict, z: dict, path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    rows, series = meta["predicates"], z["pred_series"]
    sc = meta["rubric"]
    extra = [f"graded {k} = {v:.2f}" for k, v in sc["graded"].items()] + \
        [f"penalty {k} = {v:.2f}" for k, v in sc["penalties"].items()]
    prog = meta["program_short"] or "no oracle record: reset scene at t = 0 only"
    hb = max(0.3 * len(rows) + 0.17 * len(extra) + 1.1, 0.15 * (prog.count("\n") + 1) + 0.4, 2.4)
    fig = plt.figure(figsize=(20, 1.3 + 6.4 + hb))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.3, 6.4, hb], width_ratios=[6.6, 13.4], wspace=0.05, hspace=0.12,
                          left=0.01, right=0.99, top=0.99, bottom=0.01)
    head = fig.add_subplot(gs[0, :])
    head.axis("off")
    head.text(0.0, 0.85, f"“{meta['command']}”", fontsize=16, va="center")
    head.text(0.0, 0.55, f"{meta['split']}  {meta['task_id']}    {meta['robot']} ({meta['family']}), goal {meta['goal']},"
              f" source {meta['source']}, horizon {meta['horizon_s']:.0f} s", fontsize=10, color="0.3", va="center")
    if meta["oracle"] is not None:
        rr, orc = meta["rerun"], meta["oracle"]
        same = rr["success"] == orc["success"] and abs(rr["score"] - orc["score"]) <= 0.05
        txt = (f"record {_fmt(orc)} ({orc['status']}, {orc['sim_s']:.1f} s)    re-run seed {meta['seed']} "
               f"{_fmt(rr)} ({rr['status']}, {rr['sim_s']:.1f} s)    "
               + ("reproduced" if same else "NOT REPRODUCED"))
        head.text(0.0, 0.3, txt, fontsize=10, color="0.3" if same else "#d62728", va="center")
    else:
        head.text(0.0, 0.3, "no oracle record: scene at reset (t = 0); predicates judged on that state",
                  fontsize=10, color="0.3", va="center")
    st, ok = spawn_check(meta)
    head.text(0.0, 0.05, st, fontsize=10, color="0.3" if ok else "#d62728", va="center")
    draw_topdown(fig.add_subplot(gs[1, 0]), meta, z)
    frames, ft = z["frames"], z["frame_t"]
    sub = gs[1, 1].subgridspec(2, 3, wspace=0.02, hspace=0.04) if len(frames) > 1 else gs[1, 1].subgridspec(1, 1)
    for j in range(len(frames)):
        a = fig.add_subplot(sub[j // 3, j % 3] if len(frames) > 1 else sub[0, 0])
        a.imshow(frames[j])
        a.axis("off")
        last = j == len(frames) - 1 and len(frames) > 1
        a.text(0.03, 0.04, f"t = {ft[j]:.1f} s" + ("  (last step)" if last else ""), transform=a.transAxes,
               fontsize=10, color="white", bbox=dict(facecolor="black", alpha=0.45, lw=0, pad=2))
    # bottom row: predicate truth over time (labels in the left spacer), rubric values under it, program right
    bot = gs[2, :].subgridspec(2, 2, width_ratios=[9.6, 10.4], height_ratios=[0.3 * len(rows) + 0.5,
                                                                             0.17 * len(extra) + 0.6], hspace=0.3)
    pa = fig.add_subplot(bot[0, 0].subgridspec(1, 2, width_ratios=[4.4, 5.2], wspace=0.0)[0, 1])
    t = z["tr/t_s"]
    t1 = t[-1] if t[-1] > t[0] else t[0] + 1.0
    if len(rows):
        pa.imshow(series.astype(float), aspect="auto", cmap=ListedColormap(["#e8a09a", "#8fd18f"]), vmin=0, vmax=1,
                  extent=[t[0], t1, len(rows) - 0.5, -0.5], interpolation="nearest")
    pa.set_yticks(range(len(rows)))
    pa.set_yticklabels([textwrap.shorten(r["text"], 64) + ("  [inv]" if r["kind"] == "invariant" else "")
                        for r in rows], fontsize=7.5)
    for i, r in enumerate(rows):
        pa.text(1.01, i, "pass" if r["final"] else "FAIL", transform=pa.get_yaxis_transform(), fontsize=8,
                va="center", color="#2a7a2a" if r["final"] else "#d62728", weight="bold")
    pa.tick_params(axis="x", labelsize=7, length=2)
    pa.set_xlabel("t (s)", fontsize=8, labelpad=1)
    ga = fig.add_subplot(bot[1, 0])
    ga.axis("off")
    ga.text(0.0, 0.95, "\n".join([f"re-run rubric: {_fmt(sc)}"] + extra), fontsize=8, va="top", family="monospace")
    pr = fig.add_subplot(bot[:, 1])
    pr.axis("off")
    blocks = ["STAGE" + b for b in prog.split("STAGE")[1:]] or [prog]
    k = min(2, len(blocks))
    per = math.ceil(len(blocks) / k)
    for c in range(k):
        pr.text(0.04 + c * 0.5, 1.0, "\n".join(x.rstrip("\n") for x in blocks[c * per:(c + 1) * per]),
                family="monospace", fontsize=8, va="top", ha="left", transform=pr.transAxes, color="0.15")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def cmd_sheet(a) -> int:
    import matplotlib
    matplotlib.use("Agg")
    out, png = Path(a.out), Path(a.png_dir)
    names = [stem(t) for t in a.cards.split(",")] if a.cards else sorted(p.stem for p in out.glob("*.json"))
    for s in names:
        meta, z = json.loads((out / f"{s}.json").read_text()), dict(np.load(out / f"{s}.npz"))
        p = png / meta["split"] / f"{s}.png"
        figure_sheet(meta, z, p)
        print(p, flush=True)
    return 0


# ---- verdicts: data/v2/reviews/<split>/<stem>.json ----

def validate_verdict(d: dict) -> dict:
    """Raise ValueError unless d is one well-formed verdict (keys VERDICT_KEYS); returns d."""
    from datetime import datetime
    if not isinstance(d, dict) or set(d) != set(VERDICT_KEYS):
        raise ValueError(f"verdict keys must be {VERDICT_KEYS}, got {sorted(d) if isinstance(d, dict) else d!r}")
    for k in ("task_id", "reviewer", "sheet"):
        if not isinstance(d[k], str) or not d[k]:
            raise ValueError(f"{k} must be a non-empty string")
    if d["split"] not in REVIEW_SPLITS:
        raise ValueError(f"split must be one of {REVIEW_SPLITS}")
    if d["verdict"] not in VERDICTS:
        raise ValueError(f"verdict must be one of {VERDICTS}")
    r = d["reasons"]
    if not isinstance(r, list) or len(set(r)) != len(r) or any(x not in REASONS for x in r):
        raise ValueError(f"reasons must be distinct codes from {REASONS}, got {r!r}")
    if (d["verdict"] == "approve") != (not r):
        raise ValueError("approve takes no reasons; reject and fix take at least one")
    if not isinstance(d["note"], str) or (d["verdict"] != "approve" and not d["note"]):
        raise ValueError("note must be a string, non-empty for reject and fix")
    if d["record"] is not None and (not isinstance(d["record"], str) or not d["record"]):
        raise ValueError("record must be null or a path")
    datetime.fromisoformat(d["reviewed_at"])
    return d


def make_verdict(task_id: str, split: str, verdict: str, reasons: list[str], note: str, reviewer: str,
                 sheet: str, record: str | None = None, reviewed_at: str | None = None) -> dict:
    from datetime import datetime, timezone
    at = reviewed_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    return validate_verdict({"task_id": task_id, "split": split, "verdict": verdict, "reasons": list(reasons),
                             "note": note, "reviewer": reviewer, "record": record, "sheet": sheet,
                             "reviewed_at": at})


def write_verdict(d: dict, root: Path = REVIEWS) -> Path:
    validate_verdict(d)
    p = Path(root) / d["split"] / f"{stem(d['task_id'])}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    _atomic(p, lambda q: q.write_text(json.dumps(d, indent=1) + "\n"))
    return p


def load_verdicts(split: str | None = None, root: Path = REVIEWS) -> dict[str, dict]:
    """task_id -> verdict for one split (or both), every file validated and checked against its folder and name."""
    out: dict[str, dict] = {}
    for sp in [split] if split else REVIEW_SPLITS:
        for p in sorted((Path(root) / sp).glob("*.json")):
            d = validate_verdict(json.loads(p.read_text()))
            if d["split"] != sp or stem(d["task_id"]) != p.stem:
                raise ValueError(f"{p}: holds {d['split']}/{d['task_id']}")
            out[d["task_id"]] = d
    return out


def approved(split: str | None = None, root: Path = REVIEWS) -> set[str]:
    return {t for t, d in load_verdicts(split, root).items() if d["verdict"] == "approve"}


def cmd_verdict(a) -> int:
    d = make_verdict(a.task_id, card_split(a.task_id), a.verdict, [x for x in a.reasons.split(",") if x], a.note,
                     a.reviewer, a.sheet, a.record or None)
    print(write_verdict(d))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--oracle-dir", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--examples", required=True, help="comma-separated <round>/<task_id>")
    r.add_argument("--rerender", action="store_true")
    f = sub.add_parser("figure")
    f.add_argument("--out", required=True)
    f.add_argument("--png-dir", default=str(ROOT / "data" / "previews" / "v2_examples"))
    f.add_argument("--order", default="", help="comma-separated task ids (default: all, sorted)")
    v = sub.add_parser("review")
    v.add_argument("--cards", required=True, help="comma-separated train or val task ids")
    v.add_argument("--records", default="", help="comma-separated oracle record dirs, newest round first")
    v.add_argument("--out", required=True)
    s = sub.add_parser("sheet")
    s.add_argument("--out", required=True)
    s.add_argument("--png-dir", default=str(ROOT / "data" / "previews" / "v2_review"))
    s.add_argument("--cards", default="", help="comma-separated task ids (default: all in --out)")
    d = sub.add_parser("verdict")
    d.add_argument("--task-id", required=True)
    d.add_argument("--verdict", required=True, choices=VERDICTS)
    d.add_argument("--reasons", default="", help=f"comma-separated codes from {','.join(REASONS)}")
    d.add_argument("--note", default="")
    d.add_argument("--reviewer", required=True)
    d.add_argument("--sheet", required=True)
    d.add_argument("--record", default="")
    a = ap.parse_args(argv)
    return {"run": cmd_run, "figure": cmd_figure, "review": cmd_review, "sheet": cmd_sheet,
            "verdict": cmd_verdict}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
