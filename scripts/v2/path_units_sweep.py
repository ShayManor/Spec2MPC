"""follow_path progress units: closed-loop sweep over path length and w_progress (data/previews/v2_path_progress_units.png).

One item = one (family, shape, length): every program x seed runs as one lockstep batch on the oracle's Batcher
(same planning settings as the R0b oracle: plan_coarse, plan_dt 0.02), on a flat floor with one path from the
robot's start and a goal region at its end. Progress is in metres (costs.py _follow_path). The programs:
  metres   w_progress in W_METRES
  old      the pre-switch cost (progress as a fraction of L) with the oracle seed weight clip(4 L, 1, 100); the old
           cost equals the metres cost with w_progress / L plus a per-plan constant, so it runs as that
  reach    w_progress / (vmax * horizon_s) for w in W_REACH (progress per robot reach, reference only)
  old_fixed  (--set old_fixed, its own --out) the old cost with one fixed weight w in W_OLD_FIXED on every length
Output: <out>/<family>_<shape>_<L>.json, written atomically; an existing file is skipped (resumable).

  python scripts/v2/path_units_sweep.py run --family rover2d --shape straight --length 10 --out DIR
  python scripts/v2/path_units_sweep.py plot --out DIR [DIR ...]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROBOTS = {"rover2d": "rover2d", "mobile_base": "diffdrive"}
LENGTHS = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0)
SHAPES = ("straight", "curved")
W_METRES = (0.3, 1.0, 3.0, 10.0, 30.0)
W_REACH = (1.0, 10.0)
W_OLD_FIXED = (3.0, 10.0, 30.0)
SEEDS = (0, 1, 2, 3, 4)
FLAT = ('<mujoco model="flat"><worldbody><body name="floor"><geom name="floor_g0" type="plane" size="200 200 0.1"/>'
        '</body></worldbody></mujoco>')


def path_points(shape: str, length: float, start: np.ndarray) -> np.ndarray:
    # [N, 3] polyline of arc length `length` from start, heading +x; curved: y = 0.5 sin(2 pi x / 4) (radius >= 0.8 m)
    x = np.linspace(0.0, 2.0 * length, int(400 * max(length, 1.0)))
    y = np.zeros_like(x) if shape == "straight" else 0.5 * np.sin(2 * np.pi * x / 4.0)
    s = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    sq = np.linspace(0.0, length, max(3, int(np.ceil(length / 0.1)) + 1))
    xy = np.c_[np.interp(sq, s, x), np.interp(sq, s, y)]
    return np.c_[xy + start[:2], np.full(len(xy), start[2])]


def project(p: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # p [T, 2], pts [N, 2] -> arc length [T], distance to the path [T]
    a, ab = pts[:-1], np.diff(pts, axis=0)
    seg = np.linalg.norm(ab, axis=1)
    u = np.clip(np.einsum("tnd,nd->tn", p[:, None] - a[None], ab) / np.maximum(seg ** 2, 1e-12), 0.0, 1.0)
    d = np.linalg.norm(p[:, None] - (a[None] + u[..., None] * ab[None]), axis=-1)
    k = np.argmin(d, axis=1)
    s0 = np.r_[0.0, np.cumsum(seg)][:-1]
    return s0[k] + u[np.arange(len(p)), k] * seg[k], d[np.arange(len(p)), k]


def run(a) -> None:
    from spec2mpc.core import Entity, Program, Scene, Stage, Term
    from spec2mpc.mpc.sampling.adapter import clip_to_floors, physical_limits
    from spec2mpc.mpc.sampling.env import MjSimEnv
    from spec2mpc.oracle.batch import Batcher, run_programs
    from spec2mpc.robots.v2 import load_robot
    out = Path(a.out) / f"{a.family}_{a.shape}_{a.length:g}.json"
    if out.exists():
        print(f"{out} exists, skipping")
        return
    robot = load_robot(a.family, ROBOTS[a.family], None)
    vmax = physical_limits(robot)["base_speed_mps"] * clip_to_floors({}, robot).get("speed", 1.0)
    horizon_s = float(robot.runtime.get("horizon_s", 1.0))
    L = float(a.length)
    env = MjSimEnv(robot)
    start = env.reset_world(FLAT, Scene([], None, 0.0), 0).get("base").pose[:3]
    pts = path_points(a.shape, L, start)
    q = np.array([1.0, 0, 0, 0])
    path = Entity("path_0", "path", "path", np.r_[pts[0], q], None, pts, None)
    end = pts[-1]
    goal = Entity("goal_0", "goal", "region", np.r_[end, q], np.array([0.2, 0.2, 0.5]),
                  end + np.array([[0.2, 0.2, 0], [-0.2, 0.2, 0], [-0.2, -0.2, 0], [0.2, -0.2, 0]]), None)
    world = (FLAT, Scene([path, goal], None, 0.0))
    MjSimEnv.world_of = lambda self, task: world  # every episode of this item runs on this world
    pub = SimpleNamespace(robot=robot, task_id=f"path_units/{a.family}/{a.shape}/{L:g}", goal=None)
    progs = [("metres", w, w) for w in W_METRES] + [("old", float(np.clip(4 * L, 1, 100)), float(np.clip(4 * L, 1, 100)) / L)]
    progs += [("reach", w, w / (vmax * horizon_s)) for w in W_REACH]
    if a.set == "old_fixed":  # the old cost with one fixed weight on every length
        progs = [("old_fixed", w, w / L) for w in W_OLD_FIXED]
    programs, seeds, tags = [], [], []
    for variant, w_nominal, w_metres in progs:
        fp = Term("follow_path", ["base", "path_0"], {"w_progress": float(w_metres), "w_contour": 1.0})
        prog = Program([Stage([fp], Term("dist_below", ["base", "goal_0"], {"d": 0.25}))])
        for sd in SEEDS:
            programs.append(prog), seeds.append(sd), tags.append((variant, w_nominal, w_metres, sd))
    max_s = min(3.0 * L / vmax + 10.0, 150.0)

    def metrics(tr: dict) -> dict:
        p = tr["entity_pose/base"][:, :2]
        s, d = project(p, pts[:, :2])
        v = np.linalg.norm(np.diff(p, axis=0), axis=1) / np.maximum(np.diff(tr["t_s"]), 1e-9)
        return {"success": True, "score": 0.0, "progress_m": float(s[-1]), "contour_rms_m": float(np.sqrt(np.mean(d ** 2))),
                "contour_max_m": float(d.max()), "speed_p95_mps": float(np.percentile(v, 95)) if len(v) else 0.0}

    batcher = Batcher(robot, plan_coarse=True, plan_dt=0.02, backend=a.backend)
    rate = float(robot.runtime.get("control_rate_hz", 50.0))
    t0 = time.time()
    res = run_programs(pub, programs, seeds, max_s, batcher, metrics, replan_every=max(1, round(rate / 50.0)))
    rows = []
    for (variant, w_nominal, w_metres, sd), r in zip(tags, res):
        r.pop("success", None), r.pop("score", None)
        sim_s = max(r.get("sim_s", 0.0), 1e-9)
        rows.append({"variant": variant, "w": w_nominal, "w_metres": w_metres, "seed": sd, **r,
                     "done": r["status"] == "done", "speed_frac": r.get("progress_m", 0.0) / sim_s / vmax})
    data = {"family": a.family, "robot": ROBOTS[a.family], "shape": a.shape, "length_m": L, "vmax_mps": vmax,
            "horizon_s": horizon_s, "control_rate_hz": rate, "max_s": max_s, "wall_s": time.time() - t0, "rows": rows}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name("." + out.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, out)
    print(f"wrote {out} in {data['wall_s']:.0f} s")


def load(dirs: list[str]) -> list[dict]:
    return [json.loads(p.read_text()) for d in dirs for p in sorted(Path(d).glob("*.json"))]


def plot(a) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    items = load(a.out)
    fams = [f for f in ROBOTS if any(i["family"] == f for i in items)]
    cols = [("old_fixed", "fraction of L, fixed w"), ("old", "fraction of L, w = clip(4L, 1, 100)"),
            ("metres", "metres, fixed w")]
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(len(fams), len(cols), figsize=(12, 3.2 * len(fams)), sharex=True, sharey=True,
                             squeeze=False)
    for r, fam in enumerate(fams):
        for c, (variant, title) in enumerate(cols):
            ax = axes[r, c]
            for shape, ls in (("straight", "-"), ("curved", "--")):
                its = sorted((i for i in items if i["family"] == fam and i["shape"] == shape), key=lambda i: i["length_m"])
                ws = {"metres": W_METRES, "old_fixed": W_OLD_FIXED}.get(variant, (None,))
                for k, w in enumerate(ws):
                    xs, ys, done = [], [], []
                    for it in its:
                        rr = [x for x in it["rows"] if x["variant"] == variant and (w is None or x["w"] == w)]
                        if rr:
                            xs.append(it["length_m"])
                            ys.append(np.mean([x.get("speed_p95_mps", 0.0) / it["vmax_mps"] for x in rr]))
                            done.append(np.mean([x["done"] for x in rr]))
                    color = "black" if w is None else cmap(W_METRES.index(w) / (len(W_METRES) - 1) * 0.9)
                    ax.plot(xs, ys, ls, color=color, lw=1.6, label=(f"w = {w:g}" if shape == "straight" and w else None))
                    xs_f = [x for x, dn in zip(xs, done) if dn < 1.0]
                    ys_f = [y for y, dn in zip(ys, done) if dn < 1.0]
                    ax.plot(xs_f, ys_f, "x", color=color, ms=6, mew=1.5)
            ax.set_xscale("log")
            ax.set_xticks(LENGTHS)
            ax.set_xticklabels([f"{x:g}" for x in LENGTHS])
            ax.spines[["top", "right"]].set_visible(False)
            if r == 0:
                ax.set_title(title, fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{ROBOTS[fam]}\ncruise speed / vmax")
            if r == len(fams) - 1:
                ax.set_xlabel("path length (m)")
    axes[0, -1].legend(frameon=False, fontsize=8, loc="center right")
    axes[0, 1].plot([], [], "-", color="black", label="straight")
    axes[0, 1].plot([], [], "--", color="black", label="curved")
    axes[0, 1].plot([], [], "x", color="black", label="not all runs finished")
    axes[0, 1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(a.fig, dpi=150)
    print(a.fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="op", required=True)
    s = sub.add_parser("run")
    s.add_argument("--family", choices=sorted(ROBOTS), required=True)
    s.add_argument("--shape", choices=SHAPES, required=True)
    s.add_argument("--length", type=float, required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--backend", default="mjx")
    s.add_argument("--set", choices=("main", "old_fixed"), default="main")
    s = sub.add_parser("plot")
    s.add_argument("--out", nargs="+", required=True)
    s.add_argument("--fig", default="data/previews/v2_path_progress_units.png")
    a = ap.parse_args()
    run(a) if a.op == "run" else plot(a)
