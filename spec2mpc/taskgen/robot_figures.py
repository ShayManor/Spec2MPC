"""Figures for the procedural robots (spec2mpc/taskgen/robots.py), into data/previews/taskgen/:
  gallery   rendered sample of robots across families (needs an OpenGL backend: MUJOCO_GL=egl on a GPU host)
  funnel    robots passing each validation stage, per family
  coverage  robots x task types assignment matrix, with robots per type

  MUJOCO_GL=egl python -m spec2mpc.taskgen.robot_figures tiles --n 24   (GPU host: renders into the OPS dir)
  python -m spec2mpc.taskgen.robot_figures gallery funnel coverage
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from spec2mpc.taskgen import robots as R

OUT = R.ROOT / "data" / "previews" / "taskgen"
FAM_COLOR = {"arm": "#4C72B0", "mobile_base": "#55A868", "rover2d": "#C44E52", "kart": "#DD8452",
             "quadrotor": "#8172B3"}
FAM_LABEL = {"arm": "arm", "mobile_base": "mobile base", "rover2d": "rover", "kart": "kart", "quadrotor": "multirotor"}


def describe(r: dict) -> str:
    g, f = r["gen"], r["family"]
    if f == "arm":
        return f"{g['dof']}-DOF, {'gripper' if g['gripper'] else 'no gripper'}, reach {g['reach_m']:.2f} m"
    if f == "mobile_base":
        return f"{g['kind']} {2 * g['half_len_m']:.2f} x {2 * g['half_wid_m']:.2f} m, {g['v_max_mps']:.1f} m/s"
    if f == "rover2d":
        return f"{2 * g['half_len_m']:.2f} x {2 * g['half_wid_m']:.2f} m, {g['v_max_mps']:.1f} m/s"
    if f == "kart":
        return f"wheelbase {g['wheelbase_m']:.2f} m, {g['drive']}, {g['mass_kg']:.0f} kg"
    return f"{g['n_rotors']} rotors, arm {g['arm_m']:.2f} m, {g['mass_kg']:.1f} kg"


def render(name: str, size: int = 320) -> np.ndarray:
    import mujoco
    R.register_robots()
    rob = R.robot(name, None)
    from spec2mpc.robots.v2.registry import robot_mjspec
    s = robot_mjspec(rob.mjcf_path)
    s.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
    s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[10, 10, 0.1], rgba=[0.93, 0.93, 0.93, 1])
    m = s.compile()
    d = mujoco.MjData(m)
    if m.nkey:
        d.qpos[:] = m.key_qpos[0]
    mujoco.mj_forward(m, d)
    gs = [g for g in range(m.ngeom) if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE]
    lo = np.min([d.geom_xpos[g] - m.geom_rbound[g] for g in gs], 0)
    hi = np.max([d.geom_xpos[g] + m.geom_rbound[g] for g in gs], 0)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (lo + hi) / 2
    cam.distance = 1.9 * float(np.max(hi - lo))
    cam.azimuth, cam.elevation = 135.0, -22.0
    with mujoco.Renderer(m, size, size) as r:
        r.update_scene(d, cam)
        return r.render()


def pick_gallery(n: int, seed: int = 0) -> list[dict]:
    rows = [r for r in R.read_jsonl(R.MANIFEST) if r.get("valid")] or R.read_jsonl(R.MANIFEST)
    rng = np.random.default_rng(seed)
    fams = [f for f in R.GEN_FAMILIES if any(r["family"] == f for r in rows)]
    per = {f: max(1, round(n * sum(r["family"] == f for r in rows) / len(rows))) for f in fams}
    while sum(per.values()) > n:
        per[max(per, key=per.get)] -= 1
    while sum(per.values()) < n:
        per[min(per, key=per.get)] += 1
    pick = []
    for f in fams:
        fr = [r for r in rows if r["family"] == f]
        pick += [fr[i] for i in sorted(rng.choice(len(fr), min(per[f], len(fr)), replace=False))]
    return pick


TILES = R.OPS / "gallery_tiles.npz"


def tiles(n: int) -> Path:
    # render step (needs OpenGL, no matplotlib): one image per picked robot into TILES
    pick = pick_gallery(n)
    np.savez_compressed(TILES, names=np.array([r["name"] for r in pick]),
                        imgs=np.stack([render(r["name"]) for r in pick]))
    return TILES


def gallery(n: int) -> Path:
    import matplotlib.pyplot as plt
    z = np.load(TILES)
    rows = {r["name"]: r for r in R.read_jsonl(R.MANIFEST)}
    pick = [rows[str(k)] for k in z["names"]]
    cols = 6
    nr = int(np.ceil(len(pick) / cols))
    fig, axs = plt.subplots(nr, cols, figsize=(cols * 2.6, nr * 2.9))
    for ax in axs.flat:
        ax.axis("off")
    for ax, r, im in zip(axs.flat, pick, z["imgs"]):
        ax.imshow(im)
        ax.set_title(f"{r['name']}\n{describe(r)}", fontsize=7.5, color=FAM_COLOR[r["family"]])
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "robot_gallery.png"
    fig.savefig(p, dpi=130)
    return p


def funnel() -> Path:
    import matplotlib.pyplot as plt
    rows = R.read_jsonl(R.MANIFEST)
    stages = list(R.STAGES) + ["tasks>=3"]
    labels = ["generated", "compiles", "frames", "passive", "planner=plant", "default task", ">=3 task types"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for f in R.GEN_FAMILIES:
        fr = [r for r in rows if r["family"] == f]
        if not fr:
            continue
        ys = [len(fr)]
        alive = fr
        for s in stages:
            if s == "tasks>=3":
                alive = [r for r in alive if sum((r.get("checks") or {}).values()) >= 3]
            else:
                alive = [r for r in alive if (r.get("funnel") or {}).get(s, {}).get("ok")]
            ys.append(len(alive))
        ax.plot(range(len(ys)), ys, "-o", color=FAM_COLOR[f], lw=2, ms=4)
        ax.annotate(f"{FAM_LABEL[f]}  {ys[-1]}/{ys[0]}", (len(ys) - 1, ys[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", color=FAM_COLOR[f], fontsize=9)
    ax.set_xticks(range(len(labels)), labels, rotation=25, ha="right")
    ax.set_ylabel("robots")
    ax.set_xlim(-0.2, len(labels) + 0.9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "robot_funnel.png"
    fig.savefig(p, dpi=150)
    return p


def coverage() -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    asg = R.read_jsonl(R.ASSIGN)
    fams = [f for f in R.GEN_FAMILIES if any(a["family"] == f for a in asg)]
    types = []
    for f in fams:
        for a in asg:
            if a["family"] == f:
                types += [t for t in a["eligible"] if t not in types]
    asg = sorted(asg, key=lambda a: (fams.index(a["family"]), a["robot"]))
    M = np.zeros((len(asg), len(types)))
    for i, a in enumerate(asg):
        for t in a["eligible"]:
            M[i, types.index(t)] = 1
        for t in a["types"]:
            M[i, types.index(t)] = 2 + fams.index(a["family"])
    cmap = ListedColormap(["white", "#e6e6e6"] + [FAM_COLOR[f] for f in fams])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 7.5), gridspec_kw={"width_ratios": [3, 1.2]})
    ax.imshow(M, aspect="auto", interpolation="nearest", cmap=cmap, vmin=0, vmax=1 + len(fams))
    ax.set_xticks(range(len(types)), types, rotation=90, fontsize=7)
    ax.set_yticks([])
    y0 = 0
    for f in fams:
        n = sum(a["family"] == f for a in asg)
        ax.text(-0.8, y0 + n / 2, f"{FAM_LABEL[f]}\n{n} robots", ha="right", va="center", color=FAM_COLOR[f],
                fontsize=9)
        y0 += n
    left = np.zeros(len(types))
    for k, f in enumerate(fams):  # robots assigned per type, stacked by family
        n = (M == 2 + k).sum(0)
        bx.barh(range(len(types)), n, left=left, color=FAM_COLOR[f], label=FAM_LABEL[f])
        left += n
    bx.legend(frameon=False, fontsize=8, loc="lower right")
    bx.set_yticks(range(len(types)), types, fontsize=7)
    bx.invert_yaxis()
    bx.set_xlabel("robots assigned")
    for s in ("top", "right"):
        bx.spines[s].set_visible(False)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "robot_task_coverage.png"
    fig.savefig(p, dpi=140)
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+", choices=("tiles", "gallery", "funnel", "coverage"))
    ap.add_argument("--n", type=int, default=24)
    a = ap.parse_args()
    for w in a.what:
        print({"tiles": lambda: tiles(a.n), "gallery": lambda: gallery(a.n), "funnel": funnel,
               "coverage": coverage}[w]())


if __name__ == "__main__":
    main()
