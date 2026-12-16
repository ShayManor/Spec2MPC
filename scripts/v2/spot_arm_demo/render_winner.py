from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
import time
from pathlib import Path

os.environ["MUJOCO_GL"] = "egl"

import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, "/depot/labi/data/manors_vlc_v6/eval/spot_arm_demo")
sys.path.insert(0, "/depot/labi/data/manors_vlc_v6/eval/spot_hierfix_v2/code_head_spotfix_v2")

from spec2mpc.core import Program, from_jsonable
from spot_arm_controller import SpotArmLabController, draw_hud

DEMO_DIR = Path("/depot/labi/data/manors_vlc_v6/eval/spot_arm_demo")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--azimuth", type=float, default=-120.0)
    ap.add_argument("--elevation", type=float, default=-24.0)
    ap.add_argument("--distance", type=float, default=2.85)
    args = ap.parse_args()

    prog_data = json.loads((DEMO_DIR / "spot_arm_vlc_program.json").read_text())
    vlc_data = json.loads((DEMO_DIR / "vlc_candidates.json").read_text())
    prog = Program.from_json(prog_data["program"])
    cmd = prog_data["command"]
    scene = from_jsonable(vlc_data["scene"])

    ctrl = SpotArmLabController()
    renderer = mujoco.Renderer(ctrl.m, height=540, width=960)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = args.distance
    cam.elevation = args.elevation
    cam.azimuth = args.azimuth
    lookat = np.array([0.85, 0.25, 0.48], dtype=np.float64)

    frames_dir = DEMO_DIR / ("preview_frames" if args.preview else "frames")
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("*.png"):
        old.unlink()

    frame_meta = []
    frame_idx = [0]
    t0 = time.time()

    def on_frame(d: mujoco.MjData, hud: dict) -> None:
        nonlocal lookat
        bx, by, bz = d.xpos[ctrl.ll.base]
        target_look = np.array([0.70 * bx + 0.30 * 1.65, 0.70 * by + 0.30 * 0.75, 0.48])
        lookat = 0.93 * lookat + 0.07 * target_look
        cam.lookat[:] = lookat

        # Subtle smooth azimuth sweep so both tables & obstacle crate stay richly readable
        t_s = float(hud.get("t_s", 0.0))
        cam.azimuth = args.azimuth + 12.0 * min(1.0, t_s / 55.0)

        idx = frame_idx[0]
        frame_idx[0] += 1
        if args.preview and idx % 200 != 0:
            return

        renderer.update_scene(d, camera=cam)
        rgb = renderer.render()
        im = draw_hud(rgb, hud)
        fname = f"frame_{idx:05d}.png"
        im.save(frames_dir / fname, compress_level=3)
        frame_meta.append({
            "idx": idx,
            "file": fname,
            "t_s": round(t_s, 2),
            "stage_label": hud.get("stage_label", ""),
            "gripper": hud.get("gripper", ""),
            "speed_mps": round(float(hud.get("speed_mps", 0.0)), 2),
            "clr_m": round(float(hud.get("clr_m", 0.0)), 2),
            "base_xy": [round(float(bx), 3), round(float(by), 3)],
            "cup_xyz": [round(float(v), 3) for v in d.xpos[ctrl.cup_id]],
        })

    res = ctrl.run_program(prog, command=cmd, scene=scene, frame_cb=on_frame)
    print(f"Rendered {len(frame_meta)} frames in {time.time()-t0:.1f}s | fell={res['fell']} cols={res['n_obstacle_collisions']} lift={res['cup_lift_off_table_a_m']} carry={res['cup_carry_dist_m']} on_tray={res['cup_on_tray']} tilt={res['cup_tilt_deg']}", flush=True)

    assert not res["fell"], "Robot fell!"
    assert res["n_obstacle_collisions"] == 0, f"Obstacle collisions: {res['obstacle_contacts']}"
    assert res["cup_lift_off_table_a_m"] > 0.12, f"Lift too low: {res['cup_lift_off_table_a_m']}"
    assert res["cup_carry_dist_m"] > 1.0, f"Carry dist too low: {res['cup_carry_dist_m']}"
    assert res["cup_on_tray"], f"Cup not cleanly on tray: {res}"

    if not args.preview:
        (DEMO_DIR / "frame_meta.json").write_text(json.dumps(frame_meta, indent=2))
        prog_data["physics_metrics"] = res
        (DEMO_DIR / "spot_arm_vlc_program.json").write_text(json.dumps(prog_data, indent=2))
        tar_path = DEMO_DIR / "frames.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            for p in sorted(frames_dir.glob("frame_*.png")):
                tf.add(p, arcname=p.name)
            tf.add(DEMO_DIR / "frame_meta.json", arcname="frame_meta.json")
        print(f"Packaged {tar_path} ({tar_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    try:
        renderer.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()
