"""Build, validate, and sync the leak-free 120-robot catalog for VLC-v6.

Counts (total = 120 distinct validated robots across 7 trainable families):
  1) arm         (30): 6 Menagerie + 24 stratified valid procedural arms (4/5/6/7 DOF, gripper True/False)
  2) mobile_base (22): diffdrive + 21 diverse valid procedural diffdrive bases (ASSERT 0 omni!)
  3) kart        (18): kart + 17 diverse valid procedural karts (rwd + awd)
  4) rover2d     (16): rover2d + 15 diverse valid procedural rovers
  5) quadrotor   (14): skydio_x2, crazyflie2 + 12 diverse valid procedural multirotors (4-x, 4-plus, 6-x, 8-x)
  6) quadruped   (12): go2 + 11 parametric go2-kinematics variants (tg_quad_01..tg_quad_11; 0 spot)
  7) humanoid     (8): g1, h1 + 6 parametric variants (tg_hum_g1_01..03, tg_hum_h1_01..03)

Usage:
  python scripts/v2/vlcv6_robots.py --build
  python scripts/v2/vlcv6_robots.py --check-holdouts
  python scripts/v2/vlcv6_robots.py --verify
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

from vlcv5_holdout import HoldoutGuard, UNSEEN_ROBOTS, _UNSEEN_RE  # noqa: E402

DATA_ROBOTS = ROOT / "data" / "taskgen" / "robots"
MANIFEST_ALL = DATA_ROBOTS / "manifest.jsonl"
MANIFEST_V6 = DATA_ROBOTS / "manifest_v6_120.jsonl"

BASE_ROBOTS: list[tuple[str, str]] = [
    # 6 Menagerie arms (0 ur5e, 0 sawyer)
    ("arm", "panda"),
    ("arm", "ur10e"),
    ("arm", "xarm7"),
    ("arm", "kinova_gen3"),
    ("arm", "iiwa14"),
    ("arm", "vx300s"),
    # 1 diffdrive mobile_base (0 omni)
    ("mobile_base", "diffdrive"),
    # 1 kart
    ("kart", "kart"),
    # 1 rover2d
    ("rover2d", "rover2d"),
    # 2 quadrotors
    ("quadrotor", "skydio_x2"),
    ("quadrotor", "crazyflie2"),
    # 1 quadruped (0 spot)
    ("quadruped", "go2"),
    # 2 humanoids
    ("humanoid", "g1"),
    ("humanoid", "h1"),
]

TARGET_COUNTS = {
    "arm": 30,
    "mobile_base": 22,
    "kart": 18,
    "rover2d": 16,
    "quadrotor": 14,
    "quadruped": 12,
    "humanoid": 8,
}

# 11 parametric quadruped variants (go2 kinematics, varied mass scales 0.75-1.35, payload boxes/inertias,
# friction 0.6-1.4, damping, floors, runtime)
QUADRUPED_VARIANTS: list[dict[str, Any]] = [
    {"name": "tg_quad_01", "base": "go2", "mass_scale": 0.75, "payload_kg": 0.15, "payload_size": (0.06, 0.04, 0.02),
     "friction_scale": 0.80, "damping_scale": 0.80,
     "floors": {"min_clearance_m": 0.08, "max_speed_frac": 0.90, "max_force_frac": 0.85},
     "runtime": {"control_rate_hz": 100.0, "horizon_s": 0.5, "n_samples": 128.0}},
    {"name": "tg_quad_02", "base": "go2", "mass_scale": 0.82, "payload_kg": 0.30, "payload_size": (0.08, 0.05, 0.025),
     "friction_scale": 1.10, "damping_scale": 0.90,
     "floors": {"min_clearance_m": 0.10, "max_speed_frac": 0.85, "max_force_frac": 0.80},
     "runtime": {"control_rate_hz": 50.0, "horizon_s": 0.3, "n_samples": 64.0}},
    {"name": "tg_quad_03", "base": "go2", "mass_scale": 0.88, "payload_kg": 0.60, "payload_size": (0.09, 0.05, 0.03),
     "friction_scale": 0.65, "damping_scale": 1.00,
     "floors": {"min_clearance_m": 0.12, "max_speed_frac": 0.75, "max_force_frac": 0.80},
     "runtime": {"control_rate_hz": 25.0, "horizon_s": 0.5, "n_samples": 128.0}},
    {"name": "tg_quad_04", "base": "go2", "mass_scale": 0.94, "payload_kg": 0.80, "payload_size": (0.10, 0.06, 0.03),
     "friction_scale": 1.30, "damping_scale": 0.75,
     "floors": {"min_clearance_m": 0.10, "max_speed_frac": 0.85, "max_force_frac": 0.85},
     "runtime": {"control_rate_hz": 50.0, "horizon_s": 1.0, "n_samples": 256.0}},
    {"name": "tg_quad_05", "base": "go2", "mass_scale": 1.00, "payload_kg": 1.00, "payload_size": (0.11, 0.06, 0.035),
     "friction_scale": 0.60, "damping_scale": 1.10,
     "floors": {"min_clearance_m": 0.14, "max_speed_frac": 0.70, "max_force_frac": 0.80},
     "runtime": {"control_rate_hz": 25.0, "horizon_s": 0.5, "n_samples": 128.0}},
    {"name": "tg_quad_06", "base": "go2", "mass_scale": 1.05, "payload_kg": 1.20, "payload_size": (0.12, 0.06, 0.04),
     "friction_scale": 1.00, "damping_scale": 1.20,
     "floors": {"min_clearance_m": 0.12, "max_speed_frac": 0.80, "max_force_frac": 0.85},
     "runtime": {"control_rate_hz": 50.0, "horizon_s": 0.5, "n_samples": 128.0}},
    {"name": "tg_quad_07", "base": "go2", "mass_scale": 1.12, "payload_kg": 0.40, "payload_size": (0.08, 0.06, 0.025),
     "friction_scale": 1.40, "damping_scale": 0.85,
     "floors": {"min_clearance_m": 0.11, "max_speed_frac": 0.80, "max_force_frac": 0.85},
     "runtime": {"control_rate_hz": 100.0, "horizon_s": 0.3, "n_samples": 64.0}},
    {"name": "tg_quad_08", "base": "go2", "mass_scale": 1.18, "payload_kg": 1.50, "payload_size": (0.12, 0.07, 0.045),
     "friction_scale": 0.90, "damping_scale": 1.25,
     "floors": {"min_clearance_m": 0.15, "max_speed_frac": 0.75, "max_force_frac": 0.85},
     "runtime": {"control_rate_hz": 50.0, "horizon_s": 1.0, "n_samples": 256.0}},
    {"name": "tg_quad_09", "base": "go2", "mass_scale": 1.24, "payload_kg": 1.80, "payload_size": (0.13, 0.07, 0.05),
     "friction_scale": 1.20, "damping_scale": 1.05,
     "floors": {"min_clearance_m": 0.14, "max_speed_frac": 0.72, "max_force_frac": 0.88},
     "runtime": {"control_rate_hz": 25.0, "horizon_s": 0.5, "n_samples": 128.0}},
    {"name": "tg_quad_10", "base": "go2", "mass_scale": 1.30, "payload_kg": 2.00, "payload_size": (0.14, 0.07, 0.05),
     "friction_scale": 0.75, "damping_scale": 1.30,
     "floors": {"min_clearance_m": 0.16, "max_speed_frac": 0.68, "max_force_frac": 0.90},
     "runtime": {"control_rate_hz": 50.0, "horizon_s": 1.0, "n_samples": 128.0}},
    {"name": "tg_quad_11", "base": "go2", "mass_scale": 1.35, "payload_kg": 2.50, "payload_size": (0.14, 0.07, 0.055),
     "friction_scale": 1.15, "damping_scale": 1.15,
     "floors": {"min_clearance_m": 0.15, "max_speed_frac": 0.65, "max_force_frac": 0.90},
     "runtime": {"control_rate_hz": 100.0, "horizon_s": 0.5, "n_samples": 256.0}},
]

# 6 parametric humanoid variants (3 g1 + 3 h1)
HUMANOID_VARIANTS: list[dict[str, Any]] = [
    {"name": "tg_hum_g1_01", "base": "g1", "mass_scale": 0.88, "payload_kg": 0.30, "payload_size": (0.04, 0.06, 0.05),
     "friction_scale": 1.20, "damping_scale": 0.90,
     "floors": {"min_clearance_m": 0.10, "max_speed_frac": 0.75, "max_force_frac": 0.85, "max_tilt_rad": 0.50},
     "runtime": {"control_rate_hz": 50.0, "horizon_s": 0.5, "n_samples": 128.0}},
    {"name": "tg_hum_g1_02", "base": "g1", "mass_scale": 1.00, "payload_kg": 0.90, "payload_size": (0.05, 0.08, 0.08),
     "friction_scale": 0.85, "damping_scale": 1.00,
     "floors": {"min_clearance_m": 0.12, "max_speed_frac": 0.65, "max_force_frac": 0.80, "max_tilt_rad": 0.45},
     "runtime": {"control_rate_hz": 25.0, "horizon_s": 0.3, "n_samples": 64.0}},
    {"name": "tg_hum_g1_03", "base": "g1", "mass_scale": 1.12, "payload_kg": 1.50, "payload_size": (0.06, 0.09, 0.10),
     "friction_scale": 1.30, "damping_scale": 1.10,
     "floors": {"min_clearance_m": 0.14, "max_speed_frac": 0.60, "max_force_frac": 0.85, "max_tilt_rad": 0.45},
     "runtime": {"control_rate_hz": 100.0, "horizon_s": 1.0, "n_samples": 256.0}},
    {"name": "tg_hum_h1_01", "base": "h1", "mass_scale": 0.90, "payload_kg": 0.50, "payload_size": (0.05, 0.07, 0.06),
     "friction_scale": 1.20, "damping_scale": 0.90,
     "floors": {"min_clearance_m": 0.10, "max_speed_frac": 0.75, "max_force_frac": 0.85, "max_tilt_rad": 0.50},
     "runtime": {"control_rate_hz": 50.0, "horizon_s": 0.5, "n_samples": 128.0}},
    {"name": "tg_hum_h1_02", "base": "h1", "mass_scale": 1.00, "payload_kg": 1.20, "payload_size": (0.06, 0.09, 0.09),
     "friction_scale": 0.85, "damping_scale": 1.00,
     "floors": {"min_clearance_m": 0.13, "max_speed_frac": 0.65, "max_force_frac": 0.80, "max_tilt_rad": 0.45},
     "runtime": {"control_rate_hz": 25.0, "horizon_s": 0.3, "n_samples": 64.0}},
    {"name": "tg_hum_h1_03", "base": "h1", "mass_scale": 1.10, "payload_kg": 2.00, "payload_size": (0.07, 0.10, 0.11),
     "friction_scale": 1.25, "damping_scale": 1.10,
     "floors": {"min_clearance_m": 0.15, "max_speed_frac": 0.60, "max_force_frac": 0.85, "max_tilt_rad": 0.45},
     "runtime": {"control_rate_hz": 100.0, "horizon_s": 1.0, "n_samples": 256.0}},
]


def _farthest_point_select(cands: list[dict], k: int, feat_keys: tuple[str, ...]) -> list[dict]:
    """Deterministic farthest-point sampling in standardized feature space."""
    if len(cands) <= k:
        return list(cands)
    cands = sorted(cands, key=lambda r: r["name"])
    feats = np.array([[float(r["gen"][fk]) for fk in feat_keys] for r in cands], dtype=np.float64)
    mu = feats.mean(axis=0)
    sd = np.maximum(feats.std(axis=0), 1e-6)
    Z = (feats - mu) / sd
    # Start from the candidate closest to the global median / balanced point, or lowest reach/size index
    chosen = [int(np.argmin(np.sum(Z, axis=1)))]
    dmin = np.linalg.norm(Z - Z[chosen[0]], axis=1)
    while len(chosen) < k:
        nxt = int(np.argmax(dmin))
        chosen.append(nxt)
        dmin = np.minimum(dmin, np.linalg.norm(Z - Z[nxt], axis=1))
    return [cands[i] for i in chosen]


def select_procedural_robots(all_rows: list[dict]) -> list[dict]:
    """Select exactly 89 diverse, validated, zero-leakage procedural robots from manifest.jsonl."""
    # Strict filter: never allow any omni/spot/ur5e anywhere
    clean = [
        r for r in all_rows
        if r.get("valid")
        and r["name"].lower() not in UNSEEN_ROBOTS
        and not _UNSEEN_RE.search(r["name"])
        and r.get("gen", {}).get("kind") != "omni"
    ]

    selected: list[dict] = []

    # 1) 24 procedural arms: 6 per DOF (4, 5, 6, 7), 4 gripper=True + 2 gripper=False per DOF
    arms = [r for r in clean if r["family"] == "arm"]
    for dof in (4, 5, 6, 7):
        g_true = [r for r in arms if r["gen"]["dof"] == dof and r["gen"]["gripper"] is True]
        g_false = [r for r in arms if r["gen"]["dof"] == dof and r["gen"]["gripper"] is False]
        # Ensure zero-mount and raised-mount representation in gripper=True
        zero_m = [r for r in g_true if r["gen"]["mount_h_m"] < 0.01]
        high_m = [r for r in g_true if r["gen"]["mount_h_m"] >= 0.01]
        picked_t = _farthest_point_select(zero_m, 1, ("reach_m", "L1_m", "L2_m"))
        picked_t += _farthest_point_select(
            [r for r in high_m if r["name"] not in {x["name"] for x in picked_t}],
            3,
            ("reach_m", "mount_h_m", "L1_m"),
        )
        picked_f = _farthest_point_select(g_false, 2, ("reach_m", "mount_h_m", "L1_m"))
        selected.extend(picked_t + picked_f)

    # 2) 21 procedural diffdrive mobile_base (strictly gen['kind'] == 'diffdrive')
    mbs = [r for r in clean if r["family"] == "mobile_base" and r["gen"].get("kind") == "diffdrive"]
    mb_box = [r for r in mbs if r["gen"]["shape"] == "box"]
    mb_rnd = [r for r in mbs if r["gen"]["shape"] == "round"]
    # Stratify 11 box (incl 1-caster & 2-caster) + 10 round (incl 1-caster & 2-caster)
    mb_box_1 = [r for r in mb_box if r["gen"]["n_casters"] == 1]
    mb_box_2 = [r for r in mb_box if r["gen"]["n_casters"] == 2]
    mb_rnd_1 = [r for r in mb_rnd if r["gen"]["n_casters"] == 1]
    mb_rnd_2 = [r for r in mb_rnd if r["gen"]["n_casters"] == 2]
    selected.extend(_farthest_point_select(mb_box_1, 3, ("half_len_m", "half_wid_m", "wheel_r_m", "v_max_mps")))
    selected.extend(_farthest_point_select(mb_box_2, 8, ("half_len_m", "half_wid_m", "wheel_r_m", "mass_kg", "v_max_mps")))
    selected.extend(_farthest_point_select(mb_rnd_1, 4, ("half_len_m", "wheel_r_m", "mass_kg", "v_max_mps")))
    selected.extend(_farthest_point_select(mb_rnd_2, 6, ("half_len_m", "wheel_r_m", "mass_kg", "v_max_mps")))

    # 3) 17 procedural karts (11 rwd + 6 awd)
    karts = [r for r in clean if r["family"] == "kart"]
    k_rwd = [r for r in karts if r["gen"]["drive"] == "rwd"]
    k_awd = [r for r in karts if r["gen"]["drive"] == "awd"]
    selected.extend(_farthest_point_select(k_rwd, 11, ("wheelbase_m", "track_m", "wheel_r_m", "mass_kg", "max_steer_rad", "drive_force_N")))
    selected.extend(_farthest_point_select(k_awd, 6, ("wheelbase_m", "track_m", "wheel_r_m", "mass_kg", "max_steer_rad", "drive_force_N")))

    # 4) 15 procedural rover2d (5 round + 10 box)
    rovers = [r for r in clean if r["family"] == "rover2d"]
    r_rnd = [r for r in rovers if r["gen"]["shape"] == "round"]
    r_box = [r for r in rovers if r["gen"]["shape"] == "box"]
    selected.extend(_farthest_point_select(r_rnd, 5, ("half_len_m", "mass_kg", "v_max_mps", "yaw_rate_max_radps")))
    selected.extend(_farthest_point_select(r_box, 10, ("half_len_m", "half_wid_m", "mass_kg", "v_max_mps", "yaw_rate_max_radps")))

    # 5) 12 procedural quadrotors (3 each of 4-x, 4-plus, 6-x, 8-x)
    quads = [r for r in clean if r["family"] == "quadrotor"]
    for nr, lay in ((4, "x"), (4, "plus"), (6, "x"), (8, "x")):
        sub = [r for r in quads if r["gen"]["n_rotors"] == nr and r["gen"]["layout"] == lay]
        selected.extend(_farthest_point_select(sub, 3, ("arm_m", "mass_kg", "thrust_to_weight")))

    # Mark source clearly and keep clean fields
    out = []
    for r in selected:
        out.append({
            "name": r["name"],
            "family": r["family"],
            "mjcf": r["mjcf"],
            "member": r["member"],
            "params": r["params"],
            "gen": r["gen"],
            "valid": True,
            "source": "taskgen_manifest",
        })
    return out


def _scale_vec_str(s: str, scale: float, indices: tuple[int, ...] | None = None) -> str:
    vals = [float(x) for x in s.split()]
    if indices is None:
        vals = [v * scale for v in vals]
    else:
        for i in indices:
            if i < len(vals):
                vals[i] *= scale
    return " ".join(f"{v:.6g}" for v in vals)


def _box_diaginertia(mass: float, hx: float, hy: float, hz: float) -> tuple[float, float, float]:
    # Solid cuboid with half-extents (hx, hy, hz) -> full lengths (2*hx, 2*hy, 2*hz):
    # I_xx = m/12 * ((2*hy)^2 + (2*hz)^2) = m/3 * (hy^2 + hz^2)
    c = mass / 3.0
    return (c * (hy * hy + hz * hz), c * (hx * hx + hz * hz), c * (hx * hx + hy * hy))


def build_parametric_legged_mjcf(
    src_xml: Path,
    dst_xml: Path,
    meshdir_name: str,
    spec: dict[str, Any],
) -> None:
    """Create a standalone parametric MJCF variant for go2, g1, or h1 with payload box, scaled mass/inertia,
    friction, and damping."""
    tree = ET.parse(src_xml)
    root = tree.getroot()
    root.set("model", spec["name"])

    comp = root.find("compiler")
    if comp is not None:
        comp.set("meshdir", meshdir_name)

    ms = float(spec["mass_scale"])
    fs = float(spec["friction_scale"])
    ds = float(spec["damping_scale"])

    # Scale all body inertials
    for elem in root.iter("inertial"):
        if "mass" in elem.attrib:
            elem.set("mass", f"{float(elem.attrib['mass']) * ms:.6g}")
        if "diaginertia" in elem.attrib:
            elem.set("diaginertia", _scale_vec_str(elem.attrib["diaginertia"], ms))
        if "fullinertia" in elem.attrib:
            elem.set("fullinertia", _scale_vec_str(elem.attrib["fullinertia"], ms))

    # Scale friction
    any_friction = False
    for elem in root.iter("geom"):
        if "friction" in elem.attrib:
            any_friction = True
            elem.set("friction", _scale_vec_str(elem.attrib["friction"], fs, indices=(0,)))
    if not any_friction:
        # h1.xml relies on MuJoCo default friction (1.0 0.005 0.0001)
        dflt = root.find("default")
        if dflt is not None:
            inner = dflt.find("default") or dflt
            g = inner.find("geom")
            if g is None:
                g = ET.SubElement(inner, "geom")
            g.set("friction", f"{fs:.5g} 0.005 0.0001")

    # Scale joint damping where defined
    for elem in root.iter("joint"):
        if "damping" in elem.attrib:
            elem.set("damping", f"{float(elem.attrib['damping']) * ds:.6g}")

    # Attach payload box body cleanly to base (go2) or torso_link (g1/h1)
    base_type = spec["base"]
    host_name = "base" if base_type == "go2" else "torso_link"
    host = next((b for b in root.iter("body") if b.attrib.get("name") == host_name), None)
    if host is None:
        raise RuntimeError(f"Host body {host_name!r} not found in {src_xml}")

    hx, hy, hz = spec["payload_size"]
    pmass = float(spec["payload_kg"])
    ixx, iyy, izz = _box_diaginertia(pmass, hx, hy, hz)
    if base_type == "go2":
        ppos = (0.0, 0.0, 0.058 + hz)
    elif base_type == "g1":
        ppos = (-0.085 - hx, 0.0, 0.17)
    else:  # h1
        ppos = (-0.075 - hx, 0.0, 0.25)

    pbody = ET.SubElement(host, "body", {"name": "payload", "pos": f"{ppos[0]:.4g} {ppos[1]:.4g} {ppos[2]:.4g}"})
    ET.SubElement(
        pbody,
        "inertial",
        {"pos": "0 0 0", "mass": f"{pmass:.5g}", "diaginertia": f"{ixx:.6g} {iyy:.6g} {izz:.6g}"},
    )
    ET.SubElement(
        pbody,
        "geom",
        {
            "name": "payload_box",
            "type": "box",
            "size": f"{hx:.4g} {hy:.4g} {hz:.4g}",
            "contype": "0",
            "conaffinity": "0",
            "group": "2",
            "rgba": "0.18 0.45 0.78 0.95",
        },
    )

    dst_xml.parent.mkdir(parents=True, exist_ok=True)
    tree.write(dst_xml, encoding="unicode", xml_declaration=False)


def build_catalog(sync_ops_manifest: bool = True) -> list[dict]:
    from spec2mpc.core.io import load_family_config
    from spec2mpc.robots.v2.registry import menagerie_path
    from spec2mpc.taskgen import robots as tgr

    all_rows = tgr.read_jsonl(MANIFEST_ALL)
    proc_rows = select_procedural_robots(all_rows)

    mjcf_dir = tgr.MJCF_DIR
    mjcf_dir.mkdir(parents=True, exist_ok=True)
    men_root = menagerie_path()

    # Copy asset meshes for standalone parametric legged MJCFs
    asset_dirs = {
        "go2": ("unitree_go2/go2.xml", "unitree_go2/assets", "assets_go2"),
        "g1": ("unitree_g1/g1.xml", "unitree_g1/assets", "assets_g1"),
        "h1": ("unitree_h1/h1.xml", "unitree_h1/assets", "assets_h1"),
    }
    for key, (_, src_assets_rel, dst_assets_name) in asset_dirs.items():
        src_assets = men_root / src_assets_rel
        dst_assets = mjcf_dir / dst_assets_name
        if src_assets.exists():
            shutil.copytree(src_assets, dst_assets, dirs_exist_ok=True)

    # 14 registry/Menagerie base robots
    base_rows: list[dict] = []
    cfg_cache: dict[str, dict] = {}
    for fam, name in BASE_ROBOTS:
        if fam not in cfg_cache:
            cfg_cache[fam] = load_family_config(fam)
        cfg = cfg_cache[fam]
        m = next(x for x in cfg["members"] if x["name"] == name)
        member_dict = {k: v for k, v in m.items() if k not in ("name", "mjcf")}
        base_rows.append({
            "name": name,
            "family": fam,
            "mjcf": m["mjcf"],
            "member": member_dict,
            "params": {},
            "floors": dict(cfg["floors"]),
            "runtime": {k: float(v[0]) for k, v in cfg["ranges"]["runtime"].items()},
            "gen": {"kind": "diffdrive" if name == "diffdrive" else "registry", "base": name},
            "valid": True,
            "source": "registry",
        })

    # 11 parametric quadrupeds + 6 parametric humanoids
    legged_rows: list[dict] = []
    for fam, specs in (("quadruped", QUADRUPED_VARIANTS), ("humanoid", HUMANOID_VARIANTS)):
        if fam not in cfg_cache:
            cfg_cache[fam] = load_family_config(fam)
        cfg = cfg_cache[fam]
        for sp in specs:
            base_name = sp["base"]
            m = next(x for x in cfg["members"] if x["name"] == base_name)
            xml_rel, _, meshdir_name = asset_dirs[base_name]
            src_xml = men_root / xml_rel
            dst_xml = mjcf_dir / f"{sp['name']}.xml"
            build_parametric_legged_mjcf(src_xml, dst_xml, meshdir_name, sp)
            member_dict = {"frames": dict(m["frames"])}
            legged_rows.append({
                "name": sp["name"],
                "family": fam,
                "mjcf": f"taskgen:{sp['name']}.xml",
                "member": member_dict,
                "params": {},
                "floors": dict(sp["floors"]),
                "runtime": dict(sp["runtime"]),
                "gen": {
                    "kind": "parametric",
                    "base": base_name,
                    "mass_scale": sp["mass_scale"],
                    "payload_kg": sp["payload_kg"],
                    "payload_size": list(sp["payload_size"]),
                    "friction_scale": sp["friction_scale"],
                    "damping_scale": sp["damping_scale"],
                },
                "valid": True,
                "source": "parametric_legged",
            })

    catalog = base_rows + proc_rows + legged_rows
    tgr.write_jsonl(MANIFEST_V6, catalog)
    if sync_ops_manifest:
        tgr.write_jsonl(mjcf_dir.parent / "manifest_v6_120.jsonl", catalog)

    check_holdouts(catalog)
    return catalog


def check_holdouts(catalog: list[dict] | None = None) -> None:
    if catalog is None:
        catalog = [json.loads(l) for l in MANIFEST_V6.read_text().splitlines() if l.strip()]

    assert len(catalog) == 120, f"Expected 120 robots, got {len(catalog)}"
    names = [r["name"] for r in catalog]
    assert len(set(names)) == 120, "Duplicate robot names in catalog!"

    counts = Counter(r["family"] for r in catalog)
    assert dict(counts) == TARGET_COUNTS, f"Family count mismatch: {dict(counts)} != {TARGET_COUNTS}"

    # Check zero-leakage holdouts using HoldoutGuard + strict regex + omni checks
    guard = HoldoutGuard(ROOT / "data" / "v2")
    for r in catalog:
        assert r["name"].lower() not in UNSEEN_ROBOTS, f"Forbidden unseen robot: {r['name']}"
        assert not _UNSEEN_RE.search(r["name"]), f"Forbidden token in name: {r['name']}"
        assert not _UNSEEN_RE.search(r["mjcf"]), f"Forbidden token in mjcf: {r['mjcf']}"
        assert r.get("gen", {}).get("kind") != "omni", f"Forbidden omni mobile_base: {r['name']}"
        if r["family"] == "mobile_base" and r["name"] != "diffdrive":
            assert r.get("gen", {}).get("kind") == "diffdrive", f"Non-diffdrive mobile_base: {r['name']}"
        v = guard.violation({
            "task_id": f"check/{r['family']}/{r['name']}",
            "robot": {"name": r["name"], "mjcf_path": r["mjcf"]},
            "command": f"test robot {r['name']}",
        })
        assert v is None, f"HoldoutGuard violation on {r['name']}: {v}"

    # Verify stratification details
    arms = [r for r in catalog if r["family"] == "arm" and r["name"].startswith("tg_")]
    assert len(arms) == 24
    dof_cnt = Counter(r["gen"]["dof"] for r in arms)
    assert all(dof_cnt[d] == 6 for d in (4, 5, 6, 7)), f"Arm DOF stratification off: {dof_cnt}"
    grip_cnt = Counter(r["gen"]["gripper"] for r in arms)
    assert grip_cnt[True] == 16 and grip_cnt[False] == 8, f"Arm gripper stratification off: {grip_cnt}"

    karts = [r for r in catalog if r["family"] == "kart" and r["name"].startswith("tg_")]
    assert {r["gen"]["drive"] for r in karts} == {"rwd", "awd"}

    quads = [r for r in catalog if r["family"] == "quadrotor" and r["name"].startswith("tg_")]
    assert Counter((r["gen"]["n_rotors"], r["gen"]["layout"]) for r in quads) == {
        (4, "x"): 3, (4, "plus"): 3, (6, "x"): 3, (8, "x"): 3
    }

    print(f"Holdout & stratification checks PASSED on all 120 robots: {dict(counts)}")


def verify_physics() -> None:
    import mujoco
    from spec2mpc.core import Entity, Program, Scene, Stage, Term
    from spec2mpc.mpc.sampling.env import MjSimEnv, compose, start_qpos
    from spec2mpc.mpc.sampling.hier import HierMPC, has_policy
    from spec2mpc.mpc.sampling.stages import hold_ctrl, resolve_frames
    from spec2mpc.robots.v2 import build_model, robot_frames_as_entities
    from spec2mpc.taskgen import robots as tgr

    FLAT = (
        '<mujoco model="flat"><worldbody>'
        '<body name="floor"><geom name="floor_g0" type="plane" size="100 100 0.1"/></body>'
        '</worldbody></mujoco>'
    )

    catalog = tgr.read_jsonl(MANIFEST_V6)
    check_holdouts(catalog)
    registered = tgr.register_robots(manifest=MANIFEST_V6)
    assert len(registered) == 120

    # 1) Compile + 3-second forward-step check on ALL 120 robots
    t0 = time.perf_counter()
    for i, r in enumerate(catalog):
        rob = tgr.robot(r["name"], seed=0, family=r["family"])
        m = build_model(rob)
        assert isinstance(m, mujoco.MjModel)
        q0 = m.key_qpos[0] if m.nkey else m.qpos0
        ents = robot_frames_as_entities(rob, q0)
        assert sorted(e.id for e in ents) == sorted(tgr.FRAMES[rob.family]), (r["name"], ents)

        cm, rm, mp = compose(FLAT, rob)
        cd = mujoco.MjData(cm)
        q_start = start_qpos(rm, rob.family, None)
        cd.qpos[mp.q_c] = q_start[mp.q_r]
        mujoco.mj_forward(cm, cd)
        rd = mujoco.MjData(rm)
        rd.qpos[:] = q_start
        mujoco.mj_forward(rm, rd)
        u = hold_ctrl(rm, rd, rob.family == "arm")
        if rob.family == "quadrotor":
            u = hold_ctrl(rm, rd, False)
        cd.ctrl[mp.act] = u
        n_steps = round(3.0 / cm.opt.timestep)
        for _ in range(n_steps):
            mujoco.mj_step(cm, cd)
        assert np.all(np.isfinite(cd.qpos)) and np.all(np.isfinite(cd.qvel)), f"NaN in {r['name']}"
        # Verify frames resolve cleanly in composed model too
        fr = resolve_frames(cm, rob)
        assert np.all(np.isfinite(fr.pos(cd)))
        if (i + 1) % 20 == 0 or i + 1 == len(catalog):
            print(f"  compile+3s step verified {i + 1}/120 ({r['name']})", flush=True)
    print(f"All 120 robots passed compile + 3s forward-step in {time.perf_counter() - t0:.1f}s")

    # 2) HierMPC straight pose_to smoke test on all 12 quadrupeds & 8 humanoids (0 falls!)
    legged = [r for r in catalog if r["family"] in ("quadruped", "humanoid")]
    assert len(legged) == 20
    t1 = time.perf_counter()
    for r in legged:
        rob = tgr.robot(r["name"], seed=0, family=r["family"])
        assert has_policy(rob), f"has_policy False for {r['name']}"
        env = MjSimEnv(rob, seed=0)
        start = env.reset_world(FLAT, Scene([], None, 0.0), 0).get("base").pose[:3]
        goal = Entity(
            "goal",
            "goal",
            "region",
            np.r_[start + [1.5, 0.0, 0.0], 1.0, 0.0, 0.0, 0.0],
            np.full(3, 0.3),
            None,
            None,
        )
        env.reset_world(FLAT, Scene([goal], None, 0.0), 0)
        assert isinstance(env.mpc, HierMPC), f"Expected HierMPC for {r['name']}, got {type(env.mpc)}"
        prog = Program([
            Stage(
                [Term("pose_to", ["base", "goal"], {}), Term("balance", [], {}), Term("gait", ["walk"], {})],
                Term("dist_below", ["base", "goal"], {"d": 0.3}),
            )
        ])
        ep = env.run_program(prog, 10.0)
        poses = ep.trace["entity_pose/base"]
        z = poses[:, 2]
        min_z = float(z.min())
        disp_x = float(poses[-1, 0] - start[0])
        final_dist = float(np.linalg.norm(poses[-1, :2] - goal.pose[:2]))
        assert min_z > 0.6 * float(start[2]), (
            f"FELL {r['name']}: min_z={min_z:.3f} <= 0.6*start_z={0.6 * start[2]:.3f}"
        )
        assert ep.status == "done" or disp_x > 0.8, (
            f"No progress on {r['name']}: status={ep.status}, disp_x={disp_x:.2f}, dist={final_dist:.2f}"
        )
        print(
            f"  HierMPC pose_to {r['family']}/{r['name']}: status={ep.status}, "
            f"min_z={min_z:.3f} (start {start[2]:.3f}), disp_x={disp_x:.2f}m, dist={final_dist:.2f}m",
            flush=True,
        )
    print(f"All 20 legged robots passed HierMPC straight pose_to (0 falls!) in {time.perf_counter() - t1:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--check-holdouts", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.build:
        build_catalog()
    if args.check_holdouts:
        check_holdouts()
    if args.verify:
        verify_physics()
    if not (args.build or args.check_holdouts or args.verify):
        ap.print_help()


if __name__ == "__main__":
    main()
