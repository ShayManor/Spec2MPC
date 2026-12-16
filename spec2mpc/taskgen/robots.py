"""Procedural robots: >= 1,000 distinct members across the oracle-supported families, registered at runtime.

Each generator draws one robot's kinematic structure and dimensions (DOF, link lengths, mount height, gripper,
wheel count and placement, wheelbase, track, wheel radius, steering, body size, rotor layout, ...) and writes its
MJCF under ~/languagespec-ops/taskgen/robots/mjcf. The member entry (name, mjcf "taskgen:<file>", the family's
canonical frames, clear_links, and layout params that size the scenes to the robot) goes to
data/taskgen/robots/manifest.jsonl with the generator params and the validation funnel results.

register_robots() injects the members into spec2mpc.robots.v2.registry in-process, as spec2mpc.taskgen.registry
does for task types: the family config lookup gets the extra members, _resolve_mjcf learns the "taskgen:" source,
load_robot adds the member's layout params, and the lru caches are cleared. No other file changes.

  python -m spec2mpc.taskgen.robots gen --n arm=450,mobile_base=300,rover2d=150,kart=250,quadrotor=120
  python -m spec2mpc.taskgen.robots validate --shard 0/4 [--behavior]
  python -m spec2mpc.taskgen.robots assign --shard 0/4
  python -m spec2mpc.taskgen.robots merge
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
import time
import traceback
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
SCHOLAR_OPS = Path("/scratch/scholar/manors/languagespec/vlc_v6/robots")


def _resolve_ops() -> Path:
    env = os.environ.get("TASKGEN_ROBOTS_OPS")
    if env:
        return Path(os.path.expanduser(env))
    local_ops = Path(os.path.expanduser("~/languagespec-ops/taskgen/robots"))
    if (local_ops / "mjcf").exists():
        return local_ops
    if (SCHOLAR_OPS / "mjcf").exists():
        return SCHOLAR_OPS
    return local_ops


OPS = _resolve_ops()
MJCF_DIR = OPS / "mjcf"
DATA = ROOT / "data" / "taskgen" / "robots"
MANIFEST = DATA / "manifest.jsonl"
MANIFEST_V6 = DATA / "manifest_v6_120.jsonl"
ASSIGN = DATA / "assignments.jsonl"
PREFIX = "tg"
SRC = "taskgen"

# canonical frames per family (all 7 trainable families)
FRAMES = {
    "arm": ("base", "ee"),
    "mobile_base": ("base",),
    "rover2d": ("base",),
    "kart": ("base",),
    "quadrotor": ("base",),
    "quadruped": ("base", "foot_fl", "foot_fr", "foot_rl", "foot_rr"),
    "humanoid": ("base", "torso", "left_hand", "right_hand", "left_foot", "right_foot"),
}
GEN_FAMILIES = ("arm", "mobile_base", "rover2d", "kart", "quadrotor")
ALL_FAMILIES = tuple(FRAMES)


def _f(*v) -> str:
    return " ".join(f"{float(x):.5g}" for x in v)


# ---------------------------------------------------------------------------------------------------------------
# arm: fixed-base serial arm, 4 to 7 DOF (yaw, shoulder pitch, optional upper-arm roll, elbow pitch, optional
# forearm roll, wrist pitch, optional wrist roll), optional parallel gripper, on a pedestal of sampled height.
# Servo gains from the compiled joint-space inertia at the home pose: kp = w^2 M_kk, kv = 2 w M_kk (critically
# damped at w rad/s, w x 0.02 s <= 1 so the 0.02 s planning step stays stable), force range well above kp x the
# planner's sample step plus the worst gravity torque, so no servo saturates within a sample step (the panda lesson)
# ---------------------------------------------------------------------------------------------------------------

ARM_W = 40.0  # servo bandwidth, rad/s
ARM_ARMATURE = 0.1


def _ik2(L1: float, L2: float, dx: float, dz: float) -> tuple[float, float]:
    # planar 2-link IK about y; link direction angle from +z; elbow bends forward (b > 0)
    r = min(math.hypot(dx, dz), 0.97 * (L1 + L2))
    cb = (r * r - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    b = math.acos(max(-1.0, min(1.0, cb)))
    phi = math.atan2(dx, dz)
    a = phi - math.atan2(L2 * math.sin(b), L1 + L2 * math.cos(b))
    return a, b


def gen_arm(rng: np.random.Generator, name: str) -> tuple[str, dict, dict]:
    dof = int(rng.choice([4, 5, 6, 7], p=[0.15, 0.25, 0.3, 0.3]))
    grip = bool(rng.random() < 0.75)
    L1 = float(rng.uniform(0.3, 0.6))
    L2 = float(rng.uniform(max(0.28, 0.68 - L1), min(0.55, 1.05 - L1)))
    g = {"dof": dof, "gripper": grip,
         "mount_h_m": float(rng.choice([0.0, rng.uniform(0.02, 0.3)], p=[0.3, 0.7])),
         "d1_m": float(rng.uniform(0.12, 0.3)), "L1_m": L1, "L2_m": L2,
         "wrist_m": float(rng.uniform(0.06, 0.14)),
         "radius_m": float(rng.uniform(0.03, 0.055)), "lin_density_kgpm": float(rng.uniform(3.0, 8.0)),
         "hand_mass_kg": float(rng.uniform(0.3, 1.0))}
    if grip:
        g.update(open_m=float(rng.uniform(0.045, 0.06)), finger_len_m=float(rng.uniform(0.04, 0.065)))
    else:
        g.update(tool_len_m=float(rng.uniform(0.05, 0.12)))
    r = g["radius_m"]
    # chain segments: (joint axis, segment length along local +z, geom radius)
    w = g["wrist_m"]
    seg = [("z", g["d1_m"], r * 1.1)]
    seg += [("y", L1 / 2, r), ("z", L1 / 2, r)] if dof == 7 else [("y", L1, r)]
    seg += [("y", L2 / 2, r * 0.85), ("z", L2 / 2, r * 0.85)] if dof >= 6 else [("y", L2, r * 0.85)]
    seg += [("y", w, r * 0.7)]
    if dof >= 5:
        seg += [("z", 0.04, r * 0.6)]
    hand_hz = 0.02
    tip = (2 * hand_hz + 0.6 * g["finger_len_m"]) if grip else (2 * hand_hz + g["tool_len_m"])
    reach = L1 + L2 + w + tip + (0.04 if dof >= 5 else 0.0)
    # layout: the table sits in front at a height below the shoulder; objects lie within 0.85 reach_m
    zs = g["mount_h_m"] + g["d1_m"]
    g["table_z_m"] = float(np.clip(zs - rng.uniform(0.05, 0.3), 0.1, 0.55))
    # reach_m: objects lie within 0.85 reach_m (scenes._on_table), so 0.85 reach_m is the farthest horizontal
    # distance at which the wrist still sits 0.12 m over the table plus the hand, at 0.95 of the stretched arm
    tail = w + tip + (0.04 if dof >= 5 else 0.0)
    dzw = g["table_z_m"] + 0.12 + tail - zs
    r_max = math.sqrt(max((0.95 * (L1 + L2)) ** 2 - dzw ** 2, 0.0))
    g["reach_m"] = float(min(r_max / 0.85, 1.15))
    g["table_x_m"] = float(np.clip(0.55 * g["reach_m"] / 0.8, 0.45, 0.75))
    # home: wrist above the table's near part, hand pointing down
    hx, hz = 0.6 * g["table_x_m"], g["table_z_m"] + 0.18 + tail
    a, b = _ik2(L1, L2, hx, hz - zs)
    pitch = [a, b, math.pi - a - b]
    names, q_home, axes, k_p = [], [], [], 0
    body_xml, close = [], []
    links = []
    pos_z = g["mount_h_m"]
    for k, (ax, ln, rr) in enumerate(seg):
        nm = f"link{k + 1}"
        links.append(nm)
        jn = f"joint{k + 1}"
        if ax == "y":
            qh = pitch[k_p]
            k_p += 1
            rng_j = (-2.9, 2.9) if k_p >= 2 else (-2.0, 2.0)
        else:
            qh, rng_j = 0.0, (-2.9, 2.9)
        names.append(jn), q_home.append(qh), axes.append(ax)
        mass = max(g["lin_density_kgpm"] * ln * (rr / 0.04) ** 2, 0.15)
        body_xml.append(f'<body name="{nm}" pos="0 0 {pos_z:.5g}">')
        body_xml.append(f'<joint name="{jn}" axis="{"0 0 1" if ax == "z" else "0 1 0"}" range="{_f(*rng_j)}"/>')
        body_xml.append(f'<geom name="{nm}_g" type="capsule" fromto="0 0 0 0 0 {ln:.5g}" size="{rr:.4g}" '
                        f'mass="{mass:.4g}" rgba="{_f(*rng.uniform(0.3, 0.9, 3))} 1"/>')
        close.append("</body>")
        pos_z = ln
    # hand
    hm = g["hand_mass_kg"]
    if grip:
        op, fl = g["open_m"], g["finger_len_m"]
        hand = [f'<body name="hand" pos="0 0 {pos_z:.5g}">',
                f'<geom name="hand_g" type="box" size="0.03 {op + 0.02:.4g} {hand_hz}" pos="0 0 {hand_hz}" '
                f'mass="{hm:.4g}" rgba="0.2 0.2 0.2 1"/>',
                f'<site name="tcp" pos="0 0 {2 * hand_hz + 0.6 * fl:.5g}" size="0.005"/>']
        for side, sgn in (("left", 1), ("right", -1)):
            hand += [f'<body name="finger_{side}" pos="0 0 {2 * hand_hz}">',
                     f'<joint name="finger_{side}" type="slide" axis="0 {sgn} 0" range="0 {op:.4g}" damping="2" '
                     f'armature="0.01"/>',
                     f'<geom name="finger_{side}_g" type="box" size="0.012 0.006 {fl / 2:.4g}" '
                     f'pos="0 {sgn * 0.006} {fl / 2:.4g}" mass="0.05" friction="1.5 0.02 0.001" condim="4" '
                     f'rgba="0.1 0.1 0.1 1"/>', "</body>"]
        hand.append("</body>")
    else:
        tl = g["tool_len_m"]
        hand = [f'<body name="hand" pos="0 0 {pos_z:.5g}">',
                f'<geom name="hand_g" type="cylinder" size="0.03 {hand_hz}" pos="0 0 {hand_hz}" mass="{hm:.4g}" '
                'rgba="0.2 0.2 0.2 1"/>',
                f'<geom name="tool_g" type="capsule" fromto="0 0 {2 * hand_hz} 0 0 {2 * hand_hz + tl - 0.012:.5g}" '
                'size="0.012" mass="0.05" rgba="0.1 0.1 0.1 1"/>',
                f'<site name="tcp" pos="0 0 {2 * hand_hz + tl:.5g}" size="0.005"/>', "</body>"]
    ped = (f'<geom name="pedestal_g" type="cylinder" size="{max(0.08, 1.6 * r):.4g} {g["mount_h_m"] / 2:.5g}" '
           f'pos="0 0 {g["mount_h_m"] / 2:.5g}" mass="10" rgba="0.35 0.35 0.4 1"/>') if g["mount_h_m"] > 0.01 else \
        f'<geom name="pedestal_g" type="cylinder" size="{max(0.08, 1.6 * r):.4g} 0.01" pos="0 0 0.01" mass="5" ' \
        'rgba="0.35 0.35 0.4 1"/>'

    def xml_of(kp, kv, fr) -> str:
        acts = [f'<position name="act_j{k + 1}" joint="{jn}" kp="{kp[k]:.5g}" kv="{kv[k]:.5g}" '
                f'ctrlrange="{"-2 2" if (axes[k] == "y" and k == 1) else "-2.9 2.9"}" forcerange="{-fr[k]:.5g} '
                f'{fr[k]:.5g}"/>' for k, jn in enumerate(names)]
        extra = []
        if grip:
            extra = ['<tendon><fixed name="split"><joint joint="finger_left" coef="0.5"/>'
                     '<joint joint="finger_right" coef="0.5"/></fixed></tendon>',
                     '<equality><joint joint1="finger_left" joint2="finger_right" solimp="0.95 0.99 0.001" '
                     'solref="0.005 1"/></equality>']
            acts.append(f'<position name="gripper" tendon="split" kp="350" kv="10" ctrlrange="0 {g["open_m"]:.4g}" '
                        'forcerange="-100 100"/>')
        qk = list(q_home) + ([g["open_m"], g["open_m"]] if grip else [])
        ck = list(q_home) + ([g["open_m"]] if grip else [])
        return "\n".join([
            f'<mujoco model="{name}">', '<compiler angle="radian" autolimits="true"/>',
            '<option timestep="0.002" integrator="implicitfast"/>',
            f'<default><joint armature="{ARM_ARMATURE}" damping="0.5"/>'
            '<geom contype="2" conaffinity="1" friction="1 0.005 0.0001"/></default>',
            "<worldbody>", '<body name="base" pos="0 0 0">', ped, *body_xml, *hand, *close, "</body>", "</worldbody>",
            *extra, "<actuator>", *acts, "</actuator>",
            f'<keyframe><key name="home" qpos="{_f(*qk)}" ctrl="{_f(*ck)}"/></keyframe>', "</mujoco>"])

    n = len(names)
    m0 = mujoco.MjModel.from_xml_string(xml_of([1.0] * n, [1.0] * n, [1e3] * n))
    d0 = mujoco.MjData(m0)
    d0.qpos[:] = m0.key_qpos[0]
    mujoco.mj_forward(m0, d0)
    M = np.zeros((m0.nv, m0.nv))
    for i in range(m0.nv):  # dense joint-space inertia, column by column
        e = np.zeros(m0.nv)
        e[i] = 1.0
        col = np.zeros(m0.nv)
        mujoco.mj_mulM(m0, d0, col, e)
        M[:, i] = col
    dof_ids = [m0.jnt_dofadr[m0.joint(j).id] for j in names]
    Mkk = np.array([M[i, i] for i in dof_ids])
    # worst gravity torque per joint: arm stretched horizontally forward (pitch joints at pi/2 for the first)
    d0.qpos[:] = m0.key_qpos[0]
    for k, (ax, jn) in enumerate(zip(axes, names)):
        if ax == "y":
            d0.qpos[m0.jnt_qposadr[m0.joint(jn).id]] = math.pi / 2 if k == 1 else 0.0
    mujoco.mj_forward(m0, d0)
    grav = np.abs(np.array([d0.qfrc_bias[i] for i in dof_ids]))
    kp = ARM_W ** 2 * Mkk
    kv = 2.0 * ARM_W * Mkk
    fr = np.maximum(2.0 * grav + 0.3 * kp, 5.0)
    xml = xml_of(kp, kv, fr)
    g.update(kp=[round(float(x), 2) for x in kp], force_max=[round(float(x), 1) for x in fr], n_joints=n)
    member = {"frames": {"base": "body:base", "ee": "site:tcp"},
              "clear_links": links[-2:] + ["hand"]}
    params = {"reach_m": g["reach_m"], "table_x_m": g["table_x_m"], "table_z_m": g["table_z_m"]}
    g["max_reach_m"] = round(reach, 4)
    return xml, member, params, g


# ---------------------------------------------------------------------------------------------------------------
# mobile_base: differential drive (2 driven wheels at a sampled x, 1 or 2 casters, round or box body), skid steer
# (4 or 6 wheels, one velocity drive per side through a fixed tendon), holonomic omni (planar x, y, yaw)
# ---------------------------------------------------------------------------------------------------------------

def _body_geom(shape: str, hl: float, hw: float, hh: float, mass: float, rgba) -> str:
    if shape == "round":
        return f'<geom name="base" type="cylinder" size="{hl:.4g} {hh:.4g}" mass="{mass:.4g}" rgba="{_f(*rgba)} 1"/>'
    return f'<geom name="base" type="box" size="{hl:.4g} {hw:.4g} {hh:.4g}" mass="{mass:.4g}" rgba="{_f(*rgba)} 1"/>'


def gen_diffdrive(rng: np.random.Generator, name: str):
    shape = str(rng.choice(["round", "box"]))
    hl = float(rng.uniform(0.15, 0.45))
    hw = hl if shape == "round" else float(rng.uniform(0.12, min(0.4, 1.1 * hl)))
    rw = float(rng.uniform(0.04, 0.14))
    hh = float(rng.uniform(0.03, 0.08))
    lift = float(rng.uniform(0.0, 0.04))
    zc = rw + lift
    mass = float(rng.uniform(5, 50))
    xw = float(rng.choice([0.0, rng.uniform(-0.5, 0.5) * hl]))
    wwid = float(rng.uniform(0.015, 0.035))
    yw = hw + wwid + 0.01
    vmax = float(rng.uniform(0.4, 1.4))
    wmax = vmax / rw
    acc = float(rng.uniform(1.5, 4.0))
    tau = mass * acc * rw / 2
    kv = tau / (0.25 * wmax)
    rc = min(0.045, 0.7 * zc)
    casters = [0.75 * hl, -0.75 * hl] if abs(xw) < 0.15 * hl else [-math.copysign(0.75 * hl, xw)]
    cg = "".join(f'<geom name="caster{k}" type="sphere" size="{rc:.4g}" pos="{cx:.4g} 0 {-zc + rc + 0.003:.4g}" mass="0.2" '
                 'friction="0.01 0.001 0.0001" solref="0.04 1" priority="1"/>' for k, cx in enumerate(casters))
    wheels = "".join(
        f'<body name="wheel_{s}" pos="{xw:.4g} {sg * yw:.4g} {-lift:.4g}"><joint name="wheel_{s}" type="hinge" '
        f'axis="0 1 0" damping="0.02"/><geom type="cylinder" size="{rw:.4g} {wwid:.4g}" euler="1.5708 0 0" '
        f'mass="{max(0.3, 0.04 * mass):.3g}" solref="0.04 1" priority="1" rgba="0.1 0.1 0.1 1"/></body>' for s, sg in (("l", 1), ("r", -1)))
    xml = "\n".join([
        f'<mujoco model="{name}">', '<compiler angle="radian"/>',
        '<option timestep="0.005" integrator="implicitfast"/>', "<worldbody>",
        f'<body name="base" pos="0 0 {zc:.4g}"><freejoint name="root"/><site name="base_site" pos="0 0 0"/>',
        _body_geom(shape, hl, hw, hh, mass, rng.uniform(0.2, 0.8, 3)), cg, wheels, "</body>", "</worldbody>",
        '<contact><exclude body1="base" body2="wheel_l"/><exclude body1="base" body2="wheel_r"/></contact>',
        "<actuator>",
        *(f'<velocity name="wheel_{s}" joint="wheel_{s}" kv="{kv:.4g}" ctrlrange="{-wmax:.4g} {wmax:.4g}" '
          f'forcerange="{-tau:.4g} {tau:.4g}"/>' for s in ("l", "r")),
        "</actuator>", "</mujoco>"])
    g = {"kind": "diffdrive", "shape": shape, "half_len_m": hl, "half_wid_m": hw, "wheel_r_m": rw,
         "track_m": 2 * yw, "wheel_x_m": xw, "n_casters": len(casters), "mass_kg": mass, "v_max_mps": vmax,
         "accel_mps2": acc, "base_z_m": zc}
    return xml, {"frames": {"base": "site:base_site"}}, \
        {"half_len_m": float(max(hl, yw + wwid)), "base_height_m": zc}, g


def gen_skid(rng: np.random.Generator, name: str):
    nw = int(rng.choice([4, 6], p=[0.7, 0.3]))
    hl = float(rng.uniform(0.2, 0.55))
    hw = float(rng.uniform(0.14, 0.4))
    rw = float(rng.uniform(0.05, 0.15))
    hh = float(rng.uniform(0.04, 0.1))
    lift = float(rng.uniform(0.0, 0.05))
    zc = rw + lift
    mass = float(rng.uniform(8, 70))
    wwid = float(rng.uniform(0.02, 0.045))
    yw = hw + wwid + 0.01
    xs = np.linspace(-0.7 * hl, 0.7 * hl, nw // 2)
    vmax = float(rng.uniform(0.4, 1.3))
    wmax = vmax / rw
    acc = float(rng.uniform(2.0, 4.0))
    # skid turns scrub: torque headroom for the lateral friction of the wheels (mu ~ 1 at the contact)
    tau = mass * (acc + 6.0) * rw / 2
    kv = tau / (0.25 * wmax)
    bodies, ex, tl, tr = [], [], [], []
    for side, sg in (("l", 1), ("r", -1)):
        for k, x in enumerate(xs):
            jn = f"wheel_{side}{k}"
            bodies.append(f'<body name="{jn}" pos="{x:.4g} {sg * yw:.4g} {-lift:.4g}"><joint name="{jn}" '
                          f'type="hinge" axis="0 1 0" damping="0.02"/><geom type="cylinder" size="{rw:.4g} '
                          f'{wwid:.4g}" euler="1.5708 0 0" mass="{max(0.3, 0.03 * mass):.3g}" '
                          'friction="0.9 0.005 0.0001" rgba="0.1 0.1 0.1 1"/></body>')
            ex.append(f'<exclude body1="base" body2="{jn}"/>')
            (tl if sg > 0 else tr).append(f'<joint joint="{jn}" coef="{1.0 / len(xs):.5g}"/>')
    xml = "\n".join([
        f'<mujoco model="{name}">', '<compiler angle="radian"/>',
        '<option timestep="0.005" integrator="implicitfast"/>', "<worldbody>",
        f'<body name="base" pos="0 0 {zc:.4g}"><freejoint name="root"/><site name="base_site" pos="0 0 0"/>',
        _body_geom("box", hl, hw, hh, mass, rng.uniform(0.2, 0.8, 3)), *bodies, "</body>", "</worldbody>",
        "<contact>", *ex, "</contact>",
        f'<tendon><fixed name="drive_l">{"".join(tl)}</fixed><fixed name="drive_r">{"".join(tr)}</fixed></tendon>',
        "<actuator>",
        *(f'<velocity name="wheel_{s}" tendon="drive_{s}" kv="{kv * len(xs):.4g}" ctrlrange="{-wmax:.4g} '
          f'{wmax:.4g}" forcerange="{-tau * len(xs):.4g} {tau * len(xs):.4g}"/>' for s in ("l", "r")),
        "</actuator>", "</mujoco>"])
    g = {"kind": "skid", "n_wheels": nw, "half_len_m": hl, "half_wid_m": hw, "wheel_r_m": rw, "track_m": 2 * yw,
         "wheelbase_m": float(xs[-1] - xs[0]), "mass_kg": mass, "v_max_mps": vmax, "base_z_m": zc}
    return xml, {"frames": {"base": "site:base_site"}}, \
        {"half_len_m": float(max(hl, 0.7 * hl + rw)), "base_height_m": zc}, g


def gen_omni(rng: np.random.Generator, name: str):
    shape = str(rng.choice(["round", "box"]))
    hl = float(rng.uniform(0.15, 0.45))
    hw = hl if shape == "round" else float(rng.uniform(0.12, 0.45))
    hh = float(rng.uniform(0.04, 0.12))
    mass = float(rng.uniform(8, 60))
    vmax = float(rng.uniform(0.4, 1.5))
    wmax = float(rng.uniform(1.0, 2.5))
    acc = float(rng.uniform(1.5, 4.0))
    F = mass * acc
    I = mass * (hl ** 2 + hw ** 2) / 4
    T = I * acc / max(hl, 0.1) * 4
    kvl, kvy = F / (0.15 * vmax), max(T / (0.15 * wmax), 1.0)
    xml = "\n".join([
        f'<mujoco model="{name}">', '<compiler angle="radian"/>',
        '<option timestep="0.005" integrator="implicitfast"/>', "<worldbody>",
        f'<body name="base" pos="0 0 {hh + 0.02:.4g}">',
        '<joint name="base_x" type="slide" axis="1 0 0" damping="1"/>',
        '<joint name="base_y" type="slide" axis="0 1 0" damping="1"/>',
        '<joint name="base_yaw" type="hinge" axis="0 0 1" damping="0.5"/>', '<site name="base_site" pos="0 0 0"/>',
        _body_geom(shape, hl, hw, hh, mass, rng.uniform(0.2, 0.8, 3)), "</body>", "</worldbody>", "<actuator>",
        f'<velocity name="base_x" joint="base_x" kv="{kvl:.4g}" ctrlrange="{-vmax:.4g} {vmax:.4g}" '
        f'forcerange="{-F:.4g} {F:.4g}"/>',
        f'<velocity name="base_y" joint="base_y" kv="{kvl:.4g}" ctrlrange="{-vmax:.4g} {vmax:.4g}" '
        f'forcerange="{-F:.4g} {F:.4g}"/>',
        f'<velocity name="base_yaw" joint="base_yaw" kv="{kvy:.4g}" ctrlrange="{-wmax:.4g} {wmax:.4g}" '
        f'forcerange="{-max(T, 5):.4g} {max(T, 5):.4g}"/>',
        "</actuator>", "</mujoco>"])
    g = {"kind": "omni", "shape": shape, "half_len_m": hl, "half_wid_m": hw, "mass_kg": mass, "v_max_mps": vmax,
         "yaw_rate_max_radps": wmax, "base_z_m": hh + 0.02}
    return xml, {"frames": {"base": "site:base_site"}}, {"half_len_m": float(max(hl, hw)),
                                                         "base_height_m": hh + 0.02}, g


def gen_mobile_base(rng, name):
    # skid steer (gen_skid) is kept out: its scrubbing turns at the 0.02 s planning step did not match the plant
    # (pilot: 2 of 2 failed the consistency stage, one did not move in the plant at all)
    k = rng.choice(["diffdrive", "omni"], p=[0.6, 0.4])
    return {"diffdrive": gen_diffdrive, "skid": gen_skid, "omni": gen_omni}[k](rng, name)


# ---------------------------------------------------------------------------------------------------------------
# rover2d: planar unicycle (rover2d.xml) of sampled footprint, speed, yaw rate and lateral grip
# ---------------------------------------------------------------------------------------------------------------

def gen_rover2d(rng: np.random.Generator, name: str):
    shape = str(rng.choice(["round", "box"], p=[0.3, 0.7]))
    hl = float(rng.uniform(0.12, 0.5))
    hw = hl if shape == "round" else float(rng.uniform(0.1, min(0.45, 1.2 * hl)))
    hh = float(rng.uniform(0.03, 0.12))
    mass = float(rng.uniform(5, 40))
    vmax = float(rng.uniform(0.8, 2.5))
    wmax = float(rng.uniform(1.2, 3.0))
    acc = float(rng.uniform(2.0, 6.0))
    F = mass * acc
    I = mass * (hl ** 2 + hw ** 2) / 3
    T = max(I * 6.0, 5.0)
    grip = 10.0 * mass
    xml = "\n".join([
        f'<mujoco model="{name}">', '<compiler angle="radian"/>',
        '<option timestep="0.005" integrator="implicitfast"/>', "<worldbody>",
        f'<body name="base" pos="0 0 {hh + 0.04:.4g}">',
        '<joint name="base_x" type="slide" axis="1 0 0" damping="0.1"/>',
        '<joint name="base_y" type="slide" axis="0 1 0" damping="0.1"/>',
        '<joint name="base_yaw" type="hinge" axis="0 0 1" damping="0.1"/>', '<site name="base_site" pos="0 0 0"/>',
        _body_geom(shape, hl, hw, hh, mass, rng.uniform(0.2, 0.8, 3)), "</body>", "</worldbody>", "<actuator>",
        f'<velocity name="forward" site="base_site" gear="1 0 0 0 0 0" kv="{F / (0.13 * vmax):.4g}" '
        f'ctrlrange="{-vmax:.4g} {vmax:.4g}" forcerange="{-F:.4g} {F:.4g}"/>',
        f'<velocity name="yaw" joint="base_yaw" kv="{T / (0.3 * wmax):.4g}" ctrlrange="{-wmax:.4g} {wmax:.4g}" '
        f'forcerange="{-T:.4g} {T:.4g}"/>',
        f'<general name="lateral_grip" site="base_site" gear="0 1 0 0 0 0" gainprm="0" biastype="affine" '
        f'biasprm="0 0 {-grip:.4g}" ctrlrange="0 1e-6" forcerange="{-1.4 * F:.4g} {1.4 * F:.4g}"/>',
        "</actuator>", "</mujoco>"])
    g = {"shape": shape, "half_len_m": hl, "half_wid_m": hw, "mass_kg": mass, "v_max_mps": vmax,
         "yaw_rate_max_radps": wmax, "accel_mps2": acc, "base_z_m": hh + 0.04}
    return xml, {"frames": {"base": "site:base_site"}}, {"half_len_m": float(max(hl, hw)),
                                                         "base_height_m": hh + 0.04}, g


# ---------------------------------------------------------------------------------------------------------------
# kart: Ackermann car (kart.xml) of sampled wheelbase, track, wheel radius, mass, steering limit, drive force and
# drive layout (rear or all wheel)
# ---------------------------------------------------------------------------------------------------------------

def gen_kart(rng: np.random.Generator, name: str):
    wb = float(rng.uniform(0.95, 1.6))
    track = float(rng.uniform(0.8, 1.3))
    rw = float(rng.uniform(0.11, 0.18))
    ww = float(rng.uniform(0.06, 0.1))
    mass = float(rng.uniform(140, 300))
    steer = float(rng.uniform(0.35, 0.6))
    awd = bool(rng.random() < 0.3)
    force = float(mass * rng.uniform(3.5, 6.5))  # max drive force, N
    hl = wb / 2 + rw + float(rng.uniform(0.05, 0.2))
    hw = track / 2 - ww - 0.03
    zc = rw + float(rng.uniform(0.0, 0.04))
    wz = -(zc - rw)
    xf, xr, y = wb / 2, -wb / 2, track / 2
    wheel = f'<geom type="cylinder" size="{rw:.4g} {ww:.4g}" euler="1.5708 0 0" mass="{0.02 * mass:.3g}" ' \
            'rgba="0.1 0.1 0.1 1"/>'
    front = "".join(
        f'<body name="steer_f{s}" pos="{xf:.4g} {sg * y:.4g} {wz:.4g}"><joint name="steer_f{s}" type="hinge" '
        f'axis="0 0 1" range="{-steer:.4g} {steer:.4g}" damping="5"/><inertial pos="0 0 0" mass="0.5" '
        f'diaginertia="0.01 0.01 0.01"/><body name="wheel_f{s}"><joint name="wheel_f{s}" type="hinge" axis="0 1 0" '
        f'damping="0.1"/>{wheel}</body></body>' for s, sg in (("l", 1), ("r", -1)))
    rear = "".join(
        f'<body name="wheel_r{s}" pos="{xr:.4g} {sg * y:.4g} {wz:.4g}"><joint name="wheel_r{s}" type="hinge" '
        f'axis="0 1 0" damping="0.1"/>{wheel}</body>' for s, sg in (("l", 1), ("r", -1)))
    driven = ["rl", "rr"] + (["fl", "fr"] if awd else [])
    tq = force * rw / len(driven)
    xml = "\n".join([
        f'<mujoco model="{name}">', '<compiler angle="radian"/>',
        '<option timestep="0.005" integrator="implicitfast"/>',
        '<default><geom friction="0.95 0.005 0.0001"/></default>', "<worldbody>",
        f'<body name="chassis" pos="0 0 {zc:.4g}"><freejoint name="root"/><site name="base_site" pos="0 0 0"/>',
        f'<geom name="chassis" type="box" size="{hl:.4g} {hw:.4g} 0.05" mass="{0.9 * mass:.4g}" '
        f'rgba="{_f(*rng.uniform(0.2, 0.9, 3))} 1"/>',
        '<geom name="seat" type="box" size="0.2 0.2 0.15" pos="-0.2 0 0.2" mass="0.001" rgba="0.2 0.2 0.2 1"/>',
        front, rear, "</body>", "</worldbody>",
        "<contact>", *(f'<exclude body1="chassis" body2="wheel_{w}"/>' for w in ("fl", "fr", "rl", "rr")),
        "</contact>",
        '<equality><joint joint1="steer_fl" joint2="steer_fr"/></equality>', "<actuator>",
        f'<position name="steer" joint="steer_fl" kp="400" ctrlrange="{-steer:.4g} {steer:.4g}"/>',
        *(f'<motor name="drive_{w}" joint="wheel_{w}" gear="1" ctrlrange="{-tq:.4g} {tq:.4g}"/>' for w in driven),
        "</actuator>", "</mujoco>"])
    g = {"wheelbase_m": wb, "track_m": track, "wheel_r_m": rw, "mass_kg": mass, "max_steer_rad": steer,
         "drive": "awd" if awd else "rwd", "drive_force_N": force, "half_len_m": hl, "half_wid_m": track / 2 + ww,
         "base_z_m": zc}
    return xml, {"frames": {"base": "site:base_site"}}, {"half_len_m": float(hl), "base_height_m": zc}, g


# ---------------------------------------------------------------------------------------------------------------
# quadrotor: multirotor (x2.xml style thrust motors on sites) with 4, 6 or 8 rotors in an x or + layout, sampled
# arm length, mass and thrust-to-weight
# ---------------------------------------------------------------------------------------------------------------

def gen_quadrotor(rng: np.random.Generator, name: str):
    nr = int(rng.choice([4, 6, 8], p=[0.6, 0.3, 0.1]))
    layout = str(rng.choice(["x", "plus"])) if nr == 4 else "x"
    arm = float(rng.uniform(0.08, 0.35))
    mass = float(rng.uniform(0.3, 4.0))
    tw = float(rng.uniform(1.8, 3.2))
    tmax = tw * mass * 9.81 / nr
    km = float(rng.uniform(0.01, 0.03))
    hb = 0.25 * arm
    off = math.pi / nr if layout == "x" else 0.0
    sites, acts, geoms = [], [], []
    for k in range(nr):
        th = off + 2 * math.pi * k / nr
        x, y = arm * math.cos(th), arm * math.sin(th)
        spin = 1 if k % 2 == 0 else -1
        sites.append(f'<site name="thrust{k + 1}" pos="{x:.4g} {y:.4g} 0.02"/>')
        geoms.append(f'<geom name="arm{k}" type="capsule" fromto="0 0 0 {x:.4g} {y:.4g} 0" size="{0.06 * arm:.4g}" '
                     f'mass="{0.03 * mass:.4g}" rgba="0.2 0.2 0.2 1"/>')
        geoms.append(f'<geom name="rotor{k}" type="cylinder" size="{0.45 * arm:.4g} 0.005" pos="{x:.4g} {y:.4g} '
                     f'0.03" mass="{0.01 * mass:.4g}" contype="0" conaffinity="0" rgba="0.6 0.6 0.6 0.4"/>')
        acts.append(f'<motor name="thrust{k + 1}" site="thrust{k + 1}" gear="0 0 1 0 0 {spin * km:.4g}" '
                    f'ctrlrange="0 {tmax:.4g}"/>')
    body_mass = mass * (1 - 0.04 * nr)
    xml = "\n".join([
        f'<mujoco model="{name}">', '<compiler angle="radian"/>', '<option timestep="0.002"/>', "<worldbody>",
        f'<body name="body" pos="0 0 0.3"><freejoint name="root"/>',
        f'<geom name="core" type="box" size="{hb:.4g} {hb:.4g} {0.3 * hb:.4g}" mass="{body_mass:.4g}" '
        f'rgba="{_f(*rng.uniform(0.2, 0.9, 3))} 1"/>', *geoms, *sites, "</body>", "</worldbody>",
        "<actuator>", *acts, "</actuator>", "</mujoco>"])
    g = {"n_rotors": nr, "layout": layout, "arm_m": arm, "mass_kg": mass, "thrust_to_weight": tw, "yaw_coef": km}
    return xml, {"frames": {"base": "body:body"}}, {"half_len_m": float(arm * 1.45)}, g


GENERATORS = {"arm": gen_arm, "mobile_base": gen_mobile_base, "rover2d": gen_rover2d, "kart": gen_kart,
              "quadrotor": gen_quadrotor}


# ---------------------------------------------------------------------------------------------------------------
# manifest and runtime registration
# ---------------------------------------------------------------------------------------------------------------

def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def write_jsonl(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.rename(p)


def generate(counts: dict[str, int], seed: int = 0, start: int = 0) -> list[dict]:
    """Draw counts[family] robots per family; MJCF to MJCF_DIR, rows to MANIFEST (appended, names unique)."""
    MJCF_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(MANIFEST)
    have = {r["name"] for r in rows}
    sig = {r.get("sig") for r in rows}
    new = []
    for fam, n in counts.items():
        k = start
        made = 0
        while made < n:
            name = f"{PREFIX}_{fam}_{k:04d}"
            rng = np.random.default_rng([seed, GEN_FAMILIES.index(fam), k])
            k += 1
            if name in have:
                made += 1
                continue
            xml, member, params, g = GENERATORS[fam](rng, name)
            s = json.dumps({kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in sorted(g.items())
                            if kk not in ("kp", "force_max")})
            if s in sig:  # identical structure and dimensions at mm resolution: not a distinct robot
                continue
            sig.add(s)
            (MJCF_DIR / f"{name}.xml").write_text(xml)
            new.append({"name": name, "family": fam, "mjcf": f"{SRC}:{name}.xml", "member": member,
                        "params": params, "gen": g, "sig": s, "funnel": {}})
            made += 1
    write_jsonl(MANIFEST, rows + new)
    return new


_STATE: dict = {}


def _current_mjcf_dir() -> Path:
    env = os.environ.get("TASKGEN_ROBOTS_OPS")
    if env:
        return Path(os.path.expanduser(env)) / "mjcf"
    return MJCF_DIR


def _default_manifest_path() -> Path:
    env = os.environ.get("TASKGEN_MANIFEST")
    if env:
        return Path(os.path.expanduser(env))
    if MANIFEST_V6.exists():
        return MANIFEST_V6
    ops_v6 = _current_mjcf_dir().parent / "manifest_v6_120.jsonl"
    if ops_v6.exists():
        return ops_v6
    return MANIFEST


def register_robots(rows: list[dict] | str | Path | None = None, only_valid: bool = False,
                    manifest: str | Path | None = None) -> list[str]:
    """Inject manifest members into the robot registry of this process (idempotent; a later call replaces them)."""
    from spec2mpc.core import io as core_io
    from spec2mpc.oracle import seeds
    from spec2mpc.robots.v2 import registry as reg
    if isinstance(rows, (str, Path)):
        rows = read_jsonl(Path(rows))
    elif rows is None:
        mpath = Path(manifest) if manifest is not None else _default_manifest_path()
        rows = read_jsonl(mpath)
    if only_valid:
        rows = [r for r in rows if r.get("valid")]
    if not _STATE:
        _STATE.update(load=core_io.load_family_config, resolve=reg._resolve_mjcf, rel=reg.relative_mjcf_path,
                      res=reg.resolve_mjcf_path, load_robot=reg.load_robot, sites=reg._added_sites,
                      gains=reg._set_gains)

        @lru_cache(maxsize=None)
        def _base_cfg(family: str) -> dict:
            return _STATE["load"](family)

        _STATE["base_cfg"] = _base_cfg

        def load_family_config(family: str) -> dict:
            cfg = _base_cfg(family)
            add = _STATE["extra"].get(family)
            if not add:
                return cfg
            key = ("cfg", family, id(add))
            if key not in _STATE:
                c = dict(cfg)
                c["members"] = list(cfg["members"]) + add
                _STATE[key] = c
            return _STATE[key]

        def _resolve_mjcf(ref: str) -> str:
            src, _, rel = ref.partition(":")
            if src == SRC:
                return str(_current_mjcf_dir() / rel)
            return _STATE["resolve"](ref)

        key = "taskgen/robots/mjcf/"
        alt_key = "robots/mjcf/"

        def _split_rel(path: str) -> str | None:
            s = str(path)
            if key in s:
                return s.split(key, 1)[1]
            if alt_key in s:
                return s.split(alt_key, 1)[1]
            return None

        def relative_mjcf_path(path: str) -> str:
            rel = _split_rel(path)
            return key + rel if rel is not None else _STATE["rel"](path)

        def resolve_mjcf_path(path: str) -> str:
            rel = _split_rel(path)
            return str(_current_mjcf_dir() / rel) if rel is not None else _STATE["res"](path)

        def _ours(path: str) -> bool:
            return _split_rel(path) is not None

        @lru_cache(maxsize=None)
        def _added_sites(path: str) -> tuple:
            return () if _ours(path) else _STATE["sites"](path)

        @lru_cache(maxsize=None)
        def _set_gains(path: str) -> tuple:
            return ((), ()) if _ours(path) else _STATE["gains"](path)

        def load_robot(family: str, name: str, seed):
            rob = _STATE["load_robot"](family, name, seed)
            m = reg._member(family, name)
            if name.startswith(PREFIX + "_") or "tg_params" in m:
                p = m.get("tg_params") or {}
                fl = m.get("tg_floors") or {}
                rt = m.get("tg_runtime") or {}
                rob = dataclasses.replace(
                    rob,
                    params={**rob.params, **p},
                    floors={**rob.floors, **fl},
                    runtime={**rob.runtime, **rt},
                )
            return rob

        reg.load_family_config = load_family_config
        reg._resolve_mjcf = _resolve_mjcf
        reg.relative_mjcf_path = relative_mjcf_path
        reg.resolve_mjcf_path = resolve_mjcf_path
        reg._added_sites = _added_sites
        reg._set_gains = _set_gains
        reg.load_robot = load_robot
        import spec2mpc.robots.v2 as rv2
        rv2.load_robot = load_robot
    extra: dict[str, list[dict]] = {}
    base_names_by_fam: dict[str, set[str]] = {}
    _ROWS.clear()
    _ROWS.update({r["name"]: r for r in rows})
    for r in rows:
        fam = r["family"]
        if fam not in base_names_by_fam:
            base_names_by_fam[fam] = {m["name"] for m in _STATE["base_cfg"](fam)["members"]}
        if r["name"] in base_names_by_fam[fam]:
            continue
        m = {
            "name": r["name"],
            "mjcf": r["mjcf"],
            **r["member"],
            "tg_params": r.get("params") or {},
            "tg_floors": r.get("floors") or {},
            "tg_runtime": r.get("runtime") or {},
        }
        extra.setdefault(fam, []).append(m)
    _STATE["extra"] = extra
    for k in [k for k in _STATE if isinstance(k, tuple)]:
        del _STATE[k]
    reg._member.cache_clear() if hasattr(reg._member, "cache_clear") else None
    reg._nominal_model.cache_clear()
    # generated grippers put the tcp site at the pad centre, as the panda's: grasp at the object's centre height
    for r in rows:
        if r["family"] == "arm" and r["name"].startswith(PREFIX + "_"):
            seeds.GRASP_Z[r["name"]] = 0.0
    return [r["name"] for r in rows]


def robot(name: str, seed: int | None = 0, family: str | None = None):
    from spec2mpc.robots.v2 import registry as reg
    fam = family
    if fam is None and name in _ROWS:
        fam = _ROWS[name]["family"]
    if fam is None:
        if name.startswith(f"{PREFIX}_quad_"):
            fam = "quadruped"
        elif name.startswith(f"{PREFIX}_hum_"):
            fam = "humanoid"
        else:
            fam = next((f for f in GEN_FAMILIES if name.startswith(f"{PREFIX}_{f}_")), None)
    if fam is None:
        for f in reg.FAMILIES:
            if any(m["name"] == name for m in reg.load_family_config(f)["members"]):
                fam = f
                break
    if fam is None:
        raise KeyError(f"unknown robot {name!r}")
    return reg.load_robot(fam, name, seed)


# ---------------------------------------------------------------------------------------------------------------
# validation funnel
# ---------------------------------------------------------------------------------------------------------------

FLOOR_WORLD = ('<mujoco><worldbody><body name="floor"><geom name="floor_g0" type="plane" size="50 50 0.1"/></body>'
               '</worldbody></mujoco>')
PLAN_DT, PLANT_DT = 0.02, None
ARM_STEPS = [(0.01, 0.485), (0.02, 0.97)]  # (sample step, planning joint speed limit), tests/v2/test_panda_gains


def _peak_speeds(m: mujoco.MjModel, dt: float, step: float) -> np.ndarray:
    # tests/v2/test_panda_gains._peak_speeds: peak joint speed over 0.5 s after a target step on each arm servo
    from spec2mpc.mpc.sampling.stages import hold_ctrl
    m.opt.timestep = dt
    q0 = m.key_qpos[0] if m.nkey else m.qpos0
    servos = [i for i in range(m.nu) if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT
              and m.actuator_biasprm[i, 1] < 0 and "finger" not in m.joint(m.actuator_trnid[i, 0]).name]
    dofs = [m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in servos]
    d = mujoco.MjData(m)
    d.qpos[:] = q0
    mujoco.mj_forward(m, d)
    u0 = hold_ctrl(m, d, True)
    out = []
    for i in servos:
        d = mujoco.MjData(m)
        d.qpos[:] = q0
        mujoco.mj_forward(m, d)
        d.ctrl[:] = u0
        d.ctrl[i] += step
        peak = 0.0
        for _ in range(round(0.5 / dt)):
            mujoco.mj_step(m, d)
            peak = max(peak, float(np.abs(d.qvel[dofs]).max()))
        out.append(peak)
    return np.array(out)


def _base_xy_yaw(m, d) -> np.ndarray:
    from spec2mpc.mpc.sampling.env import base_index
    bq, _ = base_index(m)
    q = d.qpos[bq]
    if len(q) == 7:
        w, x, y, z = q[3:]
        return np.array([q[0], q[1], math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))])
    return q.copy()


def _drive_cmds(m) -> list[np.ndarray]:
    # constant commands for the ground consistency check: straight at half speed, and a turn
    from spec2mpc.mpc.sampling.stages import hold_ctrl
    names = [m.actuator(i).name for i in range(m.nu)]
    lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    base = hold_ctrl(m, d, False)
    out = []
    for turn in (False, True):
        u = base.copy()
        for i, n in enumerate(names):
            if n in ("wheel_l", "wheel_r"):
                u[i] = 0.5 * hi[i] * (0.4 if (turn and n == "wheel_r") else 1.0)
            elif n in ("forward", "base_x"):
                u[i] = 0.5 * hi[i]
            elif n in ("yaw", "base_yaw"):
                u[i] = 0.4 * hi[i] if turn else 0.0
            elif n.startswith("drive_"):
                u[i] = 0.25 * hi[i]
            elif n == "steer":
                u[i] = 0.5 * hi[i] if turn else 0.0
        out.append(u)
    return out


def _roll(m, u: np.ndarray, T: float, dt: float, nstep_ctrl: float = 0.02) -> np.ndarray:
    m = copy.copy(m)
    m.opt.timestep = dt
    d = mujoco.MjData(m)
    if m.nkey:
        d.qpos[:] = m.key_qpos[0]
    mujoco.mj_forward(m, d)
    d.ctrl[:] = u
    for _ in range(round(T / dt)):
        mujoco.mj_step(m, d)
    if not np.all(np.isfinite(d.qpos)):
        return np.full(3, np.nan)
    return _base_xy_yaw(m, d)


def funnel(name: str, behavior: bool = False) -> dict:
    """Validation stages for one registered robot; each stage records ok and its numbers, the first failure stops."""
    from spec2mpc.mpc.sampling.env import compose
    from spec2mpc.mpc.sampling.solver import planning_model
    from spec2mpc.robots.v2 import build_model, robot_frames_as_entities
    from spec2mpc.mpc.sampling.stages import resolve_frames, hold_ctrl, gripper_actuators
    out: dict = {}
    # 1 compiles
    try:
        rob = robot(name, 0)
        m = build_model(rob)
        out["compiles"] = {"ok": True, "nq": int(m.nq), "nu": int(m.nu), "nbody": int(m.nbody)}
    except Exception as e:  # noqa: BLE001
        out["compiles"] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
        return out
    # 2 frames
    try:
        resolve_frames(m, rob)
        q0 = m.key_qpos[0] if m.nkey else m.qpos0
        ents = robot_frames_as_entities(rob, q0)
        out["frames"] = {"ok": sorted(e.id for e in ents) == sorted(FRAMES[rob.family]), "frames": rob.frames}
        if rob.family == "arm":
            out["frames"]["has_gripper"] = bool(gripper_actuators(m, rob.actuators))
            ee = next(e for e in ents if e.id == "ee").pose[:3]
            out["frames"]["ee_home"] = [round(float(x), 3) for x in ee]
            out["frames"]["ok"] &= bool(ee[2] > rob.params["table_z_m"] + 0.05)
    except Exception as e:  # noqa: BLE001
        out["frames"] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
    if not out["frames"]["ok"]:
        return out
    # 3 passive: 3 s at rest under the stop command in the composed world (floor for ground robots)
    try:
        cm, rm, mp = compose(FLOOR_WORLD, rob)
        cd = mujoco.MjData(cm)
        from spec2mpc.mpc.sampling.env import start_qpos
        cd.qpos[mp.q_c] = start_qpos(rm, rob.family, None)[mp.q_r]
        mujoco.mj_forward(cm, cd)
        rd = mujoco.MjData(rm)
        rd.qpos[:] = start_qpos(rm, rob.family, None)
        mujoco.mj_forward(rm, rd)
        u = hold_ctrl(rm, rd, rob.family == "arm")
        if rob.family == "quadrotor":
            u = hold_ctrl(rm, rd, False)
        cd.ctrl[mp.act] = u
        fr = resolve_frames(cm, rob)
        p0 = fr.pos(cd).copy()
        vmax = 0.0
        for _ in range(round(3.0 / cm.opt.timestep)):
            mujoco.mj_step(cm, cd)
            vmax = max(vmax, float(np.abs(cd.qvel).max(initial=0.0)))
        p1 = fr.pos(cd)
        drift = float(np.linalg.norm(p1 - p0, axis=1).max())
        finite = bool(np.all(np.isfinite(cd.qpos)))
        upright = True
        if rob.family in ("mobile_base", "kart"):
            bz = cd.xmat[cm.body(rm.body(int(rm.jnt_bodyid[0])).name).id].reshape(3, 3)[2, 2]
            upright = bool(bz > 0.95)
        lim = {"arm": 0.03, "quadrotor": 0.3}.get(rob.family, 0.05)
        out["passive"] = {"ok": finite and drift < lim and upright, "drift_m": round(drift, 4),
                          "upright": upright, "finite": finite}
    except Exception as e:  # noqa: BLE001
        out["passive"] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
    if not out["passive"]["ok"]:
        return out
    # 4 planner vs plant: the 0.02 s planning model reproduces the plant's motion
    try:
        pm = planning_model(rob)
        if rob.family == "arm":
            res = []
            ok = True
            for step, lim in ARM_STEPS:
                coarse = _peak_speeds(copy.copy(pm), PLAN_DT, step)
                fine = _peak_speeds(copy.copy(pm), pm.opt.timestep if PLANT_DT is None else PLANT_DT, step)
                ok &= bool(np.all((coarse <= lim) | (fine > lim)))
                ratio = coarse / np.maximum(fine, 1e-6)
                ok &= bool(np.all((ratio > 0.5) & (ratio < 2.0)))
                res.append({"step": step, "coarse_max": round(float(coarse.max()), 3),
                            "fine_max": round(float(fine.max()), 3), "ratio_min": round(float(ratio.min()), 3),
                            "ratio_max": round(float(ratio.max()), 3)})
            out["consistency"] = {"ok": ok, "steps": res}
        elif rob.family == "quadrotor":
            fine_dt = build_model(rob).opt.timestep
            d = mujoco.MjData(pm)
            mujoco.mj_forward(pm, d)
            u = hold_ctrl(pm, d, False)
            u2 = u * np.r_[1.05, np.ones(len(u) - 1)]
            res = []
            for uu in (u, u2):
                a = _roll_free(pm, uu, 1.0, PLAN_DT)
                b = _roll_free(pm, uu, 1.0, fine_dt)
                res.append(float(np.linalg.norm(a - b)))
            out["consistency"] = {"ok": bool(np.all(np.isfinite(res)) and max(res) < 0.15),
                                  "pos_err_m": [round(x, 4) for x in res]}
        else:
            fine_dt = build_model(rob).opt.timestep
            res = []
            ok = True
            for u in _drive_cmds(pm):
                a = _roll(pm, u, 2.0, PLAN_DT)
                b = _roll(pm, u, 2.0, fine_dt)
                da, db = np.linalg.norm(a[:2]), np.linalg.norm(b[:2])
                ratio = da / max(db, 1e-6)
                yaw_err = abs((a[2] - b[2] + np.pi) % (2 * np.pi) - np.pi)
                pos_err = float(np.linalg.norm(a[:2] - b[:2]))
                ok &= bool(np.isfinite(ratio) and db > 0.05 and 0.7 < ratio < 1.3 and pos_err < 0.25 * max(db, 0.2)
                           and yaw_err < 0.3)
                res.append({"plan_m": round(float(da), 3), "plant_m": round(float(db), 3),
                            "pos_err_m": round(pos_err, 3), "yaw_err_rad": round(float(yaw_err), 3)})
            out["consistency"] = {"ok": ok, "cmds": res}
    except Exception as e:  # noqa: BLE001
        out["consistency"] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
    if not out["consistency"]["ok"] or not behavior:
        return out
    out["behavior"] = default_behavior(rob, n_programs=BEHAVIOR_N[rob.family])
    return out


def _roll_free(m, u, T, dt):
    m = copy.copy(m)
    m.opt.timestep = dt
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    d.ctrl[:] = u
    for _ in range(round(T / dt)):
        mujoco.mj_step(m, d)
    return d.qpos[:3].copy() if np.all(np.isfinite(d.qpos)) else np.full(3, np.nan)


def cpu_mpc(rob, seed: int, nthread: int = 2):
    # eval_solver's planner (batch.eval_plan: coarse 0.02 s plans, replan at 50 Hz) with CPU MuJoCo rollouts: MJX
    # on a CPU-only host is many times slower
    from spec2mpc.oracle.batch import Batcher, OracleMPC, eval_plan
    p = eval_plan(rob)
    b = Batcher(rob, plan_coarse=p["plan_coarse"], plan_dt=0.02, backend="cpu", nthread=nthread)
    return OracleMPC(rob, b, replan_every=p["replan_every"], seed=seed)


# seed programs tried, in library order, until one succeeds: the registry kart needs the 7th follow_course seed
# (pilot 2026-12-07); skydio_x2 fails hover, fly_to and gate_course on its first 3, so multirotors are not validated
BEHAVIOR_N = {"arm": 2, "mobile_base": 3, "rover2d": 3, "kart": 8, "quadrotor": 3}
BEHAVIOR_GOAL = {"arm": "reach", "mobile_base": "go_to", "rover2d": "go_to", "kart": "follow_course",
                 "quadrotor": "hover"}


def default_behavior(rob, n_programs: int = 2, seeds_: tuple = (0,), goal: str | None = None) -> dict:
    """The family's default task (arm reach, wheeled go_to, kart follow_course, quadrotor hover) on one card:
    the oracle seed library's first programs rolled out in MjSimEnv and scored by the hidden test."""
    from spec2mpc.mpc.sampling.env import MjSimEnv
    from spec2mpc.oracle import seeds
    from spec2mpc.oracle.search import ground_truth_scene
    from spec2mpc.rubric.v2 import score
    from spec2mpc.tasks.cards import make_card
    goal = goal or BEHAVIOR_GOAL[rob.family]
    t0 = time.perf_counter()
    try:
        card = make_card(goal, rob, 1000, "neutral", "train", source="taskgen_robots")
        scene = ground_truth_scene(card)
        from spec2mpc.taskgen import registry as treg
        progs = (seeds.library(goal, card, scene) + treg.drafts(card))[:n_programs]
        tries = []
        for k, p in enumerate(progs):
            for sd in seeds_:
                env = MjSimEnv(rob, seed=sd)
                env.mpc = cpu_mpc(rob, sd)
                env.reset(card.public, sd)
                ep = env.run_program(p, card.test.horizon_s)
                s = score(card.test, ep.trace)
                tries.append({"program": k, "seed": sd, "status": ep.status, "success": bool(s.get("success")),
                              "score": round(float(s.get("score", 0.0)), 3),
                              "false": [k_ for k_, v in s.get("per_predicate", {}).items() if not v]})
            if tries and all(t["success"] for t in tries if t["program"] == k):
                break
        ok = any(all(t["success"] for t in tries if t["program"] == k) for k in {t["program"] for t in tries})
        return {"ok": bool(ok), "goal": goal, "task_id": card.public.task_id, "tries": tries,
                "wall_s": round(time.perf_counter() - t0, 1)}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "goal": goal, "error": f"{type(e).__name__}: {e}"[:300],
                "tb": traceback.format_exc(limit=-3)[-800:], "wall_s": round(time.perf_counter() - t0, 1)}


STAGES = ("compiles", "frames", "passive", "consistency", "behavior")


def passed(f: dict, behavior: bool = True) -> bool:
    need = STAGES if behavior else STAGES[:-1]
    return all(f.get(s, {}).get("ok") for s in need)


# ---------------------------------------------------------------------------------------------------------------
# task assignment
# ---------------------------------------------------------------------------------------------------------------

def task_types(family: str) -> list[str]:
    from spec2mpc.tasks.goals import GOALS
    return sorted(n for n, g in GOALS.items() if family in g.families)


def needs_gripper(goal: str) -> bool:
    from spec2mpc.taskgen import registry as treg
    from spec2mpc.tasks.goals import GRIPPER_GOALS
    return goal in GRIPPER_GOALS or (goal in treg.MODULES and "arm" in treg.MODULES[goal].FAMILIES)


def check_assignment(rob, goal: str, seed: int) -> list[str]:
    """check.check_card for a generated task type; for a built-in goal the same checks with the oracle seed
    library's programs (check_card reads only generated types' programs): world compiles with the robot, every
    test pointer names a scene entity or robot frame, and at least one seed program passes the validator."""
    from spec2mpc.taskgen import check, registry as treg
    from spec2mpc.tasks.cards import make_card
    style = check.STYLE_CYCLE[seed % len(check.STYLE_CYCLE)]
    try:
        card = make_card(goal, rob, seed, style, "train", source="taskgen_robots")
        if goal in treg.MODULES:
            return check.check_card(card) + fit_errors(rob, card)
        from spec2mpc.mpc.sampling.env import MjSimEnv, compose
        from spec2mpc.oracle import seeds
        from spec2mpc.program import validate
        xml, scene = MjSimEnv(rob).world_of(card.public)
        compose(xml, rob)
        ok = {e.id for e in scene.entities} | set(rob.frames) | {"robot", "floor", "base"}
        errs = [f"predicate {d['pred']}: unknown pointer {a}" for d in card.test.predicates for a in d["args"]
                if a not in ok]
        errs += [f"graded {d['term']}: unknown pointer {a}" for d in card.test.graded for a in d["args"] if a not in ok]
        # the oracle drops seed programs the validator rejects (search._valid), so one valid seed suffices here; the
        # registry kart's lane_follow seed 14 fails the validator on every card (param_out_of_range)
        progs = seeds.library(goal, card, scene)
        bad = [f"program {k}: {e}" for k, p in enumerate(progs) for e in validate(p, rob, scene)]
        if len({b_.split(":")[0] for b_ in bad}) == len(progs):
            errs += ["no valid seed program"] + bad[:2]
        return errs + fit_errors(rob, card, scene)
    except Exception as e:  # noqa: BLE001
        return [f"{type(e).__name__}: {e}"[:300]]


def fit_errors(rob, card, scene=None) -> list[str]:
    """Capability beyond the static checks. Arm: every point the test names (entities it points at, at_pose targets)
    lies within 0.97 of the stretched shoulder-to-wrist length from the shoulder, with the wrist above it by the
    hand length plus 0.08 m. Ground robots: the footprint width plus the clearance floor on both sides fits the
    built-in scene's corridor, track or lane (generated task types scale their scenes by half_len_m)."""
    from spec2mpc.taskgen import registry as treg
    row = _ROWS.get(rob.name)
    if row is None:
        return []
    g = row["gen"]
    if scene is None:
        from spec2mpc.oracle.search import ground_truth_scene
        scene = ground_truth_scene(card)
    ids = {e.id: e for e in scene.entities}
    if rob.family == "arm":
        pts = []
        for d in card.test.predicates:
            if d["pred"] not in REACH_PREDS:
                continue
            if "pose" in d:
                pts.append(("pose", np.asarray(d["pose"][:3], float)))
            for a in d["args"]:
                e = ids.get(a)
                if e is None or a in ("floor", "table_0", "counter_0") or e.kind not in ("object", "fixture", "region"):
                    continue
                top = float(e.pose[2] + (e.extent[2] if e.extent is not None else 0.0))
                pts.append((a, np.array([e.pose[0], e.pose[1], top])))
        bad = []
        for nm, p in pts:
            err = ik_error(rob, p + [0.0, 0.0, REACH_ABOVE_M])
            if err > REACH_TOL_M:
                bad.append(f"out of reach: {nm} by {err:.3f} m")
        return bad[:3]
    if card.public.goal in treg.MODULES or rob.family == "quadrotor":
        return []
    from spec2mpc.tasks.goals import GOALS
    from spec2mpc.tasks.scenes import layout
    from spec2mpc.mpc.sampling.stages import footprint_box
    kind = GOALS[card.public.goal].scene_kind(card.public.scene_seed)
    key = {"course": "corridor_w_m", "track": "track_w_m", "road": "lane_w_m"}.get(kind)
    if key is None:
        return []
    _, half = footprint_box(rob)
    need = 2 * float(half[1]) + 2 * float(rob.floors.get("min_clearance_m", 0.0))
    have = layout(rob, key)
    return [f"too wide for {key}: {need:.2f} m > {have:.2f} m"] if need > have else []


_ROWS: dict[str, dict] = {}
# arm reach rule: the ee (tcp) gets within REACH_TOL_M of a point REACH_ABOVE_M over the top of every entity a goal
# predicate names (and every at_pose target), by position-only damped least squares within the joint limits
REACH_PREDS = ("at_pose", "held", "in_region", "inside", "on", "open_frac", "upright", "tipped", "scrubbed", "set_down")
REACH_ABOVE_M = 0.03
REACH_TOL_M = 0.02


def ik_error(rob, target: np.ndarray, iters: int = 300) -> float:
    """Distance (m) the ee frame stays from target after position-only IK from the home pose, joint limits held."""
    from spec2mpc.robots.v2 import build_model, frame_ref
    m = build_model(rob)
    d = mujoco.MjData(m)
    d.qpos[:] = m.key_qpos[0] if m.nkey else m.qpos0
    kind, ref = frame_ref(rob, "ee")
    sid = mujoco.mj_name2id(m, {"site": mujoco.mjtObj.mjOBJ_SITE, "body": mujoco.mjtObj.mjOBJ_BODY}[kind], ref)
    arm = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    dofs = np.array([m.jnt_dofadr[j] for j in arm])
    qa = np.array([m.jnt_qposadr[j] for j in arm])
    lo, hi = m.jnt_range[arm, 0], m.jnt_range[arm, 1]
    jp = np.zeros((3, m.nv))
    best = np.inf
    for _ in range(iters):
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        x = d.site_xpos[sid] if kind == "site" else d.xpos[sid]
        e = np.asarray(target) - x
        best = min(best, float(np.linalg.norm(e)))
        if best < 1e-3:
            break
        if kind == "site":
            mujoco.mj_jacSite(m, d, jp, None, sid)
        else:
            mujoco.mj_jacBody(m, d, jp, None, sid)
        J = jp[:, dofs]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), e)
        d.qpos[qa] = np.clip(d.qpos[qa] + np.clip(dq, -0.2, 0.2), lo, hi)
    return best


# ---------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------

def _shard(rows: list[dict], shard: str) -> list[dict]:
    i, k = map(int, shard.split("/"))
    return rows[i::k]


def cmd_validate(a) -> None:
    rows = read_jsonl(MANIFEST)
    register_robots(rows)
    mine = _shard([r for r in rows if not a.family or r["family"] in a.family.split(",")], a.shard)
    if a.reverse:  # extra workers from the other end of the list (a robot done meanwhile is skipped)
        mine = mine[::-1]
    out_dir = OPS / "funnel"
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in mine:
        f = out_dir / f"{r['name']}.json"
        prev = json.loads(f.read_text()) if f.exists() else None
        if prev and (not a.behavior or "behavior" in prev or not passed(prev, False)):
            continue
        t0 = time.perf_counter()
        res = funnel(r["name"], a.behavior)
        res["wall_s"] = round(time.perf_counter() - t0, 1)
        res["host"] = os.uname().nodename
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(res))
        tmp.rename(f)
        print(time.strftime("%T"), r["name"], {s: res.get(s, {}).get("ok") for s in STAGES}, res["wall_s"],
              flush=True)
        _drop_caches()


def _drop_caches() -> None:
    # per-robot models, spawn probes and planner rollouts pile up over hundreds of robots (2.3 GB a worker after 150)
    import gc
    from spec2mpc.robots.v2 import registry as reg
    from spec2mpc.tasks import scenes
    from spec2mpc.oracle import batch
    reg._nominal_model.cache_clear()
    scenes._PROBES.clear()
    batch._ROLL_CACHE.clear()
    import jax
    jax.clear_caches()  # eval_plan's mjx_supported traces one MJX step per robot model
    gc.collect()


def cmd_assign(a) -> None:
    from spec2mpc.taskgen import registry as treg
    rows = read_jsonl(MANIFEST)
    register_robots(rows)
    treg.register_all()
    out_dir = OPS / "checks"
    out_dir.mkdir(parents=True, exist_ok=True)
    fun = OPS / "funnel"
    mine = _shard([r for r in rows if (fun / f"{r['name']}.json").exists()
                   and passed(json.loads((fun / f"{r['name']}.json").read_text()), a.behavior)], a.shard)
    for r in mine:
        f = out_dir / f"{r['name']}.json"
        done = json.loads(f.read_text()) if f.exists() else {}
        rob = robot(r["name"], 0)
        grip = bool(r["gen"].get("gripper", True))
        for goal in task_types(r["family"]):
            if goal in done:
                continue
            if r["family"] == "arm" and not grip and needs_gripper(goal):
                done[goal] = {"ok": False, "skip": "needs gripper"}
                continue
            res = {"ok": False, "errors": []}
            for sd in (2000, 2001):
                errs = check_assignment(rob, goal, sd)
                if not errs:
                    res = {"ok": True, "seed": sd}
                    break
                res["errors"].append(errs[:3])
            done[goal] = res
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(done))
            tmp.rename(f)
        print(time.strftime("%T"), r["name"], sum(v["ok"] for v in done.values()), "/", len(done), flush=True)


def cmd_merge(a) -> None:
    """Funnel results into the manifest, then balanced assignments: each robot gets min(k_max, passing types)
    (k_max + 2 for arms), least-assigned types first."""
    rows = read_jsonl(MANIFEST)
    fun, chk = OPS / "funnel", OPS / "checks"
    for r in rows:
        f = fun / f"{r['name']}.json"
        r["funnel"] = json.loads(f.read_text()) if f.exists() else {}
        c = chk / f"{r['name']}.json"
        r["checks"] = {g: v["ok"] for g, v in json.loads(c.read_text()).items()} if c.exists() else {}
        r["valid"] = bool(passed(r["funnel"], a.behavior) and sum(r["checks"].values()) >= 3)
    write_jsonl(MANIFEST, rows)
    count: dict[str, int] = {}
    assign = []
    rng = np.random.default_rng(0)
    for r in sorted([r for r in rows if r["valid"]], key=lambda r: rng.random()):
        ok = [g for g, v in r["checks"].items() if v]
        ok.sort(key=lambda g: (count.get(g, 0), g))
        pick = ok[:a.k_max + (2 if r["family"] == "arm" else 0)]  # arms have about twice the eligible types
        for g in pick:
            count[g] = count.get(g, 0) + 1
        assign.append({"robot": r["name"], "family": r["family"], "types": sorted(pick),
                       "eligible": sorted(ok)})
    write_jsonl(ASSIGN, assign)
    print(f"valid robots {sum(r['valid'] for r in rows)} / {len(rows)}; assignments {sum(len(x['types']) for x in assign)}")
    for g, n in sorted(count.items(), key=lambda x: x[1]):
        print(f"  {g}: {n}")


REGISTRY_REF = {"arm": "panda", "mobile_base": "diffdrive", "rover2d": "rover2d", "kart": "kart", "quadrotor": "skydio_x2"}


def audit_jobs(k: int = 4, seed: int = 0) -> list[tuple[str, str, str]]:
    """(family, robot, type) rollout audit sample: k assigned robots per task type, plus the registry reference
    member of the family (REGISTRY_REF) on the same type."""
    rng = np.random.default_rng(seed)
    asg = read_jsonl(ASSIGN)
    by: dict[str, list] = {}
    for a in asg:
        for t in a["types"]:
            by.setdefault(t, []).append(a)
    jobs = []
    for t in sorted(by):
        xs = by[t]
        for i in rng.choice(len(xs), min(k, len(xs)), replace=False):
            jobs.append((xs[i]["family"], xs[i]["robot"], t))
        fam = xs[0]["family"]
        jobs.append((fam, REGISTRY_REF[fam], t))
    return jobs


def cmd_audit(a) -> None:
    from spec2mpc.robots.v2 import registry as reg
    from spec2mpc.taskgen import registry as treg
    register_robots(read_jsonl(MANIFEST))
    treg.register_all()
    out_dir = OPS / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    for fam, name, t in _shard(audit_jobs(a.k), a.shard):
        f = out_dir / f"{name}__{t}.json"
        if f.exists():
            continue
        rob = reg.load_robot(fam, name, 0)
        res = default_behavior(rob, n_programs=a.n_programs, goal=t)
        res.update(robot=name, family=fam, type=t, generated=name.startswith(PREFIX + "_"))
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(res))
        tmp.rename(f)
        print(time.strftime("%T"), name, t, res["ok"], res["wall_s"], flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--n", required=True, help="family=count,...")
    g.add_argument("--seed", type=int, default=0)
    v = sub.add_parser("validate")
    v.add_argument("--shard", default="0/1")
    v.add_argument("--family", default="")
    v.add_argument("--behavior", action="store_true")
    v.add_argument("--reverse", action="store_true")
    s = sub.add_parser("assign")
    s.add_argument("--shard", default="0/1")
    s.add_argument("--behavior", action="store_true")
    mg = sub.add_parser("merge")
    mg.add_argument("--behavior", action="store_true")
    mg.add_argument("--k-max", type=int, default=6)
    au = sub.add_parser("audit")
    au.add_argument("--shard", default="0/1")
    au.add_argument("--k", type=int, default=4)
    au.add_argument("--n-programs", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "audit":
        cmd_audit(a)
    elif a.cmd == "gen":
        new = generate({k: int(v) for k, v in (x.split("=") for x in a.n.split(","))}, a.seed)
        print(f"generated {len(new)}")
    elif a.cmd == "validate":
        cmd_validate(a)
    elif a.cmd == "assign":
        cmd_assign(a)
    else:
        cmd_merge(a)


if __name__ == "__main__":
    main()
