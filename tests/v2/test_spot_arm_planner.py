import numpy as np
import pytest

pytest.importorskip("jax")
from spec2mpc.core import Entity, Program, Scene, Stage, Term  # noqa: E402
from spec2mpc.deploy.spot.execute import with_frames  # noqa: E402
from spec2mpc.deploy.spot.interface import HAND_HOME, HAND_MAT, SpotCommand, SpotState, rot_z, spot_arm_spec  # noqa: E402
from spec2mpc.deploy.spot.planner import SpotArmMPC, exempt_ids  # noqa: E402


class Ideal:
    # the planner's own kinematics without lag: commands are tracked exactly
    def __init__(self, scene: Scene, base=(0.0, 0.0, 0.46, 0.0)):
        self.sc, self.b, self.h, self.t, self.v = scene, np.array(base, float), HAND_HOME.copy(), 0.0, np.zeros(3)

    def state(self) -> SpotState:
        R = rot_z(self.b[3])
        return SpotState(self.t, self.b.copy(), self.v.copy(), np.r_[self.b[:2], 0.0] + R @ self.h, R @ HAND_MAT, 1.0,
                         0.0, False)

    def scene(self) -> Scene:
        return self.sc

    def command(self, c: SpotCommand, dt: float) -> None:
        self.b[:2] += dt * (rot_z(self.b[3])[:2, :2] @ c.base_vel[:2])
        self.b[3] += dt * c.base_vel[2]
        self.h += dt * np.asarray(c.hand_vel)
        self.v, self.t = np.asarray(c.base_vel).copy(), self.t + dt


def ent(id, kind, xyz, ext=None):
    return Entity(id, id, kind, np.array([*xyz, 1.0, 0, 0, 0]), None if ext is None else np.array(ext), None, None)


def scene(x=3.0, z=0.7):
    return Scene([ent("table_2", "fixture", (x + 0.15, 0, z / 2), (0.35, 0.6, z / 2)),
                  ent("cup", "object", (x, 0, z + 0.07), (0.03, 0.03, 0.07))], None, 0.0)


def prog(terms, until=Term("timeout", [], {"t_s": 60.0})):
    return Program([Stage(terms, until)])


REACH = [Term("pose_to", ["ee", "cup"], {"z_offset_m": 0.14, "w_pos": 2.0})]


def drive(body, program, steps, seed=0):
    mpc, cmds, states = SpotArmMPC(spot_arm_spec(), seed=seed), [], []
    mpc.set_program(program, with_frames(body.scene(), body.state()))
    for _ in range(steps):
        st = body.state()
        c = mpc.step(st, with_frames(body.scene(), st))
        body.command(c, mpc.dt)
        cmds.append(c), states.append(st)
    return mpc, cmds, states


def test_far_target_moves_the_body_and_reaches_it():
    b = Ideal(scene())
    _, cmds, states = drive(b, prog(REACH), 150)
    assert max(c.base_vel[0] for c in cmds[:10]) > 0.1
    assert np.linalg.norm(b.state().hand_pos - [3.0, 0, 0.91]) < 0.02
    edge = 3.0 + 0.15 - 0.35
    assert max(s.base[0] for s in states) + 0.55 <= edge - 0.1 + 1e-3  # 0.1 m floor between body and table


def test_target_in_reach_is_met_by_the_hand():
    b = Ideal(scene(x=0.95))
    b.sc = Scene([b.sc.entities[1]], None, 0.0)
    _, cmds, _ = drive(b, prog(REACH), 60)
    assert np.linalg.norm(b.state().hand_pos - [0.95, 0, 0.91]) < 0.02
    assert max(np.linalg.norm(c.base_vel[:2]) for c in cmds[-10:]) < 0.05


def test_target_behind_turns_the_body():
    b = Ideal(scene(), base=(0, 0, 0.46, np.pi))
    drive(b, prog(REACH), 250)
    assert np.linalg.norm(b.state().hand_pos - [3.0, 0, 0.91]) < 0.02


def test_speed_floor_caps_the_program():
    _, cmds, _ = drive(Ideal(scene()), prog(REACH + [Term("limit", ["speed"], {"value": 1.0})]), 40)
    assert max(np.hypot(*c.base_vel[:2]) for c in cmds) <= 0.5 + 1e-6


def test_clearance_request_below_the_floor_is_raised():
    mpc, _, _ = drive(Ideal(scene()), prog(REACH + [Term("clearance", ["robot", "scene"], {"margin_m": 0.02})]), 1)
    assert mpc.info["floor_clips"] == 1


def test_exemption_covers_only_the_handled_object_and_its_table():
    sc = Scene([*scene().entities, ent("table_1", "fixture", (-1.2, 0, 0.35), (0.35, 0.6, 0.35)),
                ent("box", "object", (3.0, 0.3, 0.75), (0.03, 0.03, 0.05))], None, 0.0)
    assert exempt_ids(Stage(REACH, Term("timeout", [], {"t_s": 1.0})), sc) == {"cup", "table_2"}
    walk = Stage([Term("pose_to", ["base", "cup"], {})], Term("timeout", [], {"t_s": 1.0}))
    assert exempt_ids(walk, sc) == set()


def test_lost_object_stops():
    b = Ideal(scene())
    mpc = SpotArmMPC(spot_arm_spec())
    mpc.set_program(prog(REACH), with_frames(b.scene(), b.state()))
    mpc.step(b.state(), with_frames(b.scene(), b.state()))
    b.sc = Scene([b.sc.entities[0]], None, 0.0)
    c = mpc.step(b.state(), with_frames(b.scene(), b.state()))
    assert mpc.status == "invalid_reference" and not np.any(c.base_vel) and not np.any(c.hand_vel)
