"""T51c: the plant replays recorded CommonRoad traffic. Moving road users follow their recorded tracks over episode
time (held before the first and after the last state), perception sees them latency_s late, a contact with one counts,
and degenerate problems (start inside the goal, goal occupied at the horizon) make no card."""
from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from spec2mpc.core import Scene, load_json
from spec2mpc.mpc.sampling.env import REPLAY_SOURCES, MjSimEnv
from spec2mpc.tasks.sources import commonroad

WORLD = ('<mujoco model="replay"><worldbody><body name="floor"><geom name="floor_g0" type="plane" size="100 100 0.1"/>'
         '</body><body name="car_1" mocap="true" pos="20 0 0.75"><geom type="box" size="2 1 0.75"/></body>'
         '<body name="car_2" mocap="true" pos="-30 30 0.75"><geom type="box" size="2 1 0.75"/></body>'
         '</worldbody></mujoco>')
DT = 0.02
# car_1 drives from x = 20 to x = 4 over 2 s turning a quarter turn, then into the kart at the origin; car_2 stays put
TRACK = np.array([[0.0, 20.0, 0.0, 0.0], [1.0, 12.0, 0.0, np.pi / 4], [2.0, 4.0, 0.0, np.pi / 2],
                  [3.0, 0.0, 0.0, np.pi / 2]])
CARDS = Path(__file__).parents[2] / "data/v2/cards"
requires_commonroad = pytest.mark.skipif(not commonroad.available(), reason="CommonRoad scenarios absent")


def _kart(latency: float = 0.0):
    from spec2mpc.robots.v2 import load_robot
    try:
        rb = load_robot("kart", "kart", 0)
    except Exception as e:  # registry model missing on this machine
        pytest.skip(f"kart unavailable: {e}")
    prof = {**rb.perception, "latency_s": latency, "p_miss": 0.0, "range_m": 100.0, "fov_rad": 2 * np.pi,
            "loc_noise_std_m": 0.0, "loc_bias_m": 0.0}
    return dataclasses.replace(rb, perception=prof)


def _env(latency: float = 0.0, traffic: dict | None = None) -> MjSimEnv:
    env = MjSimEnv(_kart(latency))
    env.mpc = SimpleNamespace(dt=DT)  # only the control period is needed, not a planner
    env.reset_world(WORLD, Scene([], None, 0.0), 0, traffic={"car_1": TRACK} if traffic is None else traffic)
    return env


def _run(env: MjSimEnv, t: float) -> None:
    u = np.zeros(len(env.map.act))
    while env.d.time < t - 1e-9:
        env._apply(u)


def test_replayed_car_follows_its_track_and_holds_its_last_state():
    env = _env()
    assert np.allclose(env.d.mocap_pos[0], [20.0, 0.0, 0.75])
    _run(env, 0.5)
    assert env.d.mocap_pos[0][:2] == pytest.approx([20.0 - 8.0 * env.d.time, 0.0], abs=1e-9)
    yaw = 2 * np.arctan2(env.d.mocap_quat[0][3], env.d.mocap_quat[0][0])
    assert yaw == pytest.approx(np.pi / 4 * env.d.time, abs=1e-9)
    assert np.allclose(env.d.mocap_pos[1], [-30.0, 30.0, 0.75])  # not replayed: frozen at the xml pose
    env2 = _env(traffic={})  # no traffic given: every mocap body stays at its xml pose
    _run(env2, 0.5)
    assert np.allclose(env2.d.mocap_pos[0], [20.0, 0.0, 0.75])


def test_replay_holds_the_last_state_after_the_recording():
    env = _env(traffic={"car_1": TRACK[:2]})  # recording ends at t = 1 s, x = 12
    _run(env, 1.5)
    assert env.d.mocap_pos[0][:2] == pytest.approx([12.0, 0.0], abs=1e-9)


def test_perception_sees_the_moving_car_latency_late():
    lat = 0.1
    env = _env(latency=lat)
    _run(env, 0.6)
    seen = env.observe().get("car_1").pose[0]
    # the perceived car is where the recording put it latency_s ago, up to one substep of the history
    assert 20.0 - 8.0 * (env.d.time - lat) - 1e-6 <= seen <= 20.0 - 8.0 * (env.d.time - lat - env.m.opt.timestep) + 1e-6
    assert seen > env.d.mocap_pos[0][0] + 8.0 * (lat - env.m.opt.timestep) - 1e-6


def test_replay_is_deterministic():
    a, b = _env(), _env()
    _run(a, 0.7)
    _run(b, 0.7)
    assert np.array_equal(a.d.mocap_pos, b.d.mocap_pos) and np.array_equal(a.d.mocap_quat, b.d.mocap_quat)
    assert np.array_equal(a.d.qpos, b.d.qpos)


def test_a_car_driving_into_the_kart_is_logged_as_a_contact_and_moves_in_the_trace():
    env = _env()
    env._ids, env._body = ["car_1"], {"car_1": env.m.body("car_1").id}
    log = env._log_init()
    u = np.zeros(len(env.map.act))
    while env.d.time < 3.5 - 1e-9:
        env._apply(u)
        env._log(log)
    hits = [c for cs in log["contacts"] for c in cs if "car_1" in c[:2] and any(str(x).startswith("robot:") for x in c[:2])]
    assert hits, "the replayed car touched the kart without a logged contact"
    xs = np.array([p[0] for p in log["pose"]["car_1"]])
    assert xs[0] > 19.0 and xs[-1] == pytest.approx(0.0, abs=1e-6)


def test_unknown_replayed_entity_is_an_error():
    with pytest.raises(KeyError):
        _env(traffic={"car_9": TRACK})


@requires_commonroad
def test_commonroad_is_replayed_and_its_traffic_moves():
    assert "commonroad" in REPLAY_SOURCES
    f = CARDS / "train/commonroad__ZAM_Over-1_1:1__835202397.json"
    if not f.exists():
        pytest.skip("ZAM_Over-1_1 card absent")
    from spec2mpc.oracle.search import localize_card
    pub = localize_card(load_json(f)).public
    env = MjSimEnv(pub.robot)
    tr = env.traffic_of(pub)
    assert tr == {} or all(a.shape[1] == 4 for a in tr.values())
    moving = [k for k, a in tr.items() if np.ptp(a[:, 1:3], axis=0).max() > 1.0]
    some = next((CARDS / sp for sp in ("train", "val")), None)
    if not moving:  # Over-1_1 has a parked car only: any CR card with a moving road user
        for g in sorted(some.glob("commonroad__*.json")):
            pub = localize_card(load_json(g)).public
            tr = env.traffic_of(pub)
            moving = [k for k, a in tr.items() if np.ptp(a[:, 1:3], axis=0).max() > 1.0]
            if moving:
                break
    assert moving
    env.mpc = SimpleNamespace(dt=DT)
    xml, gt = env.world_of(pub)
    env.reset_world(xml, gt, 0, traffic=tr)
    k = moving[0]
    b = env.m.body(k).id
    p0 = env.d.xpos[b].copy()
    a = tr[k]
    _run(env, min(2.0, float(a[-1, 0])))
    mid = int(env.m.body_mocapid[b])
    want = [np.interp(env.d.time, a[:, 0], a[:, 1]), np.interp(env.d.time, a[:, 0], a[:, 2])]
    assert env.d.mocap_pos[mid][:2] == pytest.approx(want, abs=1e-6)
    assert np.allclose(p0[:2], a[0, 1:3], atol=1e-6)


def test_non_replay_sources_keep_traffic_frozen():
    env = MjSimEnv(_kart())
    assert env.traffic_of(SimpleNamespace(task_id="highway/merge-v0/3")) == {}
    assert env.traffic_of(SimpleNamespace(task_id="generated_task")) == {}


@requires_commonroad
def test_degenerate_problems_make_no_card():
    ok, _ = commonroad.tasks()
    deg = {k: commonroad.degenerate(pr) for k, pr in ok.items()}
    assert deg["ZAM_Zip-1_6_T-1:35"] == "start_in_goal"
    # Lanker-1_3: the car parked in the goal at t = 0 drives off in the recording, so the replayed goal is free;
    # frozen at its t = 0 pose it fills the goal
    lk = ok["USA_Lanker-1_3_T-1:1590"]
    assert deg["USA_Lanker-1_3_T-1:1590"] is None
    frozen = dict(lk, obstacles=[dict(o, traj=o["traj"][:1]) for o in lk["obstacles"]])
    assert commonroad.degenerate(frozen) == "goal_occupied"
    tids = {c.public.task_id.split("/")[1] for c in commonroad.cards(len(ok), 0)}
    assert not tids & {k for k, v in deg.items() if v}


@requires_commonroad
def test_dropping_degenerate_problems_keeps_every_other_card():
    # the drop happens after the card's rng draws (as START_OVERLAP), so no other card changes id or robot
    ok, _ = commonroad.tasks()
    names = sorted(ok)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(names))
    kept = {c.public.task_id: c for c in commonroad.cards(len(names), 0)}
    for j in range(len(names)):
        task = names[int(order[j])]
        sseed = int(rng.integers(0, 2**31 - 1))
        rng.integers(len(commonroad.STYLES))  # N.pick draws one style
        if task in commonroad.START_OVERLAP or commonroad.degenerate(ok[task]):
            continue
        assert f"commonroad/{task}/{sseed}" in kept
