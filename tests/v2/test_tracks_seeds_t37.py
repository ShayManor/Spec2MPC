"""T37b: a tracks kart seed slows down once into the finish. The T37 seeds (brake on a timer 10 m out, re-accelerate,
brake again) hit walls at the finish; these cruise at a cap until the braking distance from the route end, then follow
the route at two falling reference speeds with torque limited (no speed limit: a kart over a limit only coasts) and
stop."""
from __future__ import annotations

import pytest

from spec2mpc.mpc.sampling.adapter import physical_limits
from spec2mpc.oracle import seeds
from spec2mpc.oracle.search import ground_truth_scene
from spec2mpc.tasks.sources import tracks

requires_tracks = pytest.mark.skipif(not tracks.available(), reason="track assets absent")


@requires_tracks
def test_tracks_kart_seeds_slow_down_once_into_the_finish():
    card = next(c for c in tracks.cards(6, 0) if c.public.family == "kart")
    lib = seeds.library(card.public.goal, card, ground_truth_scene(card))
    v_max = physical_limits(card.public.robot)["base_speed_mps"]
    n = 2 * len(seeds.KART_TRACK_CAPS)
    # the slow seeds (cruise capped under KART_TRACK_CAPS, then a crawl) follow, for accel/jerk cards
    assert len(lib) > n and all(min(t.params["value"] for t in p.stages[0].terms if t.type == "limit"
                                    and t.args == ["speed"]) < min(seeds.KART_TRACK_CAPS) for p in lib[n:])
    lib = lib[:n]
    for p in lib:
        cruise, slow, slower, hold = p.stages
        cap = [t.params["value"] for t in cruise.terms if t.type == "limit" and t.args == ["speed"]]
        assert cap and cap[0] in seeds.KART_TRACK_CAPS and cruise.until.type == "path_progress"
        assert 0.0 < cruise.until.params["s_frac"] < 1.0
        # one slow-down: no speed limit and no timed brake, falling reference speeds and limited torque to the finish
        assert not any(t.type == "limit" and t.args == ["speed"] for st in (slow, slower, hold) for t in st.terms)
        v_ref = [next(t for t in st.terms if t.type == "follow_path").params["v_ref_frac"] * v_max
                 for st in (slow, slower)]
        assert v_ref == pytest.approx(list(seeds.KART_TRACK_V)) and v_ref[0] > v_ref[1]
        assert all(("limit", ["effort"], seeds.KART_TRACK_EFFORT) in [(t.type, t.args, t.params.get("value"))
                                                                       for t in st.terms] for st in (slow, slower, hold))
        assert slow.until.type == slower.until.type == "dist_below" and slower.until.args[1] == "finish"
        assert hold.terms[0].type == "velocity_to" and hold.until.type == "timeout"
        assert all(any(t.type == "clearance" for t in st.terms) for st in p.stages)
    # the faster cap starts its slow-down earlier
    s = {p.stages[0].terms[1].params["value"]: p.stages[0].until.params["s_frac"] for p in lib}
    assert s[max(s)] < s[min(s)]
