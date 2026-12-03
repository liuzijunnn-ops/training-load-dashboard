"""Properties of the bundled synthetic diary."""

from __future__ import annotations

import pytest

from training_load_dashboard.pipeline import analyse
from training_load_dashboard.session_load import edwards_trimp, srpe
from training_load_dashboard.synthetic import DEMO_END, DEMO_START, DEMO_WEEKS, demo_bundle


def test_diary_covers_sixteen_weeks_and_is_deterministic():
    a = demo_bundle()
    b = demo_bundle()
    assert a.sessions.equals(b.sessions)
    assert a.daily.equals(b.daily)
    start = a.sessions["date"].min()
    assert start == DEMO_START
    assert a.daily["date"].min() == DEMO_START
    assert a.daily["date"].max() == DEMO_END
    assert len(a.daily) == DEMO_WEEKS * 7


def test_session_loads_match_formulas():
    sessions = demo_bundle().sessions
    for row in sessions.itertuples():
        assert srpe(row.rpe, row.duration_min) == pytest.approx(row.srpe, abs=0.1)
        zones = [row.z1_min, row.z2_min, row.z3_min, row.z4_min, row.z5_min]
        assert edwards_trimp(zones) == pytest.approx(row.edwards_trimp, abs=0.15)


def test_analysis_summary_keys_are_finite():
    bundle = demo_bundle()
    analysis = analyse(bundle.sessions, bundle.daily, bundle.profile)
    s = analysis.summary
    assert s["n_weeks"] == 16
    assert s["n_sessions"] == len(bundle.sessions)
    assert s["total_srpe"] > 0
    assert s["peak_coupled_acwr"] > 0
    assert s["peak_ewma_acwr"] > 0
    assert s["peak_monotony"] > 0
