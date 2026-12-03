"""Unit tests for session-level load formulas."""

from __future__ import annotations

import math

import pytest

from training_load_dashboard.session_load import banister_trimp, edwards_trimp, heart_rate_reserve, srpe


def test_srpe_is_rpe_times_duration():
    assert srpe(7, 60) == 420.0
    assert srpe(0, 45) == 0.0
    assert srpe(10, 90) == 900.0


def test_srpe_rejects_out_of_range_inputs():
    with pytest.raises(ValueError):
        srpe(11, 30)
    with pytest.raises(ValueError):
        srpe(-0.1, 30)
    with pytest.raises(ValueError):
        srpe(5, -1)


def test_edwards_trimp_weighted_minutes():
    # 10*1 + 20*2 + 15*3 + 10*4 + 5*5 = 160
    assert edwards_trimp([10, 20, 15, 10, 5]) == 160.0
    assert edwards_trimp({1: 10, 2: 20, 3: 15, 4: 10, 5: 5}) == 160.0
    assert edwards_trimp({5: 8}) == 40.0


def test_edwards_rejects_bad_input():
    with pytest.raises(ValueError):
        edwards_trimp([1, 2, 3])
    with pytest.raises(ValueError):
        edwards_trimp([-1, 0, 0, 0, 0])
    with pytest.raises(ValueError):
        edwards_trimp({6: 10})


def test_banister_trimp_male_known_values():
    # ΔHR = (150-50)/(190-50) = 100/140
    # TRIMP = 60 * ΔHR * 0.64 * exp(1.92 * ΔHR)
    delta = 100.0 / 140.0
    expected = 60.0 * delta * 0.64 * math.exp(1.92 * delta)
    assert banister_trimp(60, 150, 50, 190, sex="male") == pytest.approx(expected, rel=1e-12)
    assert expected == pytest.approx(108.099, abs=0.01)


def test_banister_trimp_female_uses_different_constants():
    male = banister_trimp(45, 160, 55, 185, sex="male")
    female = banister_trimp(45, 160, 55, 185, sex="female")
    delta = (160 - 55) / (185 - 55)
    expected = 45.0 * delta * 0.86 * math.exp(1.67 * delta)
    assert female == pytest.approx(expected, rel=1e-12)
    assert female != pytest.approx(male)


def test_heart_rate_reserve_clipped_and_validated():
    assert heart_rate_reserve(50, 50, 190) == 0.0
    assert heart_rate_reserve(40, 50, 190) == 0.0
    assert heart_rate_reserve(190, 50, 190) == 1.0
    assert heart_rate_reserve(200, 50, 190) == 1.0
    with pytest.raises(ValueError):
        heart_rate_reserve(140, 190, 190)
