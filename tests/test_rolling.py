"""Unit tests for acute/chronic ratios, EWMA, and Foster monotony."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from training_load_dashboard.rolling import (
    calendar_daily_load,
    coupled_acwr,
    ewma_acwr,
    ewma_lambda,
    ewma_load,
    foster_monotony_strain,
    uncoupled_acwr,
)


def test_ewma_lambda_williams():
    assert ewma_lambda(7) == pytest.approx(2.0 / 8.0)
    assert ewma_lambda(28) == pytest.approx(2.0 / 29.0)


def test_ewma_recurrence_on_a_short_series():
    load = np.array([100.0, 0.0, 50.0])
    lam = 2.0 / 8.0
    got = ewma_load(load, 7).to_numpy()
    expect = np.empty(3)
    expect[0] = 100.0
    expect[1] = lam * 0.0 + (1 - lam) * expect[0]
    expect[2] = lam * 50.0 + (1 - lam) * expect[1]
    np.testing.assert_allclose(got, expect)


def test_coupled_acwr_is_7day_mean_over_28day_mean():
    # 35 days: 10 days of 0, then 25 days of 100.
    load = np.array([0.0] * 10 + [100.0] * 25)
    result = coupled_acwr(load)
    # First 27 days: chronic not yet defined.
    assert result.ratio.isna().iloc[:27].all()
    # Day index 27 (28th day): acute = mean of last 7 (=100), chronic = mean of 18 zeros? Wait
    # days 0-9 are 0, days 10-27 are 100 (18 days of 100). 28 days: 10 zeros + 18 hundreds.
    chronic_28 = (10 * 0 + 18 * 100) / 28
    assert result.chronic.iloc[27] == pytest.approx(chronic_28)
    assert result.acute.iloc[27] == pytest.approx(100.0)
    assert result.ratio.iloc[27] == pytest.approx(100.0 / chronic_28)


def test_uncoupled_acwr_does_not_overlap_windows():
    load = pd.Series(np.arange(1, 50, dtype=float))
    uncoupled = uncoupled_acwr(load)
    # On day index 34 (35th day, 0-based 34): acute = mean(days 28..34),
    # chronic = mean(days 0..27).
    t = 34
    acute = load.iloc[t - 6 : t + 1].mean()
    chronic = load.iloc[t - 6 - 28 : t - 6].mean()
    assert uncoupled.acute.iloc[t] == pytest.approx(acute)
    assert uncoupled.chronic.iloc[t] == pytest.approx(chronic)
    assert uncoupled.ratio.iloc[t] == pytest.approx(acute / chronic)
    # Ratio should not be defined before 7+28 days of history (index 34).
    assert uncoupled.ratio.isna().iloc[:34].all()


def test_ewma_acwr_ratio_of_two_ewmas():
    load = np.linspace(10, 40, 20)
    result = ewma_acwr(load)
    acute = ewma_load(load, 7)
    chronic = ewma_load(load, 28)
    np.testing.assert_allclose(result.ratio.to_numpy(), (acute / chronic).to_numpy())


def test_foster_monotony_strain_known_week():
    # Example from the module docs: one 7-day week.
    loads = [100, 200, 0, 250, 150, 300, 0]
    idx = pd.date_range("2026-01-05", periods=7, freq="D")  # Monday start
    series = pd.Series(loads, index=idx)
    frame = foster_monotony_strain(series)
    assert len(frame) == 1
    mean = float(np.mean(loads))
    std = float(np.std(loads, ddof=1))
    weekly = float(np.sum(loads))
    assert frame.loc[0, "weekly_load"] == pytest.approx(weekly)
    assert frame.loc[0, "monotony"] == pytest.approx(mean / std)
    assert frame.loc[0, "strain"] == pytest.approx((mean / std) * weekly)
    assert str(frame.loc[0, "week_start"].date()) == "2026-01-05"


def test_foster_monotony_undefined_when_sd_is_zero():
    idx = pd.date_range("2026-01-05", periods=7, freq="D")
    series = pd.Series([100.0] * 7, index=idx)
    frame = foster_monotony_strain(series)
    assert np.isnan(frame.loc[0, "monotony"])
    assert np.isnan(frame.loc[0, "strain"])


def test_calendar_daily_load_fills_rest_days():
    sessions = pd.DataFrame(
        {
            "date": ["2026-01-05", "2026-01-05", "2026-01-07"],
            "srpe": [100.0, 50.0, 80.0],
        }
    )
    daily = calendar_daily_load(sessions, value_col="srpe")
    assert list(daily.index.strftime("%Y-%m-%d")) == [
        "2026-01-05",
        "2026-01-06",
        "2026-01-07",
    ]
    assert daily.iloc[0] == 150.0
    assert daily.iloc[1] == 0.0
    assert daily.iloc[2] == 80.0
