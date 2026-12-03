"""CLI smoke tests that do not require network access."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from training_load_dashboard import __version__
from training_load_dashboard.cli import main
from training_load_dashboard.synthetic import DATA_SOURCE, WEEKLY_SRPE_TARGETS, demo_bundle


FIGURES = [
    "daily_load.png",
    "acute_chronic.png",
    "acwr.png",
    "monotony_strain.png",
    "banister_ff.png",
    "recovery.png",
]


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_demo_writes_figures_and_report(tmp_path, capsys):
    figures = tmp_path / "figures"
    results = tmp_path / "results"
    code = main(["demo", "--figure-dir", str(figures), "--output-dir", str(results)])
    assert code == 0
    out = capsys.readouterr().out
    assert "synthetic" in out.lower() or "Synthetic" in out
    assert "not a recording" in out.lower()
    assert (results / "dashboard.html").is_file()
    assert (results / "summary.md").is_file()
    assert (results / "daily_metrics.csv").is_file()
    html = (results / "dashboard.html").read_text(encoding="utf-8")
    assert "synthetic" in html.lower()
    assert "not recordings from a real athlete" in html.lower()
    for name in FIGURES:
        assert (figures / name).is_file()
        assert (figures / name).stat().st_size > 1000


def test_demo_weekly_totals_match_planned_targets():
    bundle = demo_bundle()
    weekly = (
        bundle.sessions.groupby(bundle.sessions["date"].dt.to_period("W-SUN"))["srpe"]
        .sum()
        .to_numpy()
    )
    # Scaling is on duration; rounding leaves totals within a few AU of the plan.
    assert len(weekly) == len(WEEKLY_SRPE_TARGETS)
    np_abs = [abs(got - want) for got, want in zip(weekly, WEEKLY_SRPE_TARGETS)]
    assert max(np_abs) < 8.0
    assert bundle.sessions["data_source"].eq(DATA_SOURCE).all()
    assert bundle.daily["data_source"].eq(DATA_SOURCE).all()
    assert bundle.profile.loc[0, "data_source"] == DATA_SOURCE


def test_compute_path_roundtrip(tmp_path, capsys):
    bundle = demo_bundle()
    sessions = tmp_path / "sessions.csv"
    daily = tmp_path / "daily.csv"
    profile = tmp_path / "profile.csv"
    bundle.sessions.to_csv(sessions, index=False)
    bundle.daily.to_csv(daily, index=False)
    bundle.profile.to_csv(profile, index=False)
    figures = tmp_path / "fig"
    results = tmp_path / "out"
    code = main(
        [
            "compute",
            "--sessions",
            str(sessions),
            "--daily",
            str(daily),
            "--profile",
            str(profile),
            "--figure-dir",
            str(figures),
            "--output-dir",
            str(results),
        ]
    )
    assert code == 0
    assert (results / "dashboard.html").is_file()
    daily_out = pd.read_csv(results / "daily_metrics.csv")
    assert "coupled_acwr" in daily_out.columns
    assert "status_srpe" in daily_out.columns


def test_compute_srpe_only_diary(tmp_path):
    bundle = demo_bundle()
    sessions = bundle.sessions[["date", "duration_min", "rpe"]].copy()
    daily = bundle.daily[["date"]].copy()
    profile = bundle.profile[["sex", "hr_rest", "hr_max"]].copy()
    sess_path = tmp_path / "sessions.csv"
    day_path = tmp_path / "daily.csv"
    prof_path = tmp_path / "profile.csv"
    sessions.to_csv(sess_path, index=False)
    daily.to_csv(day_path, index=False)
    profile.to_csv(prof_path, index=False)
    code = main(
        [
            "compute",
            "--sessions",
            str(sess_path),
            "--daily",
            str(day_path),
            "--profile",
            str(prof_path),
            "--figure-dir",
            str(tmp_path / "fig"),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert code == 0
    out = pd.read_csv(tmp_path / "out" / "daily_metrics.csv")
    # Recomputed from raw RPE × duration, so it can differ from the
    # pre-rounded sRPE column stored in the bundled diary by < 1 AU.
    assert out["srpe"].sum() == pytest.approx(35101.0, abs=1.0)
    assert out["edwards_trimp"].isna().all()
    assert out["banister_trimp"].isna().all()


def test_demo_headline_numbers_match_readme(tmp_path, capsys):
    code = main(["demo", "--figure-dir", str(tmp_path / "fig"), "--output-dir", str(tmp_path / "out")])
    assert code == 0
    out = capsys.readouterr().out
    assert "112 days, 88 sessions, 24 rest days" in out
    assert "Total sRPE=35101.0 AU" in out
    assert "Edwards TRIMP=14585.7" in out
    assert "Banister TRIMP=11296.3" in out
    assert "Mean weekly sRPE=2193.8 AU" in out
    assert "Peak coupled ACWR=1.307 on 2026-04-16" in out
    assert "peak EWMA ratio=1.489 on 2026-01-17" in out
    assert "after 28 days: 1.349 on 2026-02-07" in out
    assert "Peak monotony=1.251 (week 2026-03-16)" in out
    assert "peak strain=4002.3 (week 2026-03-16)" in out
    assert "min=-2115.2 on 2026-01-24" in out
    assert "max=3887.2 on 2026-04-26" in out
    assert "peak fitness=15244.7 on 2026-04-18" in out
