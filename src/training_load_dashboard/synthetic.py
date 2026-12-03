"""Deterministic synthetic training diary used by the demo and tests.

The athlete, sessions, and recovery series are invented. They are not
recordings from a real person and must not be presented as such.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from training_load_dashboard.session_load import banister_trimp, edwards_trimp, srpe

DATA_SOURCE = "synthetic-demo"
ATHLETE_ID = "SYNTH-01"
# Monday 5 January 2026 through Sunday 26 April 2026: 16 calendar weeks.
DEMO_START = pd.Timestamp("2026-01-05")
DEMO_WEEKS = 16
DEMO_END = DEMO_START + pd.Timedelta(days=DEMO_WEEKS * 7 - 1)
SYNTHETIC_SEED = 2026

# Planned weekly sRPE targets (AU) for four 3+1 mesocycles (build, build, build, deload).
WEEKLY_SRPE_TARGETS: tuple[int, ...] = (
    1500,
    1800,
    2100,
    1200,
    2000,
    2300,
    2600,
    1400,
    2400,
    2800,
    3200,
    1600,
    2600,
    3000,
    3400,
    1200,
)


@dataclass(frozen=True)
class DemoBundle:
    """Synthetic athlete profile, session diary, and daily recovery series."""

    profile: pd.DataFrame
    sessions: pd.DataFrame
    daily: pd.DataFrame


def demo_bundle(seed: int = SYNTHETIC_SEED) -> DemoBundle:
    """Build the bundled 16-week demonstration diary (deterministic)."""
    profile = athlete_profile()
    sessions = session_diary(profile, seed=seed)
    daily = recovery_diary(sessions, profile, seed=seed)
    return DemoBundle(profile=profile, sessions=sessions, daily=daily)


def athlete_profile() -> pd.DataFrame:
    """Fictional endurance-athlete profile used only to compute TRIMP."""
    return pd.DataFrame(
        [
            {
                "athlete_id": ATHLETE_ID,
                "sex": "male",
                "age_yr": 28,
                "hr_rest": 52,
                "hr_max": 188,
                "data_source": DATA_SOURCE,
                "note": "Invented demonstration athlete; not a real person.",
            }
        ]
    )


def session_diary(profile: pd.DataFrame | None = None, *, seed: int = SYNTHETIC_SEED) -> pd.DataFrame:
    """Sixteen weeks of endurance sessions scaled to the weekly sRPE targets."""
    if profile is None:
        profile = athlete_profile()
    row = profile.iloc[0]
    sex = str(row["sex"])
    hr_rest = float(row["hr_rest"])
    hr_max = float(row["hr_max"])
    rng = np.random.default_rng(seed)

    records: list[dict] = []
    session_id = 0
    for week, target in enumerate(WEEKLY_SRPE_TARGETS):
        week_start = DEMO_START + pd.Timedelta(weeks=week)
        is_deload = week in {3, 7, 11, 15}
        templates = _week_templates(is_deload)
        raw_loads = []
        drafted: list[dict] = []
        for offset, kind in templates:
            date = week_start + pd.Timedelta(days=offset)
            sess = _draw_session(kind, rng)
            load = srpe(sess["rpe"], sess["duration_min"])
            raw_loads.append(load)
            drafted.append({"date": date, "kind": kind, **sess})
        scale = target / max(sum(raw_loads), 1.0)
        # Scale duration so the week lands close to the planned sRPE target.
        # Keep RPE and zone fractions; only duration changes.
        for draft, raw in zip(drafted, raw_loads):
            duration = max(20.0, draft["duration_min"] * scale)
            duration = float(np.round(duration, 1))
            rpe = float(draft["rpe"])
            zones = _scale_zones(draft["zones"], duration)
            hr_avg = float(draft["hr_avg"])
            session_id += 1
            records.append(
                {
                    "date": draft["date"],
                    "session_id": f"{ATHLETE_ID}-S{session_id:03d}",
                    "athlete_id": ATHLETE_ID,
                    "session_type": draft["kind"],
                    "duration_min": duration,
                    "rpe": rpe,
                    "hr_avg": hr_avg,
                    "z1_min": zones[0],
                    "z2_min": zones[1],
                    "z3_min": zones[2],
                    "z4_min": zones[3],
                    "z5_min": zones[4],
                    "srpe": float(np.round(srpe(rpe, duration), 1)),
                    "banister_trimp": float(
                        np.round(banister_trimp(duration, hr_avg, hr_rest, hr_max, sex=sex), 1)
                    ),
                    "edwards_trimp": float(np.round(edwards_trimp(zones), 1)),
                    "data_source": DATA_SOURCE,
                }
            )

    sessions = pd.DataFrame.from_records(records)
    sessions["date"] = pd.to_datetime(sessions["date"])
    return sessions.sort_values(["date", "session_id"]).reset_index(drop=True)


def recovery_diary(
    sessions: pd.DataFrame,
    profile: pd.DataFrame | None = None,
    *,
    seed: int = SYNTHETIC_SEED,
) -> pd.DataFrame:
    """Daily recovery covariates, loosely coupled to recent session load.

    The coupling is a demonstration device so the dashboard has co-varying
    series. It is not a physiological model and is not a clinical score.
    """
    if profile is None:
        profile = athlete_profile()
    hr_rest = float(profile.iloc[0]["hr_rest"])
    rng = np.random.default_rng(seed + 1)

    first = DEMO_START.normalize()
    last = DEMO_END.normalize()
    days = pd.date_range(first, last, freq="D")
    daily_srpe = (
        sessions.groupby(sessions["date"].dt.normalize())["srpe"].sum().reindex(days, fill_value=0.0)
    )
    # Recent load residual (7-day mean vs 28-day mean, padded).
    acute = daily_srpe.rolling(7, min_periods=1).mean()
    chronic = daily_srpe.rolling(28, min_periods=7).mean()
    residual = (acute - chronic).fillna(0.0)
    residual = residual / max(float(chronic.median()), 1.0)

    records: list[dict] = []
    # Simple one-state fatigue for recovery covariates, decay ~ 3 days.
    fatigue = 0.0
    for day in days:
        load = float(daily_srpe.loc[day])
        fatigue = 0.65 * fatigue + load / 900.0
        res = float(residual.loc[day])
        rhr = hr_rest + 5.0 * fatigue + 1.2 * res + rng.normal(0.0, 0.7)
        rmssd = 60.0 - 10.0 * fatigue - 4.0 * res + rng.normal(0.0, 2.0)
        sleep_h = 7.5 - 0.45 * fatigue - 0.25 * max(res, 0.0) + rng.normal(0.0, 0.25)
        # Lightly shorter sleep after very long days.
        if load >= 700:
            sleep_h -= 0.30
        wellness = 7.6 - 1.3 * fatigue - 0.6 * res + rng.normal(0.0, 0.30)
        records.append(
            {
                "date": day,
                "athlete_id": ATHLETE_ID,
                "rhr_bpm": float(np.round(np.clip(rhr, 46.0, 70.0), 1)),
                "rmssd_ms": float(np.round(np.clip(rmssd, 28.0, 90.0), 1)),
                "sleep_h": float(np.round(np.clip(sleep_h, 5.8, 9.0), 2)),
                "wellness": float(np.round(np.clip(wellness, 3.0, 10.0), 1)),
                "data_source": DATA_SOURCE,
            }
        )
    return pd.DataFrame.from_records(records)


def _week_templates(is_deload: bool) -> list[tuple[int, str]]:
    """Weekday offset (Mon=0) and session type. Rest days are omitted."""
    if is_deload:
        return [
            (0, "easy"),
            (1, "tempo"),
            (3, "easy"),
            (5, "long"),
        ]
    return [
        (0, "easy"),
        (1, "intervals"),
        (2, "easy"),
        (3, "tempo"),
        (4, "recovery"),
        (5, "long"),
    ]


def _draw_session(kind: str, rng: np.random.Generator) -> dict:
    """Typical endurance-session duration, RPE, HR, and zone mix."""
    if kind == "easy":
        duration = float(rng.uniform(40.0, 55.0))
        rpe = float(rng.uniform(3.0, 4.0))
        hr_avg = float(rng.uniform(128.0, 138.0))
        mix = np.array([0.45, 0.45, 0.10, 0.00, 0.00])
    elif kind == "recovery":
        duration = float(rng.uniform(25.0, 35.0))
        rpe = float(rng.uniform(2.0, 3.0))
        hr_avg = float(rng.uniform(118.0, 128.0))
        mix = np.array([0.75, 0.25, 0.00, 0.00, 0.00])
    elif kind == "tempo":
        duration = float(rng.uniform(50.0, 70.0))
        rpe = float(rng.uniform(5.5, 7.0))
        hr_avg = float(rng.uniform(150.0, 162.0))
        mix = np.array([0.15, 0.20, 0.45, 0.20, 0.00])
    elif kind == "intervals":
        duration = float(rng.uniform(55.0, 75.0))
        rpe = float(rng.uniform(7.0, 8.5))
        hr_avg = float(rng.uniform(158.0, 170.0))
        mix = np.array([0.20, 0.15, 0.20, 0.30, 0.15])
    elif kind == "long":
        duration = float(rng.uniform(90.0, 125.0))
        rpe = float(rng.uniform(5.0, 6.5))
        hr_avg = float(rng.uniform(140.0, 152.0))
        mix = np.array([0.20, 0.45, 0.30, 0.05, 0.00])
    else:
        raise ValueError(f"unknown session type: {kind}")
    # Small mix jitter, then renormalise.
    mix = np.clip(mix + rng.normal(0.0, 0.02, size=5), 0.0, None)
    mix = mix / mix.sum()
    rpe = float(np.round(np.clip(rpe, 0.0, 10.0), 1))
    hr_avg = float(np.round(hr_avg, 0))
    duration = float(np.round(duration, 1))
    return {"duration_min": duration, "rpe": rpe, "hr_avg": hr_avg, "zones": mix}


def _scale_zones(mix: np.ndarray, duration: float) -> list[float]:
    minutes = duration * np.asarray(mix, dtype=float)
    # Keep a little uncounted time below Z1 on easy/recovery work.
    counted = float(np.clip(minutes.sum(), 0.0, duration))
    if counted > 0:
        minutes = minutes * (counted / minutes.sum())
    return [float(np.round(x, 1)) for x in minutes]
