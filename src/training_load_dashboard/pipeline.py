"""End-to-end load and recovery calculations used by the CLI and report."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from training_load_dashboard.banister import DEFAULT_K_FATIGUE, DEFAULT_K_FITNESS
from training_load_dashboard.banister import DEFAULT_TAU_FATIGUE, DEFAULT_TAU_FITNESS
from training_load_dashboard.banister import FitnessFatigue, fitness_fatigue
from training_load_dashboard.rolling import (
    AcuteChronic,
    calendar_daily_load,
    coupled_acwr,
    ewma_acwr,
    foster_monotony_strain,
    uncoupled_acwr,
)
from training_load_dashboard.session_load import banister_trimp, edwards_trimp, srpe


@dataclass
class Analysis:
    """Computed session, daily, weekly, and Banister series for one athlete."""

    profile: pd.DataFrame
    sessions: pd.DataFrame
    daily: pd.DataFrame
    weekly: pd.DataFrame
    coupled: AcuteChronic
    uncoupled: AcuteChronic
    ewma: AcuteChronic
    banister_srpe: FitnessFatigue
    banister_trimp: FitnessFatigue
    summary: dict[str, object] = field(default_factory=dict)


def annotate_sessions(sessions: pd.DataFrame, profile: pd.DataFrame) -> pd.DataFrame:
    """Fill sRPE / TRIMP columns when they are missing but inputs exist."""
    out = sessions.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    row = profile.iloc[0]
    sex = str(row.get("sex", "male"))
    hr_rest = float(row["hr_rest"]) if "hr_rest" in row and pd.notna(row["hr_rest"]) else None
    hr_max = float(row["hr_max"]) if "hr_max" in row and pd.notna(row["hr_max"]) else None

    if "srpe" not in out.columns:
        out["srpe"] = [
            srpe(rpe, dur) if pd.notna(rpe) and pd.notna(dur) else float("nan")
            for rpe, dur in zip(out["rpe"], out["duration_min"])
        ]

    if "edwards_trimp" not in out.columns and _has_zones(out):
        out["edwards_trimp"] = [
            edwards_trimp([row[f"z{i}_min"] for i in range(1, 6)])
            if all(pd.notna(row[f"z{i}_min"]) for i in range(1, 6))
            else float("nan")
            for _, row in out.iterrows()
        ]

    if (
        "banister_trimp" not in out.columns
        and hr_rest is not None
        and hr_max is not None
        and "hr_avg" in out.columns
    ):
        out["banister_trimp"] = [
            banister_trimp(dur, hr, hr_rest, hr_max, sex=sex)
            if pd.notna(dur) and pd.notna(hr)
            else float("nan")
            for dur, hr in zip(out["duration_min"], out["hr_avg"])
        ]
    return out


def analyse(
    sessions: pd.DataFrame,
    daily_recovery: pd.DataFrame,
    profile: pd.DataFrame,
) -> Analysis:
    """Aggregate sessions to daily load and compute every dashboard series."""
    sessions = annotate_sessions(sessions, profile)
    recovery = daily_recovery.copy()
    recovery["date"] = pd.to_datetime(recovery["date"]).dt.normalize()

    start = min(sessions["date"].min(), recovery["date"].min())
    end = max(sessions["date"].max(), recovery["date"].max())

    daily_srpe = calendar_daily_load(sessions, value_col="srpe", start=start, end=end)
    daily_edwards = _optional_daily(sessions, "edwards_trimp", start, end, daily_srpe.index)
    daily_banister = _optional_daily(sessions, "banister_trimp", start, end, daily_srpe.index)

    daily = pd.DataFrame(
        {
            "date": daily_srpe.index,
            "srpe": daily_srpe.to_numpy(),
            "edwards_trimp": daily_edwards.to_numpy(),
            "banister_trimp": daily_banister.to_numpy(),
        }
    )
    daily = daily.merge(recovery, on="date", how="left")
    if "data_source" not in daily.columns:
        daily["data_source"] = profile.iloc[0].get("data_source", "")

    load = daily.set_index("date")["srpe"]
    coupled = coupled_acwr(load)
    uncoupled = uncoupled_acwr(load)
    ewma = ewma_acwr(load)
    weekly = foster_monotony_strain(load, week_start="MON")
    ff_srpe = fitness_fatigue(
        load,
        tau_fitness=DEFAULT_TAU_FITNESS,
        tau_fatigue=DEFAULT_TAU_FATIGUE,
        k_fitness=DEFAULT_K_FITNESS,
        k_fatigue=DEFAULT_K_FATIGUE,
    )
    ff_trimp = fitness_fatigue(
        daily.set_index("date")["banister_trimp"],
        tau_fitness=DEFAULT_TAU_FITNESS,
        tau_fatigue=DEFAULT_TAU_FATIGUE,
        k_fitness=DEFAULT_K_FITNESS,
        k_fatigue=DEFAULT_K_FATIGUE,
    )

    daily = daily.copy()
    daily["acute_7"] = coupled.acute.to_numpy()
    daily["chronic_28"] = coupled.chronic.to_numpy()
    daily["coupled_acwr"] = coupled.ratio.to_numpy()
    daily["uncoupled_acwr"] = uncoupled.ratio.to_numpy()
    daily["ewma_acute_7"] = ewma.acute.to_numpy()
    daily["ewma_chronic_28"] = ewma.chronic.to_numpy()
    daily["ewma_acwr"] = ewma.ratio.to_numpy()
    daily["fitness_srpe"] = ff_srpe.fitness.to_numpy()
    daily["fatigue_srpe"] = ff_srpe.fatigue.to_numpy()
    daily["status_srpe"] = ff_srpe.status.to_numpy()
    daily["fitness_trimp"] = ff_trimp.fitness.to_numpy()
    daily["fatigue_trimp"] = ff_trimp.fatigue.to_numpy()
    daily["status_trimp"] = ff_trimp.status.to_numpy()

    summary = summarise(sessions, daily, weekly)
    return Analysis(
        profile=profile,
        sessions=sessions,
        daily=daily,
        weekly=weekly,
        coupled=coupled,
        uncoupled=uncoupled,
        ewma=ewma,
        banister_srpe=ff_srpe,
        banister_trimp=ff_trimp,
        summary=summary,
    )


def summarise(sessions: pd.DataFrame, daily: pd.DataFrame, weekly: pd.DataFrame) -> dict[str, object]:
    """Headline numbers reproduced in the README and the HTML report."""
    n_days = int(len(daily))
    n_sessions = int(len(sessions))
    n_rest = int((daily["srpe"] == 0).sum())
    total_srpe = _sum_or_nan(daily["srpe"])
    total_edwards = _sum_or_nan(daily["edwards_trimp"])
    total_banister = _sum_or_nan(daily["banister_trimp"])
    weekly_loads = weekly["weekly_load"].astype(float)
    mean_weekly = float(weekly_loads.mean()) if len(weekly_loads) else float("nan")

    def _peak(series: pd.Series, date: pd.Series) -> tuple[float, str]:
        valid = series.dropna()
        if valid.empty:
            return float("nan"), ""
        idx = valid.idxmax()
        return float(valid.loc[idx]), _fmt_date(date.loc[idx])

    def _trough(series: pd.Series, date: pd.Series) -> tuple[float, str]:
        valid = series.dropna()
        if valid.empty:
            return float("nan"), ""
        idx = valid.idxmin()
        return float(valid.loc[idx]), _fmt_date(date.loc[idx])

    peak_coupled, peak_coupled_date = _peak(daily["coupled_acwr"], daily["date"])
    peak_uncoupled, peak_uncoupled_date = _peak(daily["uncoupled_acwr"], daily["date"])
    peak_ewma, peak_ewma_date = _peak(daily["ewma_acwr"], daily["date"])
    # EWMA chronic is not yet settled in the first weeks; also report the peak
    # after 28 days of history, comparable to the rolling-average ACWR.
    if len(daily) >= 28:
        post = daily.iloc[27:]
        peak_ewma_post28, peak_ewma_post28_date = _peak(post["ewma_acwr"], post["date"])
    else:
        peak_ewma_post28, peak_ewma_post28_date = float("nan"), ""
    min_status, min_status_date = _trough(daily["status_srpe"], daily["date"])
    max_status, max_status_date = _peak(daily["status_srpe"], daily["date"])
    max_fitness, max_fitness_date = _peak(daily["fitness_srpe"], daily["date"])

    peak_monotony = float(weekly["monotony"].max()) if len(weekly) else float("nan")
    peak_strain = float(weekly["strain"].max()) if len(weekly) else float("nan")
    peak_monotony_week = ""
    peak_strain_week = ""
    if len(weekly) and weekly["monotony"].notna().any():
        row = weekly.loc[weekly["monotony"].idxmax()]
        peak_monotony = float(row["monotony"])
        peak_monotony_week = _fmt_date(row["week_start"])
    if len(weekly) and weekly["strain"].notna().any():
        row = weekly.loc[weekly["strain"].idxmax()]
        peak_strain = float(row["strain"])
        peak_strain_week = _fmt_date(row["week_start"])

    start = _fmt_date(daily["date"].min())
    end = _fmt_date(daily["date"].max())
    return {
        "start": start,
        "end": end,
        "n_days": n_days,
        "n_sessions": n_sessions,
        "n_rest_days": n_rest,
        "n_weeks": int(len(weekly)),
        "total_srpe": total_srpe,
        "total_edwards_trimp": total_edwards,
        "total_banister_trimp": total_banister,
        "mean_weekly_srpe": mean_weekly,
        "peak_coupled_acwr": peak_coupled,
        "peak_coupled_acwr_date": peak_coupled_date,
        "peak_uncoupled_acwr": peak_uncoupled,
        "peak_uncoupled_acwr_date": peak_uncoupled_date,
        "peak_ewma_acwr": peak_ewma,
        "peak_ewma_acwr_date": peak_ewma_date,
        "peak_ewma_acwr_post28": peak_ewma_post28,
        "peak_ewma_acwr_post28_date": peak_ewma_post28_date,
        "peak_monotony": peak_monotony,
        "peak_monotony_week": peak_monotony_week,
        "peak_strain": peak_strain,
        "peak_strain_week": peak_strain_week,
        "min_status_srpe": min_status,
        "min_status_srpe_date": min_status_date,
        "max_status_srpe": max_status,
        "max_status_srpe_date": max_status_date,
        "max_fitness_srpe": max_fitness,
        "max_fitness_srpe_date": max_fitness_date,
        "mean_rhr": float(daily["rhr_bpm"].mean()) if "rhr_bpm" in daily else float("nan"),
        "mean_rmssd": float(daily["rmssd_ms"].mean()) if "rmssd_ms" in daily else float("nan"),
        "mean_sleep_h": float(daily["sleep_h"].mean()) if "sleep_h" in daily else float("nan"),
        "mean_wellness": float(daily["wellness"].mean()) if "wellness" in daily else float("nan"),
    }


def _optional_daily(
    sessions: pd.DataFrame,
    column: str,
    start,
    end,
    index: pd.Index,
) -> pd.Series:
    if column not in sessions.columns:
        return pd.Series(float("nan"), index=index, name=column)
    return calendar_daily_load(sessions, value_col=column, start=start, end=end)


def _sum_or_nan(series: pd.Series) -> float:
    if series.notna().any():
        return float(series.sum())
    return float("nan")


def _has_zones(frame: pd.DataFrame) -> bool:
    return all(f"z{i}_min" in frame.columns for i in range(1, 6))


def _fmt_date(value: object) -> str:
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        return ""
    return ts.strftime("%Y-%m-%d")
