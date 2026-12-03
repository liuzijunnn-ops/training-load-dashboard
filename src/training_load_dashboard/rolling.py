"""Acute/chronic load, EWMA alternatives, and Foster monotony and strain."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

# Commonly cited coupled-ACWR bands (Gabbett, 2016). These are *not* validated
# injury thresholds and are exposed only so figures can annotate the controversy.
CITED_ACWR_LOWER = 0.8
CITED_ACWR_UPPER = 1.3
CITED_ACWR_HIGH = 1.5

_WEEKDAY_NAMES = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")


@dataclass(frozen=True)
class AcuteChronic:
    """Aligned acute, chronic, and ratio series (NaN until each window is full)."""

    acute: pd.Series
    chronic: pd.Series
    ratio: pd.Series


def ewma_lambda(span_days: int) -> float:
    """Smoothing constant λ = 2 / (N + 1) used by Williams et al. (2017)."""
    span = int(span_days)
    if span < 1:
        raise ValueError(f"span_days must be >= 1; got {span}")
    return 2.0 / (span + 1.0)


def ewma_load(daily_load: ArrayLike | pd.Series, span_days: int) -> pd.Series:
    """Recurrent EWMA of a daily-load series.

    EWMA_t = λ * load_t + (1 − λ) * EWMA_{t−1}, with λ = 2 / (span + 1)
    and EWMA_0 = load_0 (Williams et al., 2017).
    """
    series = _as_float_series(daily_load)
    lam = ewma_lambda(span_days)
    values = series.to_numpy(dtype=float)
    out = np.empty_like(values, dtype=float)
    if values.size == 0:
        return pd.Series(out, index=series.index, name=f"ewma_{span_days}")
    out[0] = values[0]
    decay = 1.0 - lam
    for i in range(1, values.size):
        load = values[i]
        prev = out[i - 1]
        if np.isnan(load):
            out[i] = prev
        elif np.isnan(prev):
            out[i] = load
        else:
            out[i] = lam * load + decay * prev
    return pd.Series(out, index=series.index, name=f"ewma_{span_days}")


def coupled_acwr(
    daily_load: ArrayLike | pd.Series,
    *,
    acute_days: int = 7,
    chronic_days: int = 28,
) -> AcuteChronic:
    """Coupled ACWR: rolling mean of the last ``acute_days`` over the last ``chronic_days``.

    The acute window is a subset of the chronic window, which is the source of
    the mathematical coupling discussed in the README. Ratios are defined only
    once both windows are full and the chronic mean is strictly positive.
    """
    _check_windows(acute_days, chronic_days)
    series = _as_float_series(daily_load)
    acute = series.rolling(window=acute_days, min_periods=acute_days).mean()
    chronic = series.rolling(window=chronic_days, min_periods=chronic_days).mean()
    ratio = _safe_ratio(acute, chronic)
    acute.name = f"acute_{acute_days}"
    chronic.name = f"chronic_{chronic_days}"
    ratio.name = "coupled_acwr"
    return AcuteChronic(acute=acute, chronic=chronic, ratio=ratio)


def uncoupled_acwr(
    daily_load: ArrayLike | pd.Series,
    *,
    acute_days: int = 7,
    chronic_days: int = 28,
) -> AcuteChronic:
    """Uncoupled ACWR: acute window does not overlap the chronic window.

    Acute is the mean of days [t − acute + 1, t]. Chronic is the mean of the
    ``chronic_days`` immediately before that acute window,
    [t − acute − chronic + 1, t − acute]. The ratio is defined once that
    longer history is available and the chronic mean is strictly positive.
    """
    _check_windows(acute_days, chronic_days)
    series = _as_float_series(daily_load)
    acute = series.rolling(window=acute_days, min_periods=acute_days).mean()
    chronic_raw = series.rolling(window=chronic_days, min_periods=chronic_days).mean()
    chronic = chronic_raw.shift(acute_days)
    ratio = _safe_ratio(acute, chronic)
    acute.name = f"acute_{acute_days}"
    chronic.name = f"uncoupled_chronic_{chronic_days}"
    ratio.name = "uncoupled_acwr"
    return AcuteChronic(acute=acute, chronic=chronic, ratio=ratio)


def ewma_acwr(
    daily_load: ArrayLike | pd.Series,
    *,
    acute_days: int = 7,
    chronic_days: int = 28,
) -> AcuteChronic:
    """EWMA-based acute/chronic ratio (Williams et al., 2017).

    This is generally more responsive than a lagged rolling-average ACWR and
    does not use a hard window cutoff, but it is still a ratio of two smoothed
    loads, not a validated injury predictor.
    """
    _check_windows(acute_days, chronic_days)
    series = _as_float_series(daily_load)
    acute = ewma_load(series, acute_days)
    chronic = ewma_load(series, chronic_days)
    ratio = _safe_ratio(acute, chronic)
    ratio.name = "ewma_acwr"
    return AcuteChronic(acute=acute, chronic=chronic, ratio=ratio)


def foster_monotony_strain(
    daily_load: ArrayLike | pd.Series,
    *,
    week_start: str = "MON",
) -> pd.DataFrame:
    """Foster (1998) monotony and strain on calendar weeks, rest days included as 0.

    For each week with at least two days of data:

    - daily mean and sample standard deviation (ddof=1) of the daily loads
    - monotony = mean / SD  (NaN when SD is 0, i.e. every day identical)
    - weekly load = sum of daily loads
    - strain = monotony × weekly load

    ``week_start`` is a three-letter weekday name (default Monday).
    """
    series = _as_float_series(daily_load)
    if series.empty:
        return _monotony_frame([])

    key = week_start.upper()[:3]
    if key not in _WEEKDAY_NAMES:
        raise ValueError(f"week_start must be one of {_WEEKDAY_NAMES}; got {week_start!r}")
    start_wd = _WEEKDAY_NAMES.index(key)

    if isinstance(series.index, pd.DatetimeIndex):

        def to_week_start(ts: pd.Timestamp) -> pd.Timestamp:
            day = pd.Timestamp(ts).normalize()
            delta = (day.weekday() - start_wd) % 7
            return day - pd.Timedelta(days=int(delta))

        grouped = series.groupby(series.index.map(to_week_start), sort=True)
    else:
        grouped = series.groupby(np.arange(len(series)) // 7)

    rows: list[dict] = []
    for label, chunk in grouped:
        values = chunk.to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        n = int(values.size)
        if n == 0:
            continue
        weekly_load = float(np.sum(values))
        daily_mean = float(np.mean(values))
        daily_std = float(np.std(values, ddof=1)) if n >= 2 else float("nan")
        if n >= 2 and daily_std > 0.0:
            monotony = daily_mean / daily_std
            strain = monotony * weekly_load
        else:
            monotony = float("nan")
            strain = float("nan")
        if isinstance(series.index, pd.DatetimeIndex):
            week_ts = pd.Timestamp(label).normalize()
        else:
            week_ts = pd.NaT
        rows.append(
            {
                "week_start": week_ts,
                "n_days": n,
                "weekly_load": weekly_load,
                "daily_mean": daily_mean,
                "daily_std": daily_std,
                "monotony": monotony,
                "strain": strain,
            }
        )
    return _monotony_frame(rows)


def calendar_daily_load(
    sessions: pd.DataFrame,
    *,
    value_col: str,
    date_col: str = "date",
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.Series:
    """Sum session loads onto a complete daily calendar; missing days are 0."""
    if value_col not in sessions.columns:
        raise KeyError(value_col)
    dates = pd.to_datetime(sessions[date_col]).dt.normalize()
    values = pd.to_numeric(sessions[value_col], errors="coerce")
    daily = values.groupby(dates).sum(min_count=1)
    daily.name = value_col
    if daily.empty:
        return daily.astype(float)
    first = pd.Timestamp(start).normalize() if start is not None else daily.index.min()
    last = pd.Timestamp(end).normalize() if end is not None else daily.index.max()
    idx = pd.date_range(first, last, freq="D")
    return daily.reindex(idx, fill_value=0.0).astype(float)


def _as_float_series(daily_load: ArrayLike | pd.Series) -> pd.Series:
    if isinstance(daily_load, pd.Series):
        values = pd.to_numeric(daily_load, errors="coerce").to_numpy(dtype=float)
        index = daily_load.index
        if isinstance(index, pd.DatetimeIndex):
            index = pd.to_datetime(index)
        return pd.Series(values, index=index, name=daily_load.name or "daily_load")
    values = np.asarray(daily_load, dtype=float).reshape(-1)
    return pd.Series(values, name="daily_load")


def _check_windows(acute_days: int, chronic_days: int) -> None:
    if int(acute_days) < 1 or int(chronic_days) < 1:
        raise ValueError("acute_days and chronic_days must be >= 1")
    if int(chronic_days) <= int(acute_days):
        raise ValueError(
            f"chronic_days must be greater than acute_days; got {chronic_days=} {acute_days=}"
        )


def _safe_ratio(acute: pd.Series, chronic: pd.Series) -> pd.Series:
    chronic_ok = chronic.to_numpy(dtype=float)
    acute_ok = acute.to_numpy(dtype=float)
    ratio = np.full_like(acute_ok, np.nan, dtype=float)
    mask = np.isfinite(acute_ok) & np.isfinite(chronic_ok) & (chronic_ok > 0.0)
    ratio[mask] = acute_ok[mask] / chronic_ok[mask]
    return pd.Series(ratio, index=acute.index)


def _monotony_frame(rows: list[dict]) -> pd.DataFrame:
    columns = [
        "week_start",
        "n_days",
        "weekly_load",
        "daily_mean",
        "daily_std",
        "monotony",
        "strain",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns)
