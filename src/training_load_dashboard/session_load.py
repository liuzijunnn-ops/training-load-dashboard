"""Session training-load scores: Foster sRPE, Banister TRIMP, and Edwards TRIMP."""

from __future__ import annotations

from typing import Literal, Mapping

import numpy as np
from numpy.typing import ArrayLike

Sex = Literal["male", "female"]

# Banister (1991) / Morton, Fitz-Clarke & Banister (1990) lactate-curve weights.
# Males: a=0.64, b=1.92; females: a=0.86, b=1.67.
BANISTER_TRIMP_PARAMS: dict[str, tuple[float, float]] = {
    "male": (0.64, 1.92),
    "female": (0.86, 1.67),
}

# Edwards (1993) zone multipliers for time in 50–60, 60–70, 70–80, 80–90, 90–100 % HRmax.
EDWARDS_ZONE_WEIGHTS: tuple[int, int, int, int, int] = (1, 2, 3, 4, 5)
EDWARDS_ZONE_EDGES_PCT: tuple[float, float, float, float, float, float] = (
    50.0,
    60.0,
    70.0,
    80.0,
    90.0,
    100.0,
)

ZoneMinutes = Mapping[int, float]


def srpe(rpe: float, duration_min: float) -> float:
    """Foster session-RPE load: CR-10 rating times duration in minutes.

    Foster (1998, *Med Sci Sports Exerc*) used a modified 0–10 category-ratio
    scale. The product is reported in arbitrary units (AU).
    """
    rpe_f = float(rpe)
    duration_f = float(duration_min)
    if not 0.0 <= rpe_f <= 10.0:
        raise ValueError(f"sRPE expects a Foster CR-10 rating in [0, 10]; got {rpe_f}")
    if duration_f < 0.0:
        raise ValueError(f"duration_min must be non-negative; got {duration_f}")
    return rpe_f * duration_f


def heart_rate_reserve(
    hr_exercise: float,
    hr_rest: float,
    hr_max: float,
) -> float:
    """Fraction of heart-rate reserve, clipped to [0, 1]."""
    rest = float(hr_rest)
    maximum = float(hr_max)
    exercise = float(hr_exercise)
    if maximum <= rest:
        raise ValueError(f"hr_max must be greater than hr_rest; got {maximum=} {rest=}")
    return float(np.clip((exercise - rest) / (maximum - rest), 0.0, 1.0))


def banister_trimp(
    duration_min: float,
    hr_exercise: float,
    hr_rest: float,
    hr_max: float,
    sex: Sex = "male",
) -> float:
    """Banister TRIMP from session duration and a representative exercise heart rate.

    TRIMP = T * ΔHR * a * exp(b * ΔHR), where
    ΔHR = (HR_ex − HR_rest) / (HR_max − HR_rest), T is duration in minutes,
    and (a, b) depend on sex (Banister, 1991).

    Using a single session-average heart rate under-represents interval work
    relative to a beat-by-beat calculation. Prefer Edwards TRIMP when time-in-zone
    is available.
    """
    duration_f = float(duration_min)
    if duration_f < 0.0:
        raise ValueError(f"duration_min must be non-negative; got {duration_f}")
    key = sex.lower()
    if key not in BANISTER_TRIMP_PARAMS:
        raise ValueError(f"sex must be 'male' or 'female'; got {sex!r}")
    a, b = BANISTER_TRIMP_PARAMS[key]
    delta = heart_rate_reserve(hr_exercise, hr_rest, hr_max)
    return duration_f * delta * a * float(np.exp(b * delta))


def edwards_trimp(zone_minutes: ArrayLike | ZoneMinutes) -> float:
    """Edwards TRIMP: sum of (zone number × minutes in that zone).

    Zones are the five Edwards (1993) bands of % HRmax:
    1 = 50–60%, 2 = 60–70%, 3 = 70–80%, 4 = 80–90%, 5 = 90–100%.
    Time below 50% HRmax does not contribute. ``zone_minutes`` may be a
    length-5 sequence (Z1..Z5) or a mapping {1: minutes, ..., 5: minutes}.
    """
    minutes = _as_five_zones(zone_minutes)
    if np.any(minutes < 0.0):
        raise ValueError(f"zone minutes must be non-negative; got {minutes}")
    weights = np.asarray(EDWARDS_ZONE_WEIGHTS, dtype=float)
    return float(np.dot(weights, minutes))


def _as_five_zones(zone_minutes: ArrayLike | ZoneMinutes) -> np.ndarray:
    if isinstance(zone_minutes, Mapping):
        values = []
        for zone in range(1, 6):
            values.append(float(zone_minutes.get(zone, 0.0)))
        extra = set(zone_minutes) - {1, 2, 3, 4, 5}
        if extra:
            raise ValueError(f"unknown Edwards zone keys: {sorted(extra)}")
        return np.asarray(values, dtype=float)
    arr = np.asarray(zone_minutes, dtype=float).reshape(-1)
    if arr.size != 5:
        raise ValueError(f"expected 5 zone-minute values (Z1–Z5); got shape {arr.shape}")
    return arr
