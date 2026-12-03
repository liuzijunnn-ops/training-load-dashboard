"""Banister fitness–fatigue (impulse–response) model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

# Widely used starting values from the Banister / Calvert family of models.
# τ_fitness is longer than τ_fatigue; k_fatigue is typically larger than k_fitness
# so a session first suppresses, then later raises, modelled status.
DEFAULT_TAU_FITNESS = 45.0
DEFAULT_TAU_FATIGUE = 15.0
DEFAULT_K_FITNESS = 1.0
DEFAULT_K_FATIGUE = 2.0


@dataclass(frozen=True)
class FitnessFatigue:
    """Daily fitness, fatigue, and status (k1·fitness − k2·fatigue)."""

    fitness: pd.Series
    fatigue: pd.Series
    status: pd.Series
    tau_fitness: float
    tau_fatigue: float
    k_fitness: float
    k_fatigue: float


def fitness_fatigue(
    daily_load: ArrayLike | pd.Series,
    *,
    tau_fitness: float = DEFAULT_TAU_FITNESS,
    tau_fatigue: float = DEFAULT_TAU_FATIGUE,
    k_fitness: float = DEFAULT_K_FITNESS,
    k_fatigue: float = DEFAULT_K_FATIGUE,
) -> FitnessFatigue:
    """Discrete Banister impulse–response model on a daily load series.

    For each day t, with training impulse w(t) (0 on rest days):

        fitness(t)  = e^(−1/τ1) · fitness(t−1)  + w(t)
        fatigue(t)  = e^(−1/τ2) · fatigue(t−1)  + w(t)
        status(t)   = k1 · fitness(t) − k2 · fatigue(t)

    Fitness and fatigue start at 0 before the first day. Today's impulse
    contributes fully the same day (lag 0). Time constants are in days.
    The recurrence is algebraically equivalent to the convolution
    Σ_s w(s) exp(−(t − s)/τ).
    """
    tau1 = float(tau_fitness)
    tau2 = float(tau_fatigue)
    k1 = float(k_fitness)
    k2 = float(k_fatigue)
    if tau1 <= 0.0 or tau2 <= 0.0:
        raise ValueError(f"time constants must be positive; got {tau1=} {tau2=}")

    if isinstance(daily_load, pd.Series):
        index = daily_load.index
        load = pd.to_numeric(daily_load, errors="coerce").to_numpy(dtype=float)
    else:
        load = np.asarray(daily_load, dtype=float).reshape(-1)
        index = pd.RangeIndex(load.size)

    n = load.size
    fitness = np.zeros(n, dtype=float)
    fatigue = np.zeros(n, dtype=float)
    decay_fit = float(np.exp(-1.0 / tau1))
    decay_fat = float(np.exp(-1.0 / tau2))

    prev_fit = 0.0
    prev_fat = 0.0
    for i in range(n):
        w = load[i]
        if not np.isfinite(w):
            w = 0.0
        prev_fit = decay_fit * prev_fit + w
        prev_fat = decay_fat * prev_fat + w
        fitness[i] = prev_fit
        fatigue[i] = prev_fat

    status = k1 * fitness - k2 * fatigue
    return FitnessFatigue(
        fitness=pd.Series(fitness, index=index, name="fitness"),
        fatigue=pd.Series(fatigue, index=index, name="fatigue"),
        status=pd.Series(status, index=index, name="status"),
        tau_fitness=tau1,
        tau_fatigue=tau2,
        k_fitness=k1,
        k_fatigue=k2,
    )


def convolution_component(daily_load: ArrayLike, tau: float) -> np.ndarray:
    """Direct convolution form, used to test the recurrence."""
    load = np.asarray(daily_load, dtype=float).reshape(-1)
    n = load.size
    out = np.zeros(n, dtype=float)
    if tau <= 0.0:
        raise ValueError("tau must be positive")
    for t in range(n):
        total = 0.0
        for s in range(t + 1):
            w = load[s]
            if not np.isfinite(w):
                continue
            total += w * float(np.exp(-(t - s) / tau))
        out[t] = total
    return out
