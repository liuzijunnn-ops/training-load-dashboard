"""Unit tests for the Banister fitness–fatigue recurrence."""

from __future__ import annotations

import numpy as np
import pytest

from training_load_dashboard.banister import convolution_component, fitness_fatigue


def test_recurrence_matches_convolution():
    load = np.array([100.0, 0.0, 80.0, 120.0, 0.0, 0.0, 60.0], dtype=float)
    result = fitness_fatigue(load, tau_fitness=45.0, tau_fatigue=15.0, k_fitness=1.0, k_fatigue=2.0)
    fit = convolution_component(load, 45.0)
    fat = convolution_component(load, 15.0)
    np.testing.assert_allclose(result.fitness.to_numpy(), fit, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result.fatigue.to_numpy(), fat, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result.status.to_numpy(), 1.0 * fit - 2.0 * fat)


def test_single_impulse_then_decay():
    load = np.array([100.0, 0.0, 0.0, 0.0])
    tau = 10.0
    result = fitness_fatigue(load, tau_fitness=tau, tau_fatigue=tau, k_fitness=1.0, k_fatigue=1.0)
    decay = np.exp(-1.0 / tau)
    expected = np.array([100.0, 100.0 * decay, 100.0 * decay**2, 100.0 * decay**3])
    np.testing.assert_allclose(result.fitness.to_numpy(), expected)
    # Equal time constants and gains => status is always 0 after a shared impulse.
    np.testing.assert_allclose(result.status.to_numpy(), 0.0, atol=1e-12)


def test_rejects_non_positive_time_constants():
    with pytest.raises(ValueError):
        fitness_fatigue([1.0, 2.0], tau_fitness=0.0)
    with pytest.raises(ValueError):
        fitness_fatigue([1.0, 2.0], tau_fatigue=-5.0)
