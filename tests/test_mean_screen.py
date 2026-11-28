"""Independent numerical checks for the SIR search surrogate integrator."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

spec = importlib.util.spec_from_file_location(
    "screen_sir_rates", Path(__file__).resolve().parents[1] / "examples/screen_sir_rates.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize(
    "beta,gamma", [(0.0, 0.5), (0.5, 0.0), (0.5, 0.5), (3.0, 5.0), (10.0, 0.3)]
)
@pytest.mark.parametrize("initial_removed", [np.zeros(5), np.array([70, 100, 790, 20, 0])])
def test_sir_surrogate_matches_independent_integrator(beta, gamma, initial_removed):
    rng = np.random.default_rng(27)
    Q = rng.random((5, 5))
    Q /= Q.sum(axis=1)[:, None]
    N = np.array([100.0, 230.0, 800.0, 50.0, 110.0])
    initial = np.array([20.0, 0.0, 0.0, 10.0, 0.0])
    times = np.array([0.1, 0.2, 1.0, 3.0, 9.0])

    def force(I):
        return beta * (Q.T @ I)

    I, R, _ = module.integrate_sir(
        force, N, initial, times, gamma, rtol=1e-7, initial_removed=initial_removed
    )

    def rhs(t, state):
        infected, removed = state[:5], state[5:]
        clearances = gamma * infected
        return np.r_[(1 - (infected + removed) / N) * force(infected) - clearances, clearances]

    reference = solve_ivp(
        rhs,
        [0, 9],
        np.r_[initial, initial_removed],
        t_eval=times,
        rtol=1e-11,
        atol=1e-11,
        method="DOP853",
    ).y
    np.testing.assert_allclose(I, reference[:5].T, rtol=3e-5, atol=2e-5)
    np.testing.assert_allclose(R, reference[5:].T, rtol=3e-5, atol=2e-5)
    assert min(I.min(), R.min(), (N - I - R).min()) > -1e-8
    assert np.diff(R, axis=0).min() > -1e-8


@pytest.mark.parametrize("mu", [0.0, 0.3, 10.0])
def test_visibility_surrogate_matches_independent_integrator(mu):
    N = np.array([100.0, 200.0, 50.0])
    initial, initial_r = np.array([20.0, 0.0, 10.0]), np.array([20.0, 0.0, 5.0])
    gamma = np.array([0.2, 3.0, 5.0])
    K = np.array([[0.3, 0.2, 0.4], [2.0, 0.1, 3.0], [1.0, 0.2, 0.8]])
    times = np.array([0.0, 0.1, 0.2, 1.0, 3.0, 9.0])
    I, R, V, _ = module.integrate_sir_visible(
        lambda x: K @ x,
        N,
        initial,
        times,
        gamma,
        mu,
        rtol=1e-7,
        atol=1e-9,
        initial_removed=initial_r,
    )

    def rhs(t, state):
        infected, removed, visible = state.reshape(3, 3)
        arrival = (1 - (infected + removed) / N) * (K @ infected)
        return np.r_[
            arrival - gamma * infected,
            gamma * infected,
            mu * (infected - visible) - gamma * visible,
        ]

    reference = solve_ivp(
        rhs,
        [0, 9],
        np.r_[initial, initial_r, np.zeros(3)],
        t_eval=times,
        rtol=1e-11,
        atol=1e-11,
        method="DOP853",
    ).y
    for actual, expected in zip([I, R, V], np.split(reference, 3)):
        np.testing.assert_allclose(actual, expected.T, rtol=5e-5, atol=3e-5)
    assert np.min(V) >= -1e-9
    assert np.max(V - I) <= 1e-9
