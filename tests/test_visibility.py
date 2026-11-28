"""Visibility means checked against a full, independently built CTMC generator."""

import itertools

import numpy as np
import pytest
from scipy.linalg import expm

from pixel_sis import Rates, from_contacts, simulate_ensemble
from pixel_sis.model import with_susceptibility


def visibility_generator(N, contact, gamma, mu):
    node_states = [
        [(i, r, v) for i in range(n + 1) for r in range(n + 1 - i) for v in range(i + 1)] for n in N
    ]
    states = np.array(list(itertools.product(*node_states)))
    lookup = {tuple(s.ravel()): k for k, s in enumerate(states)}
    generator = np.zeros((len(states), len(states)))
    for k, state in enumerate(states):
        I, R, V = state.T
        infection = (N - I - R) / N * (contact.T @ I)
        for j in range(len(N)):
            transitions = [
                ((1, 0, 0), infection[j]),
                ((-1, 1, 0), gamma[j] * (I[j] - V[j])),
                ((-1, 1, -1), gamma[j] * V[j]),
                ((0, 0, 1), mu * (I[j] - V[j])),
            ]
            for change, rate in transitions:
                if rate > 0:
                    destination = state.copy()
                    destination[j] += change
                    generator[k, lookup[tuple(destination.ravel())]] += rate
                    generator[k, k] -= rate
    return states, lookup, generator


@pytest.mark.parametrize("mu", [0.0, 0.3, 3.0])
@pytest.mark.parametrize("prepared", [False, True])
def test_conditional_visibility_matches_augmented_master_equation(mu, prepared):
    N, initial = np.array([2, 2]), np.array([1, 0])
    Q = np.array([[0.4, 1.1], [0.8, 0.2]])
    L = np.array([[0.8, 0.2], [0.3, 0.7]])
    chi, clearance = np.array([0.7, 2.0]), np.array([1.0, 0.4])
    rates = Rates(0.9, 0.3, 0.6)
    model = from_contacts(N, initial, Q, L)
    if prepared:
        model = with_susceptibility(model, chi)
    e = simulate_ensemble(
        model,
        [0.0, 0.5, 2.0],
        rates,
        runs=6000,
        seed=91,
        dynamics="sir",
        observation=np.eye(2),
        visibility_rate=mu,
        clearance_multiplier=clearance,
        susceptibility=None if prepared else chi,
    )
    states, lookup, generator = visibility_generator(
        N,
        (rates.beta_tracer * Q + rates.beta_local * L) * chi[None, :],
        rates.gamma * clearance,
        mu,
    )
    start = np.column_stack([initial, np.zeros((2, 2), dtype=int)])
    expected = np.array(
        [
            (
                expm(t * generator)[lookup[tuple(start.ravel())]] @ states.reshape(len(states), -1)
            ).reshape(2, 3)
            for t in e["times"]
        ]
    )
    for column, mean_key, se_key in [
        (0, "count_mean", "count_mc_se"),
        (1, "removed_mean", "removed_mc_se"),
        (2, "visible_mean", "visible_mc_se"),
    ]:
        assert np.all(abs(e[mean_key] - expected[:, :, column]) <= 6 * e[se_key] + 1e-12)
    np.testing.assert_allclose(
        e["density_samples"].mean(0), e["visible_mean"], rtol=1e-12, atol=1e-12
    )
    assert np.all(e["visible_total_conditional_means"] <= e["total_samples"] + 1e-12)
    assert np.all(e["visible_total_conditional_means"] >= 0)


def test_visibility_preserves_seeded_sir_paths():
    model = from_contacts([10, 20], [3, 4], [[1.0, 0.4], [0.1, 1.0]])
    options = dict(runs=30, seed=94, dynamics="sir", observation=np.eye(2))
    base = simulate_ensemble(model, [0, 1, 3], Rates(0.8, 0.4, 0.5), **options)
    visible = simulate_ensemble(
        model, [0, 1, 3], Rates(0.8, 0.4, 0.5), visibility_rate=0.4, **options
    )
    for key in ["count_mean", "count_mc_se", "total_samples", "removed_total_samples", "events"]:
        np.testing.assert_array_equal(base[key], visible[key])
    assert not np.array_equal(base["density_samples"], visible["density_samples"])


def test_pure_maturation_is_exactly_integrated_out():
    model = from_contacts([10], [10], [[1.0]])
    e = simulate_ensemble(
        model, [0, 0.2, 1, 3], Rates(0, 0, 0), runs=4, dynamics="sir", visibility_rate=0.3
    )
    np.testing.assert_allclose(e["visible_mean"][:, 0], 10 * (-np.expm1(-0.3 * e["times"])))
    np.testing.assert_array_equal(e["visible_mc_se"], 0)
    np.testing.assert_array_equal(e["events"], 0)
    # Zero estimator variance is valid here; these are not mature-count draws.
    assert "Conditional expectation" in str(e["visibility_estimator"])


@pytest.mark.parametrize("rate", [-1.0, np.inf, np.nan])
def test_invalid_visibility_rate(rate):
    model = from_contacts([2], [1], [[1.0]])
    with pytest.raises(ValueError, match="Visibility rate"):
        simulate_ensemble(
            model, [0, 1], Rates(0, 0, 0), runs=2, dynamics="sir", visibility_rate=rate
        )
