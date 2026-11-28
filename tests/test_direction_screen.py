"""Check direction and population factors against explicit pairwise contacts."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
for name in ["screen_sir_rates", "screen_sir_direction"]:
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
direction = sys.modules["screen_sir_direction"]


def test_forward_aggregation_matches_explicit_population_weighted_pairs():
    rng = np.random.default_rng(12)
    U, V = rng.random((6, 3)), rng.random((3, 6))
    N = np.array([2, 7, 19, 3, 11, 23])
    labels = np.array([0, 2, 1, 0, 1, 2])
    chi = np.array([0, 0.3, 2, 1, 0.2, 8])
    W = U @ V
    c = N @ W.sum(1) / N.sum()
    actual = direction.aggregate_forward(
        sparse.csr_matrix(U), sparse.csr_matrix(V), N, labels, chi, c
    )
    coarse_N = np.bincount(labels, weights=N)
    expected = np.zeros((3, 3))
    for source in range(6):
        for target in range(6):
            expected[labels[target], labels[source]] += (
                N[source] / coarse_N[labels[source]] * W[source, target] / c * chi[target]
            )
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=1e-14)
    unweighted = direction.aggregate_forward(
        sparse.csr_matrix(U), sparse.csr_matrix(V), N, labels, np.ones(6), c
    )
    np.testing.assert_allclose(unweighted.sum(0) @ coarse_N / N.sum(), 1, rtol=2e-14)
