"""Projection of group means gives the exact interval-constrained SSE minimum."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize

spec = importlib.util.spec_from_file_location(
    "diagnose_sir_sampling",
    Path(__file__).resolve().parents[1] / "examples/diagnose_sir_sampling.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_interval_projection_matches_independent_optimization():
    y = np.array([1.0, 3.0, 9.0, 7.0, 1000.0])
    w = np.array([1.0, 3.0, 2.0, 1.0, 0.0])
    g = np.array([0, 0, 1, 2, 2])
    lower, upper = np.array([0.0, 0.0, 4.0, 8.0, 8.0]), np.array([2.0, 2.0, 10.0, 9.0, 9.0])
    result = module.project_group_means(y, w, g, lower, upper)
    np.testing.assert_allclose(result["projected"], [2.0, 9.0, 8.0])
    independent = minimize(
        lambda p: w @ (y - p[g]) ** 2, [1.0, 5.0, 8.5], bounds=[(0, 2), (4, 10), (8, 9)]
    )
    np.testing.assert_allclose(
        result["scatter"].sum() + result["mismatch"].sum(), independent.fun, atol=1e-9
    )


def test_inconsistent_window_ranges_are_rejected():
    with pytest.raises(ValueError, match="share one"):
        module.project_group_means([0.0, 1.0], [1.0, 1.0], [0, 0], [0.0, 0.0], [1.0, 2.0])
