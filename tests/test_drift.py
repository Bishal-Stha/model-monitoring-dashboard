"""Unit tests for hand-implemented PSI drift detection and percentiles."""

from __future__ import annotations

import math

import numpy as np
import pytest

from backend.drift import (
    classify_psi,
    compute_percentile,
    compute_psi,
    compute_psi_by_bucket,
    confidence_to_bin,
)


def test_psi_identical_distributions_is_zero() -> None:
    dist = [0.25, 0.25, 0.20, 0.25, 0.05]
    psi = compute_psi(dist, dist)
    assert math.isclose(psi, 0.0, abs_tol=1e-9)
    assert classify_psi(psi) == "stable"


def test_psi_shifted_distribution_exceeds_threshold() -> None:
    ref = [0.25, 0.25, 0.20, 0.25, 0.05]
    cur = [0.05, 0.10, 0.10, 0.10, 0.65]
    psi = compute_psi(ref, cur)
    assert psi > 0.20
    assert classify_psi(psi) == "significant"


def test_psi_zero_bins_remain_finite_and_stable() -> None:
    ref = [0.40, 0.40, 0.20, 0.0]
    cur = [0.0, 0.50, 0.25, 0.25]
    psi = compute_psi(ref, cur)
    assert math.isfinite(psi)
    assert psi > 0.20


def test_psi_accepts_counts_and_proportions_equally() -> None:
    ref_props = [0.2, 0.3, 0.5]
    cur_counts = [10, 20, 70]
    cur_props = [0.1, 0.2, 0.7]
    assert math.isclose(
        compute_psi(ref_props, cur_counts),
        compute_psi(ref_props, cur_props),
        rel_tol=1e-9,
        abs_tol=1e-9,
    )


def test_psi_empty_and_mismatch() -> None:
    assert compute_psi([], []) == 0.0
    with pytest.raises(ValueError, match="equal length"):
        compute_psi([0.5, 0.5], [1.0])


def test_psi_thresholds_classification() -> None:
    assert classify_psi(0.0) == "stable"
    assert classify_psi(0.099) == "stable"
    assert classify_psi(0.10) == "moderate"
    assert classify_psi(0.20) == "moderate"
    assert classify_psi(0.201) == "significant"


def test_psi_by_bucket_empty_current() -> None:
    ref = {"a": 0.6, "b": 0.4}
    psi, breakdown = compute_psi_by_bucket(ref, {}, ["a", "b"])
    assert psi == 0.0
    assert all(row["current"] == 0.0 for row in breakdown)


def test_confidence_to_bin_boundaries() -> None:
    assert confidence_to_bin(0.0) == "0.0-0.2"
    assert confidence_to_bin(0.19) == "0.0-0.2"
    assert confidence_to_bin(0.20) == "0.2-0.4"
    assert confidence_to_bin(0.59) == "0.4-0.6"
    assert confidence_to_bin(0.60) == "0.6-0.8"
    assert confidence_to_bin(0.80) == "0.8-1.0"
    assert confidence_to_bin(1.0) == "0.8-1.0"


def test_compute_percentile_hand_computed_and_numpy() -> None:
    # Odd length sample: sorted = [10, 20, 30, 40, 50]
    # p50 -> index 2 = 30.0
    # p95 -> rank = 0.95 * 4 = 3.8 -> 40 + 0.8 * (50 - 40) = 48.0
    odd = [40, 10, 50, 20, 30]
    assert math.isclose(compute_percentile(odd, 50), 30.0, abs_tol=1e-9)
    assert math.isclose(compute_percentile(odd, 95), 48.0, abs_tol=1e-9)
    assert math.isclose(
        compute_percentile(odd, 95),
        float(np.percentile(odd, 95, method="linear")),
        abs_tol=1e-9,
    )

    # Even length sample: sorted = [5, 15, 25, 35]
    # p50 -> rank = 1.5 -> 20.0
    # p95 -> rank = 0.95 * 3 = 2.85 -> 25 + 0.85 * 10 = 33.5
    even = [35, 5, 25, 15]
    assert math.isclose(compute_percentile(even, 50), 20.0, abs_tol=1e-9)
    assert math.isclose(compute_percentile(even, 95), 33.5, abs_tol=1e-9)
    assert math.isclose(
        compute_percentile(even, 95),
        float(np.percentile(even, 95, method="linear")),
        abs_tol=1e-9,
    )


def test_compute_percentile_edge_cases() -> None:
    assert compute_percentile([], 50) == 0.0
    assert compute_percentile([42.5], 95) == 42.5
    with pytest.raises(ValueError, match="between 0 and 100"):
        compute_percentile([1, 2, 3], 120)
