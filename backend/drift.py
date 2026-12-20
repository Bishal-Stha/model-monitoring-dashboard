"""Population Stability Index (PSI) drift detection and latency percentiles.

PSI formula:
    PSI = sum_{i=1..k} (cur_i - ref_i) * ln(cur_i / ref_i)

Empty bins are protected via epsilon clipping followed by renormalization so
that neither division by zero nor ln(0) can occur.

Threshold convention (industry rule of thumb, NOT a statistical law):
    - PSI < 0.10        -> "stable"
    - 0.10 <= PSI <= 0.20 -> "moderate"
    - PSI > 0.20        -> "significant"

Interpret these alongside sample size, bin granularity, and domain context.
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

# Five equal-width confidence histogram bins covering [0.0, 1.0].
CONFIDENCE_BIN_EDGES: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
CONFIDENCE_BIN_LABELS: tuple[str, ...] = (
    "0.0-0.2",
    "0.2-0.4",
    "0.4-0.6",
    "0.6-0.8",
    "0.8-1.0",
)

PSI_STABLE_MAX = 0.10
PSI_MODERATE_MAX = 0.20


def normalize_proportions(values: Sequence[float], eps: float = 1e-4) -> list[float]:
    """Clip non-positive values to ``eps`` and renormalize to sum to 1.0."""
    if not values:
        return []
    if eps <= 0:
        raise ValueError("eps must be strictly positive")

    clipped = [max(float(v), eps) for v in values]
    total = sum(clipped)
    return [v / total for v in clipped]


def compute_psi(
    expected: Sequence[float],
    actual: Sequence[float],
    eps: float = 1e-4,
) -> float:
    """Compute Population Stability Index between reference and current arrays.

    Both ``expected`` (reference) and ``actual`` (current) may be passed as
    proportions or raw counts; they are epsilon-clipped and normalized before
    applying ``sum((cur - ref) * ln(cur / ref))``.
    """
    if len(expected) != len(actual):
        raise ValueError(
            f"expected and actual must have equal length ({len(expected)} != {len(actual)})"
        )
    if len(expected) == 0:
        return 0.0

    ref = normalize_proportions(expected, eps=eps)
    cur = normalize_proportions(actual, eps=eps)

    psi = 0.0
    for r, c in zip(ref, cur):
        psi += (c - r) * math.log(c / r)
    # Floating-point rounding can occasionally return -0.0 or ~-1e-16 for identical inputs.
    return 0.0 if psi < 0.0 and abs(psi) < 1e-12 else psi


def compute_psi_by_bucket(
    reference_map: Mapping[str, float],
    current_counts: Mapping[str, float],
    buckets: Sequence[str],
    eps: float = 1e-4,
) -> tuple[float, list[dict[str, float | str]]]:
    """Compute overall PSI and per-bucket contributions aligned to ``buckets``."""
    expected = [float(reference_map.get(b, 0.0)) for b in buckets]
    actual = [float(current_counts.get(b, 0.0)) for b in buckets]

    if sum(actual) == 0.0:
        return 0.0, [
            {
                "bucket": b,
                "reference": round(float(reference_map.get(b, 0.0)), 6),
                "current": 0.0,
                "contribution": 0.0,
            }
            for b in buckets
        ]

    ref_norm = normalize_proportions(expected, eps=eps)
    cur_norm = normalize_proportions(actual, eps=eps)

    breakdown: list[dict[str, float | str]] = []
    total_psi = 0.0
    for b, r, c in zip(buckets, ref_norm, cur_norm):
        contrib = (c - r) * math.log(c / r)
        total_psi += contrib
        breakdown.append(
            {
                "bucket": b,
                "reference": round(r, 6),
                "current": round(c, 6),
                "contribution": round(contrib, 6),
            }
        )

    if total_psi < 0.0 and abs(total_psi) < 1e-12:
        total_psi = 0.0
    return round(total_psi, 6), breakdown


def classify_psi(psi: float) -> str:
    """Map a PSI score to a drift status using standard heuristic thresholds.

    Convention (not law):
        < 0.10: stable
        0.10 - 0.20: moderate
        > 0.20: significant
    """
    if psi < PSI_STABLE_MAX:
        return "stable"
    if psi <= PSI_MODERATE_MAX:
        return "moderate"
    return "significant"


def confidence_to_bin(confidence: float) -> str:
    """Assign a confidence score in [0, 1] to its display bin label."""
    c = max(0.0, min(1.0, float(confidence)))
    if c < 0.2:
        return CONFIDENCE_BIN_LABELS[0]
    if c < 0.4:
        return CONFIDENCE_BIN_LABELS[1]
    if c < 0.6:
        return CONFIDENCE_BIN_LABELS[2]
    if c < 0.8:
        return CONFIDENCE_BIN_LABELS[3]
    return CONFIDENCE_BIN_LABELS[4]


def compute_percentile(values: Iterable[float], percentile: float) -> float:
    """Compute linear-interpolation percentile (0 <= p <= 100) for numeric values.

    Matches numpy.percentile(..., method="linear"). Returns 0.0 for empty input.
    """
    if not 0.0 <= percentile <= 100.0:
        raise ValueError("percentile must be between 0 and 100")

    sorted_vals = sorted(float(v) for v in values)
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]

    rank = (percentile / 100.0) * (n - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    weight = rank - lower
    return sorted_vals[lower] + weight * (sorted_vals[upper] - sorted_vals[lower])
