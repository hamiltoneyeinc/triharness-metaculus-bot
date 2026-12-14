"""Unit tests for Metaculus open-source quantitative forecasting & pooling engine."""
from __future__ import annotations

import pytest

from quant_engine import (
    bootstrap_peer_edge,
    combine_numeric_cdfs,
    gbm_threshold_prob,
    hazard_by_date_prob,
    poisson_at_least_k_prob,
    trimmed_log_odds_pool,
)


def test_trimmed_log_odds_pool_robust_to_outlier_and_clamped():
    # One extreme outlier (0.999) gets trimmed when pooling 9 samples
    probs = [0.40, 0.42, 0.45, 0.48, 0.50, 0.52, 0.55, 0.58, 0.999]
    p = trimmed_log_odds_pool(probs, trim_fraction=0.15)
    assert 0.44 < p < 0.56
    # Extreme clamp guardrail prevents tail blowup
    assert trimmed_log_odds_pool([0.999, 0.999, 0.999]) == pytest.approx(0.97)
    assert trimmed_log_odds_pool([0.001, 0.001, 0.001]) == pytest.approx(0.03)


def test_combine_numeric_cdfs_strictly_monotonic():
    c1 = [i / 200.0 for i in range(201)]
    c2 = [(i / 200.0) ** 1.5 for i in range(201)]
    c3 = [(i / 200.0) ** 0.7 for i in range(201)]
    out = combine_numeric_cdfs([c1, c2, c3], weights=[0.4, 0.3, 0.3])
    assert len(out) == 201
    assert out[0] >= 0.001 and out[-1] <= 0.999
    assert all(out[i] < out[i + 1] for i in range(200))


def test_deterministic_statistical_baselines():
    # Equal spot & threshold with zero drift & low vol -> near 0.5
    p_eq = gbm_threshold_prob(spot=100.0, threshold=100.0, annual_vol=0.20, days_remaining=30)
    assert 0.45 < p_eq < 0.52
    # Higher threshold lowers probability
    p_hi = gbm_threshold_prob(spot=100.0, threshold=120.0, annual_vol=0.20, days_remaining=30)
    assert p_hi < p_eq
    # Hazard rate: 1 event/yr over 1 year => 1 - e^-1 ~= 0.632
    assert hazard_by_date_prob(1.0, 365.25) == pytest.approx(0.63212, abs=1e-3)
    # Poisson: lambda=3, P(X >= 1) = 1 - e^-3 ~= 0.9502
    assert poisson_at_least_k_prob(3.0, 1) == pytest.approx(0.95021, abs=1e-3)


def test_bootstrap_peer_edge_detects_skill():
    outcomes = [1, 0, 1, 1, 0, 0, 1, 0, 1, 0] * 4
    bot = [0.75 if y == 1 else 0.25 for y in outcomes]
    base = [0.55 if y == 1 else 0.45 for y in outcomes]
    res = bootstrap_peer_edge(bot, base, outcomes, n_boot=1000, seed=7)
    assert res["mean_log_edge"] > 0.25
    assert res["ci90_low"] > 0.0
    assert res["brier_improvement"] > 0.10
