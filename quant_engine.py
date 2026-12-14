"""Deterministic quantitative forecasting, pooling, and backtesting engine for Metaculus FutureEval.

Designed to be 100% open-source (guaranteeing Metaculus prize eligibility under commercial-entity
rules) and run locally on CPU with $0 paid API billing (pairing with Metaculus's free OpenRouter/
AskNews proxy credits).
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from typing import Mapping, Sequence

import numpy as np


def clamp_prob(p: float, lo: float = 0.03, hi: float = 0.97) -> float:
    if not math.isfinite(p):
        raise ValueError("Probability must be finite")
    return min(hi, max(lo, float(p)))


def logit(p: float) -> float:
    p_c = min(1.0 - 1e-9, max(1e-9, float(p)))
    return math.log(p_c / (1.0 - p_c))


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def trimmed_log_odds_pool(
    probs: Sequence[float],
    trim_fraction: float = 0.15,
    extremize_k: float = 1.0,
    lo: float = 0.03,
    hi: float = 0.97,
) -> float:
    """Aggregate multi-family probabilities via trimmed log-odds pooling + optional extremizing."""
    if not probs:
        raise ValueError("probs must be non-empty")
    logits = sorted(logit(clamp_prob(p, 1e-4, 1.0 - 1e-4)) for p in probs)
    n = len(logits)
    k_trim = int(math.floor(n * trim_fraction))
    if 2 * k_trim >= n:
        k_trim = 0
    kept = logits[k_trim : n - k_trim] if k_trim > 0 else logits
    mean_logit = sum(kept) / len(kept)
    return clamp_prob(sigmoid(mean_logit * extremize_k), lo=lo, hi=hi)


def pool_multiple_choice_probs(
    option_prob_dicts: Sequence[Mapping[str, float]],
    trim_fraction: float = 0.15,
    floor: float = 0.01,
) -> dict[str, float]:
    """Pool multi-option probability dicts via trimmed log-odds + probability floor + renormalization."""
    if not option_prob_dicts:
        raise ValueError("option_prob_dicts must be non-empty")
    option_names = list(option_prob_dicts[0].keys())
    if not option_names:
        raise ValueError("option dictionaries must have at least one option")
    for d in option_prob_dicts:
        if set(d.keys()) != set(option_names):
            raise ValueError("All prediction dicts must share identical option keys")

    n_opts = len(option_names)
    eff_floor = min(floor, 0.95 / n_opts)
    raw: dict[str, float] = {}
    for opt in option_names:
        samples = [float(d[opt]) for d in option_prob_dicts]
        raw[opt] = trimmed_log_odds_pool(
            samples,
            trim_fraction=trim_fraction,
            extremize_k=1.0,
            lo=eff_floor,
            hi=1.0 - eff_floor,
        )

    total = sum(raw.values())
    probs = {k: v / total for k, v in raw.items()}

    # Pin options below eff_floor and renormalize remaining mass cleanly to 1.0
    pinned: set[str] = set()
    while True:
        newly_pinned = {k for k, v in probs.items() if v < eff_floor and k not in pinned}
        if not newly_pinned:
            break
        pinned |= newly_pinned
        remaining_mass = 1.0 - eff_floor * len(pinned)
        unpinned_total = sum(raw[k] for k in option_names if k not in pinned)
        probs = {
            k: (eff_floor if k in pinned else raw[k] * remaining_mass / unpinned_total)
            for k in option_names
        }

    # Absorb any floating-point rounding drift into the largest probability option
    largest = max(option_names, key=lambda k: probs[k])
    probs[largest] = 1.0 - sum(v for k, v in probs.items() if k != largest)
    return probs


def combine_numeric_cdfs(
    cdfs: Sequence[Sequence[float]],
    weights: Sequence[float] | None = None,
    min_step: float = 1e-5,
    open_lower_bound: bool = True,
    open_upper_bound: bool = True,
) -> list[float]:
    """Combine multiple Metaculus CDFs with strict monotonicity and exact open/closed bound semantics.

    Boundary semantics follow Metaculus / forecasting-tools:
    - open_lower_bound=False requires cdf[0] == 0.0
    - open_upper_bound=False requires cdf[-1] == 1.0
    - open bounds preserve [0.001, 0.999] tail mass guardrails.
    """
    if not cdfs:
        raise ValueError("cdfs must be non-empty")
    arr = np.asarray(cdfs, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("Each CDF must be a 1D array of >= 2 points")
    if not np.all(np.isfinite(arr)):
        raise ValueError("All CDF values must be finite")
    if weights is None:
        w = np.ones(arr.shape[0], dtype=float) / arr.shape[0]
    else:
        w = np.asarray(weights, dtype=float)
        if len(w) != arr.shape[0] or not np.all(np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0:
            raise ValueError("Invalid weights")
        w = w / w.sum()

    lo_cap = 0.001 if open_lower_bound else 0.0
    hi_cap = 0.999 if open_upper_bound else 1.0

    # Linear pool in probability space (proper mixture), then enforce strict monotonicity
    mixed = np.tensordot(w, arr, axes=(0, 0))
    mixed = np.clip(mixed, lo_cap, hi_cap)
    out = [float(mixed[0])]
    if not open_lower_bound:
        out[0] = 0.0
    for i in range(1, len(mixed)):
        val = max(float(mixed[i]), out[-1] + min_step)
        out.append(min(hi_cap, val))
    if not open_upper_bound:
        out[-1] = 1.0
    # Backward pass if ceiling compressed tail
    for i in range(len(out) - 2, -1, -1):
        if out[i] >= out[i + 1]:
            out[i] = max(lo_cap, out[i + 1] - min_step)
    if not open_lower_bound:
        out[0] = 0.0
    if not open_upper_bound:
        out[-1] = 1.0
    return out


def gbm_threshold_prob(
    spot: float,
    threshold: float,
    annual_vol: float,
    days_remaining: float,
    annual_drift: float = 0.0,
    above: bool = True,
    lo: float = 0.03,
    hi: float = 0.97,
) -> float:
    """Deterministic log-normal / geometric Brownian motion baseline for price/index thresholds."""
    if spot <= 0 or threshold <= 0 or annual_vol <= 0 or days_remaining <= 0:
        raise ValueError("spot, threshold, annual_vol, and days_remaining must be positive")
    t = days_remaining / 365.25
    mu = (annual_drift - 0.5 * annual_vol**2) * t
    sigma = annual_vol * math.sqrt(t)
    z = (math.log(threshold / spot) - mu) / sigma
    p_below = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    p = (1.0 - p_below) if above else p_below
    return clamp_prob(p, lo=lo, hi=hi)


def hazard_by_date_prob(
    historical_rate_per_year: float,
    days_remaining: float,
    shape_k: float = 1.0,
    lo: float = 0.03,
    hi: float = 0.97,
) -> float:
    """Weibull / exponential hazard model for 'Will event X occur before date D?'."""
    if historical_rate_per_year < 0 or days_remaining <= 0 or shape_k <= 0:
        raise ValueError("Invalid hazard parameters")
    t = days_remaining / 365.25
    lam_t = (historical_rate_per_year * t) ** shape_k
    p = 1.0 - math.exp(-lam_t)
    return clamp_prob(p, lo=lo, hi=hi)


def poisson_at_least_k_prob(expected_count: float, k: int, lo: float = 0.03, hi: float = 0.97) -> float:
    """Exact Poisson tail P(X >= k) for integer count questions (log-gamma safe for large lambda/k)."""
    if expected_count < 0 or k < 0:
        raise ValueError("expected_count and k must be non-negative")
    if k == 0:
        return hi
    if expected_count == 0:
        return lo
    log_lam = math.log(expected_count)
    cdf_below = sum(
        math.exp(i * log_lam - expected_count - math.lgamma(i + 1)) for i in range(k)
    )
    return clamp_prob(1.0 - cdf_below, lo=lo, hi=hi)


def binary_log_score(p: float, outcome: int) -> float:
    p_c = clamp_prob(p, 1e-6, 1.0 - 1e-6)
    return math.log(p_c) if outcome == 1 else math.log(1.0 - p_c)


def brier_score(p: float, outcome: int) -> float:
    return (float(p) - float(outcome)) ** 2


def expected_calibration_error(
    probs: Sequence[float],
    outcomes: Sequence[int],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) across uniform probability bins."""
    if not (len(probs) == len(outcomes) and len(outcomes) > 0):
        raise ValueError("probs and outcomes must match in length and be non-empty")
    p_arr = np.asarray(probs, dtype=float)
    y_arr = np.asarray(outcomes, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(p_arr)
    for i in range(n_bins):
        lo_e, hi_e = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p_arr >= lo_e) & (p_arr <= hi_e)
        else:
            mask = (p_arr >= lo_e) & (p_arr < hi_e)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(p_arr[mask].mean()) - float(y_arr[mask].mean()))
    return float(ece)


def crps_from_cdf(
    cdf_values: Sequence[float],
    cdf_probs: Sequence[float],
    outcome: float,
) -> float:
    """Continuous Ranked Probability Score (CRPS) via trapezoidal integration over a discrete CDF grid."""
    if len(cdf_values) != len(cdf_probs) or len(cdf_values) < 2:
        raise ValueError("cdf_values and cdf_probs must have matching length >= 2")
    x = np.asarray(cdf_values, dtype=float)
    f = np.asarray(cdf_probs, dtype=float)
    if np.any(np.diff(x) <= 0):
        raise ValueError("cdf_values must be strictly increasing")
    heaviside = (x >= outcome).astype(float)
    integrand = (f - heaviside) ** 2
    return float(np.trapezoid(integrand, x))


def cdf_bin_log_score(
    cdf_values: Sequence[float],
    cdf_probs: Sequence[float],
    outcome: float,
    eps: float = 1e-6,
) -> float:
    """Discrete bin log-mass score on the CDF interval containing `outcome` (finite-bin proxy for continuous log score)."""
    if len(cdf_values) != len(cdf_probs) or len(cdf_values) < 2:
        raise ValueError("cdf_values and cdf_probs must have matching length >= 2")
    x = np.asarray(cdf_values, dtype=float)
    f = np.asarray(cdf_probs, dtype=float)
    if outcome < x[0]:
        mass = float(f[0])
    elif outcome > x[-1]:
        mass = float(1.0 - f[-1])
    else:
        idx = int(np.searchsorted(x, outcome, side="right")) - 1
        idx = min(max(idx, 0), len(x) - 2)
        mass = float(f[idx + 1] - f[idx])
    return math.log(max(eps, mass))


def deterministic_prior_hint(
    question_text: str,
    resolution_criteria: str = "",
    close_time: datetime | None = None,
    now: datetime | None = None,
) -> str:
    """Generate a zero-cost quantitative calibration & horizon brief to prepend to LLM prompts."""
    combined = f"{question_text}\n{resolution_criteria}".lower()
    ref_now = now or datetime.now(timezone.utc)
    lines: list[str] = ["Deterministic Quantitative Calibration Checklist:"]

    if close_time is not None:
        ct = close_time if close_time.tzinfo is not None else close_time.replace(tzinfo=timezone.utc)
        days_left = max(0.0, (ct - ref_now).total_seconds() / 86400.0)
        lines.append(f"- Horizon to scheduled close: {days_left:.1f} days ({days_left / 365.25:.2f} years).")
        if days_left <= 14:
            lines.append("- Short horizon (<=14d): put heavy weight on status quo / already-scheduled events.")
        elif days_left >= 180:
            lines.append("- Long horizon (>=180d): widen uncertainty intervals; avoid extreme <5% or >95% tails.")

    if re.search(r"(price|index|s&p|nasdaq|bitcoin|gdp|inflation|cpi|yield|rate|billion|million|%|dollars|\$)", combined):
        lines.append("- Quantitative/financial signal detected: anchor to current spot/trend + realistic volatility (GBM-style tail dispersion).")
    if re.search(r"(before|by\s+\d{4}|prior to|announce|launch|approve|resign|pass|invade|occur)", combined):
        lines.append("- Event-by-date hazard structure detected: scale historical annual base rate by remaining fraction of year (1 - exp(-lambda * t)).")
    if re.search(r"(at least\s+\d+|more than\s+\d+|how many|number of|count)", combined):
        lines.append("- Count structure detected: estimate expected rate lambda and verify Poisson/negative-binomial tail dispersion.")

    lines.append("- Tail discipline: clamp binary forecasts inside [3%, 97%] unless resolution is mechanically locked.")
    return "\n".join(lines)


def bootstrap_peer_edge(
    bot_probs: Sequence[float],
    baseline_probs: Sequence[float],
    outcomes: Sequence[int],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute mean log-score peer edge and Brier improvement with 90% bootstrap CI."""
    if not (len(bot_probs) == len(baseline_probs) == len(outcomes) and len(outcomes) > 0):
        raise ValueError("Input lengths must match and be non-empty")
    bot_ls = np.array([binary_log_score(p, y) for p, y in zip(bot_probs, outcomes)])
    base_ls = np.array([binary_log_score(p, y) for p, y in zip(baseline_probs, outcomes)])
    diff = bot_ls - base_ls
    brier_bot = float(np.mean([brier_score(p, y) for p, y in zip(bot_probs, outcomes)]))
    brier_base = float(np.mean([brier_score(p, y) for p, y in zip(baseline_probs, outcomes)]))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    return {
        "n_questions": len(outcomes),
        "mean_log_edge": round(float(diff.mean()), 5),
        "ci90_low": round(float(np.percentile(boot_means, 5)), 5),
        "ci90_high": round(float(np.percentile(boot_means, 95)), 5),
        "brier_bot": round(brier_bot, 5),
        "brier_baseline": round(brier_base, 5),
        "brier_improvement": round(brier_base - brier_bot, 5),
    }
