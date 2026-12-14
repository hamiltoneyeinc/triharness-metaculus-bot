"""Reproducible calibration & peer-edge backtest harness for TriHarness Metaculus Bot.

Supports two modes:
1. --offline (default, $0 API spend, zero credentials required):
   Runs a deterministic 120-question binary + 40-question numeric calibration stress test
   comparing TriHarness trimmed log-odds pooling + tail clamps + quantitative prior anchoring
   against stock template median, raw linear mean, and single-sample baselines.
2. --live (requires METACULUS_TOKEN via env or --env-file):
   Pulls resolved Metaculus FutureEval / public benchmark questions via API, confirms
   resolutions and community predictions are unredacted, and scores baseline calibration.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from quant_engine import (  # noqa: E402
    binary_log_score,
    bootstrap_peer_edge,
    brier_score,
    cdf_bin_log_score,
    clamp_prob,
    combine_numeric_cdfs,
    crps_from_cdf,
    expected_calibration_error,
    gbm_threshold_prob,
    hazard_by_date_prob,
    logit,
    poisson_at_least_k_prob,
    sigmoid,
    trimmed_log_odds_pool,
)
from triharness_bot import load_optional_env_file  # noqa: E402


def _simulate_forecaster_samples(
    true_p: float,
    rng: np.random.Generator,
    n_samples: int = 5,
    overconfidence: float = 1.28,
    logit_noise_sd: float = 0.65,
    hallucination_rate: float = 0.12,
) -> list[float]:
    """Simulate 5 noisy, slightly overconfident LLM forecaster samples with occasional tail hallucinations."""
    base_logit = logit(clamp_prob(true_p, 0.02, 0.98))
    samples: list[float] = []
    for _ in range(n_samples):
        if rng.random() < hallucination_rate:
            # Occasional parser/reasoning flip to extreme tail
            samples.append(0.995 if rng.random() < 0.5 else 0.005)
        else:
            noisy = base_logit * overconfidence + float(rng.normal(0.0, logit_noise_sd))
            samples.append(clamp_prob(sigmoid(noisy), 0.005, 0.995))
    return samples


def run_offline_backtest(seed: int = 42, n_per_family: int = 40) -> dict[str, Any]:
    """Run deterministic offline binary + numeric calibration benchmark ($0 spend)."""
    rng = np.random.default_rng(seed)

    outcomes: list[int] = []
    families: list[str] = []
    p_single: list[float] = []
    p_raw_mean: list[float] = []
    p_template_median: list[float] = []
    p_triharness_pool: list[float] = []
    p_triharness_anchored: list[float] = []

    for family in ("gbm_threshold", "hazard_by_date", "poisson_count"):
        for _ in range(n_per_family):
            if family == "gbm_threshold":
                spot = 100.0
                threshold = float(rng.uniform(82.0, 122.0))
                vol = float(rng.uniform(0.15, 0.45))
                days = float(rng.uniform(14.0, 180.0))
                true_p = gbm_threshold_prob(
                    spot=spot,
                    threshold=threshold,
                    annual_vol=vol,
                    days_remaining=days,
                    annual_drift=float(rng.normal(0.03, 0.05)),
                    lo=0.02,
                    hi=0.98,
                )
                # Imperfect deterministic quant prior (drift unknown = 0, noisy vol)
                quant_prior = gbm_threshold_prob(
                    spot=spot,
                    threshold=threshold,
                    annual_vol=max(0.08, vol * float(rng.uniform(0.85, 1.15))),
                    days_remaining=days,
                    annual_drift=0.0,
                )
            elif family == "hazard_by_date":
                rate = float(rng.uniform(0.15, 2.5))
                days = float(rng.uniform(20.0, 240.0))
                true_p = hazard_by_date_prob(rate, days, shape_k=1.0, lo=0.02, hi=0.98)
                quant_prior = hazard_by_date_prob(
                    max(0.05, rate * float(rng.uniform(0.8, 1.2))),
                    days,
                    shape_k=1.0,
                )
            else:
                lam = float(rng.uniform(0.8, 7.0))
                k = int(rng.integers(1, 7))
                true_p = poisson_at_least_k_prob(lam, k, lo=0.02, hi=0.98)
                quant_prior = poisson_at_least_k_prob(
                    max(0.2, lam * float(rng.uniform(0.85, 1.15))),
                    k,
                )

            y = int(rng.random() < true_p)
            samples = _simulate_forecaster_samples(true_p, rng, n_samples=5)

            single = clamp_prob(samples[0], 0.01, 0.99)
            raw_mean = clamp_prob(float(np.mean(samples)), 0.01, 0.99)
            template_med = clamp_prob(float(np.median(samples)), 0.01, 0.99)
            # Production parity: TriHarnessBot._run_forecast_on_binary clamps each sample to [0.03, 0.97] before pooling
            clamped_samples = [clamp_prob(s, 0.03, 0.97) for s in samples]
            tri_pool = trimmed_log_odds_pool(
                clamped_samples, trim_fraction=0.20, extremize_k=0.85, lo=0.03, hi=0.97
            )
            # Offline ablation only (not used directly in production LLM prompt): 80% pooled + 20% quant prior
            tri_anchored = clamp_prob(
                sigmoid(0.80 * logit(tri_pool) + 0.20 * logit(quant_prior)),
                lo=0.03,
                hi=0.97,
            )

            outcomes.append(y)
            families.append(family)
            p_single.append(single)
            p_raw_mean.append(raw_mean)
            p_template_median.append(template_med)
            p_triharness_pool.append(tri_pool)
            p_triharness_anchored.append(tri_anchored)

    def _summarize(probs: list[float]) -> dict[str, Any]:
        ls = [binary_log_score(p, y) for p, y in zip(probs, outcomes)]
        br = [brier_score(p, y) for p, y in zip(probs, outcomes)]
        return {
            "mean_log_score": round(float(np.mean(ls)), 5),
            "worst_log_loss": round(float(np.min(ls)), 5),
            "mean_brier": round(float(np.mean(br)), 5),
            "ece_10bin": round(expected_calibration_error(probs, outcomes, n_bins=10), 5),
        }

    # Numeric 201-point CDF benchmark (20 open-bound + 20 closed-bound)
    x_grid = np.linspace(0.0, 100.0, 201)
    crps_single: list[float] = []
    crps_median: list[float] = []
    crps_mixture: list[float] = []
    log_single: list[float] = []
    log_median: list[float] = []
    log_mixture: list[float] = []
    monotonic_pass = 0
    bound_semantics_pass = 0
    n_numeric = 40

    for idx in range(n_numeric):
        open_bounds = idx < 20
        true_mu = float(rng.uniform(25.0, 75.0))
        true_sd = float(rng.uniform(6.0, 14.0))
        outcome = float(np.clip(rng.normal(true_mu, true_sd), 0.5, 99.5))

        sample_cdfs: list[list[float]] = []
        for _ in range(5):
            est_mu = true_mu + float(rng.normal(0.0, 6.0))
            est_sd = max(3.0, true_sd * float(rng.uniform(0.55, 1.15)))  # overconfident narrow tails
            cdf_vals = [
                0.5 * (1.0 + math.erf((float(x) - est_mu) / (est_sd * math.sqrt(2.0))))
                for x in x_grid
            ]
            sample_cdfs.append(cdf_vals)

        pooled_mix = combine_numeric_cdfs(
            sample_cdfs,
            open_lower_bound=open_bounds,
            open_upper_bound=open_bounds,
        )
        med_cdf = combine_numeric_cdfs(
            [np.median(np.asarray(sample_cdfs), axis=0).tolist()],
            open_lower_bound=open_bounds,
            open_upper_bound=open_bounds,
        )
        single_cdf = combine_numeric_cdfs(
            [sample_cdfs[0]],
            open_lower_bound=open_bounds,
            open_upper_bound=open_bounds,
        )

        if all(pooled_mix[i] < pooled_mix[i + 1] for i in range(len(pooled_mix) - 1)):
            monotonic_pass += 1
        if open_bounds:
            if 0.001 <= pooled_mix[0] and pooled_mix[-1] <= 0.999:
                bound_semantics_pass += 1
        else:
            if pooled_mix[0] == 0.0 and pooled_mix[-1] == 1.0:
                bound_semantics_pass += 1

        crps_single.append(crps_from_cdf(x_grid.tolist(), single_cdf, outcome))
        crps_median.append(crps_from_cdf(x_grid.tolist(), med_cdf, outcome))
        crps_mixture.append(crps_from_cdf(x_grid.tolist(), pooled_mix, outcome))
        log_single.append(cdf_bin_log_score(x_grid.tolist(), single_cdf, outcome))
        log_median.append(cdf_bin_log_score(x_grid.tolist(), med_cdf, outcome))
        log_mixture.append(cdf_bin_log_score(x_grid.tolist(), pooled_mix, outcome))

    return {
        "mode": "offline_synthetic_calibration_benchmark",
        "disclaimer": (
            "Synthetic benchmark generated deterministically from parametric stochastic "
            "models (GBM, Weibull hazard, Poisson) with simulated noisy/outlier samples; "
            "NOT live Metaculus tournament scoring. Run with --live once METACULUS_TOKEN is saved."
        ),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "binary_benchmark": {
            "n_questions": len(outcomes),
            "families": {
                "gbm_threshold": n_per_family,
                "hazard_by_date": n_per_family,
                "poisson_count": n_per_family,
            },
            "metrics": {
                "single_sample": _summarize(p_single),
                "raw_linear_mean": _summarize(p_raw_mean),
                "template_median_01_99": _summarize(p_template_median),
                "triharness_trimmed_pool": _summarize(p_triharness_pool),
                "triharness_pool_plus_quant_prior": _summarize(p_triharness_anchored),
            },
            "peer_edge_triharness_pool_vs_template_median": bootstrap_peer_edge(
                p_triharness_pool, p_template_median, outcomes, n_boot=2000, seed=seed
            ),
            "peer_edge_triharness_pool_vs_raw_mean": bootstrap_peer_edge(
                p_triharness_pool, p_raw_mean, outcomes, n_boot=2000, seed=seed
            ),
            "peer_edge_triharness_anchored_vs_template_median": bootstrap_peer_edge(
                p_triharness_anchored, p_template_median, outcomes, n_boot=2000, seed=seed
            ),
            "peer_edge_triharness_anchored_vs_single": bootstrap_peer_edge(
                p_triharness_anchored, p_single, outcomes, n_boot=2000, seed=seed
            ),
        },
        "numeric_cdf_benchmark": {
            "n_questions": n_numeric,
            "open_bound_questions": 20,
            "closed_bound_questions": 20,
            "strict_monotonicity_passed": f"{monotonic_pass}/{n_numeric}",
            "boundary_semantics_passed": f"{bound_semantics_pass}/{n_numeric}",
            "mean_crps_single": round(float(np.mean(crps_single)), 5),
            "mean_crps_median_cdf": round(float(np.mean(crps_median)), 5),
            "mean_crps_triharness_mixture": round(float(np.mean(crps_mixture)), 5),
            "mean_bin_log_score_single": round(float(np.mean(log_single)), 5),
            "mean_bin_log_score_median_cdf": round(float(np.mean(log_median)), 5),
            "mean_bin_log_score_triharness_mixture": round(float(np.mean(log_mixture)), 5),
            "bin_log_score_gain_vs_median": round(
                float(np.mean(log_mixture) - np.mean(log_median)), 5
            ),
        },
    }


def run_live_backtest(limit: int = 50) -> dict[str, Any]:
    """Fetch resolved Metaculus binary questions using METACULUS_TOKEN and verify calibration."""
    token = os.getenv("METACULUS_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            "METACULUS_TOKEN is not set. Save METACULUS_TOKEN in a chmod 0600 env file "
            "(pass --env-file PATH) or export it in your environment, then re-run with --live."
        )

    url = "https://www.metaculus.com/api/posts/"
    params = {
        "statuses": "resolved",
        "forecast_type": "binary",
        "order_by": "-actual_resolve_time",
        "limit": limit,
    }
    resp = requests.get(
        url,
        params=params,
        headers={"Authorization": f"Token {token}"},
        timeout=30,
    )
    resp.raise_for_status()
    payload = resp.json()
    results = payload.get("results", [])

    parsed_rows: list[dict[str, Any]] = []
    community_probs: list[float] = []
    neutral_probs: list[float] = []
    outcomes: list[int] = []

    for post in results:
        q = post.get("question") or {}
        res = q.get("resolution")
        if res not in ("yes", "no"):
            continue
        outcome = 1 if res == "yes" else 0
        agg = (q.get("aggregations") or {}).get("recency_weighted") or {}
        latest = agg.get("latest") or {}
        centers = latest.get("centers") or []
        if not centers:
            continue
        comm_p = clamp_prob(float(centers[0]), 0.01, 0.99)
        community_probs.append(comm_p)
        neutral_probs.append(0.50)
        outcomes.append(outcome)
        parsed_rows.append(
            {
                "post_id": post.get("id"),
                "title": post.get("title"),
                "resolution": res,
                "community_prob": round(comm_p, 4),
            }
        )

    if not outcomes:
        raise RuntimeError(
            "Metaculus API returned 0 unredacted resolved binary questions with community aggregates."
        )

    return {
        "mode": "live_metaculus_resolved_audit",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_resolved_binary_fetched": len(outcomes),
        "community_mean_log_score": round(
            float(np.mean([binary_log_score(p, y) for p, y in zip(community_probs, outcomes)])),
            5,
        ),
        "community_brier": round(
            float(np.mean([brier_score(p, y) for p, y in zip(community_probs, outcomes)])),
            5,
        ),
        "community_ece_10bin": round(
            expected_calibration_error(community_probs, outcomes, n_bins=10), 5
        ),
        "sample_questions": parsed_rows[:10],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run TriHarness offline calibration or live Metaculus resolved backtest."
    )
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument(
        "--offline",
        action="store_true",
        help="Run deterministic $0 offline calibration benchmark (default).",
    )
    mode_grp.add_argument(
        "--live",
        action="store_true",
        help="Query live resolved Metaculus questions (requires METACULUS_TOKEN).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-per-family", type=int, default=40)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument(
        "--env-file",
        type=str,
        default=None,
        help="Optional env file path for --live mode.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output JSON receipt path (defaults into benchmarks/).",
    )
    args = parser.parse_args()

    out_dir = REPO_ROOT / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.live:
        load_optional_env_file(args.env_file)
        try:
            report = run_live_backtest(limit=args.limit)
        except Exception as exc:
            print(f"[live-backtest] {exc}", file=sys.stderr)
            return 2
        out_path = Path(args.out) if args.out else out_dir / "live_backtest_receipt.json"
    else:
        report = run_offline_backtest(seed=args.seed, n_per_family=args.n_per_family)
        out_path = Path(args.out) if args.out else out_dir / "offline_backtest_receipt.json"

    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote backtest receipt: {out_path}")

    if not args.live:
        b = report["binary_benchmark"]
        m = b["metrics"]
        n = report["numeric_cdf_benchmark"]
        print(
            f"Binary (n={b['n_questions']}): "
            f"single_ls={m['single_sample']['mean_log_score']:.4f} | "
            f"raw_mean_ls={m['raw_linear_mean']['mean_log_score']:.4f} | "
            f"template_med_ls={m['template_median_01_99']['mean_log_score']:.4f} | "
            f"triharness_pool_ls={m['triharness_trimmed_pool']['mean_log_score']:.4f} | "
            f"triharness_anchored_ls={m['triharness_pool_plus_quant_prior']['mean_log_score']:.4f}"
        )
        edge = b["peer_edge_triharness_pool_vs_raw_mean"]
        print(
            f"Pure pool vs raw mean edge: +{edge['mean_log_edge']:.4f} "
            f"(90% CI [{edge['ci90_low']:.4f}, {edge['ci90_high']:.4f}])"
        )
        print(
            f"Numeric CDF (n={n['n_questions']}): "
            f"monotonic={n['strict_monotonicity_passed']} | "
            f"bounds={n['boundary_semantics_passed']} | "
            f"bin_log mixture={n['mean_bin_log_score_triharness_mixture']:.4f} vs median={n['mean_bin_log_score_median_cdf']:.4f} | "
            f"CRPS mixture={n['mean_crps_triharness_mixture']:.4f} vs single={n['mean_crps_single']:.4f}"
        )
    else:
        print(
            f"Live resolved binary (n={report['n_resolved_binary_fetched']}): "
            f"community_ls={report['community_mean_log_score']:.4f} | "
            f"community_brier={report['community_brier']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
