"""Unit and integration tests for TriHarnessBot, quant_engine, and practice/backtest scripts."""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from bot_helpers import silence_noisy_dependencies

silence_noisy_dependencies()

from forecasting_tools import (  # noqa: E402
    BinaryQuestion,
    DateQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOption,
    PredictedOptionList,
)

from quant_engine import (  # noqa: E402
    combine_numeric_cdfs,
    crps_from_cdf,
    deterministic_prior_hint,
    expected_calibration_error,
    pool_multiple_choice_probs,
)
from triharness_bot import (  # noqa: E402
    BudgetExceededError,
    BudgetTracker,
    TriHarnessBot,
    build_deterministic_baseline_prediction,
)

REPO_ROOT = Path(__file__).resolve().parent


def _make_bot() -> TriHarnessBot:
    return TriHarnessBot(
        research_reports_per_question=1,
        predictions_per_research_report=5,
        publish_reports_to_metaculus=False,
    )


def test_combine_numeric_cdfs_closed_vs_open_bounds():
    c1 = [i / 200.0 for i in range(201)]
    c2 = [(i / 200.0) ** 1.4 for i in range(201)]

    open_cdf = combine_numeric_cdfs([c1, c2], open_lower_bound=True, open_upper_bound=True)
    assert open_cdf[0] >= 0.001 and open_cdf[-1] <= 0.999
    assert all(open_cdf[i] < open_cdf[i + 1] for i in range(200))

    closed_cdf = combine_numeric_cdfs([c1, c2], open_lower_bound=False, open_upper_bound=False)
    assert closed_cdf[0] == 0.0 and closed_cdf[-1] == 1.0
    assert all(closed_cdf[i] < closed_cdf[i + 1] for i in range(200))


def test_pool_multiple_choice_probs_outlier_resistant_and_floor():
    samples = [
        {"A": 0.60, "B": 0.30, "C": 0.10},
        {"A": 0.62, "B": 0.28, "C": 0.10},
        {"A": 0.58, "B": 0.32, "C": 0.10},
        {"A": 0.64, "B": 0.26, "C": 0.10},
        {"A": 0.01, "B": 0.01, "C": 0.98},  # hallucinated outlier
    ]
    pooled = pool_multiple_choice_probs(samples, trim_fraction=0.20, floor=0.02)
    assert sum(pooled.values()) == pytest.approx(1.0, abs=1e-9)
    assert all(v >= 0.02 for v in pooled.values())
    assert pooled["A"] > pooled["B"] > pooled["C"]


def test_ece_and_crps_proper_scoring():
    # Perfectly calibrated binary predictions
    ece = expected_calibration_error([0.2, 0.2, 0.8, 0.8, 0.8], [0, 0, 1, 1, 1], n_bins=5)
    assert ece == pytest.approx(0.2, abs=1e-6)

    # Narrow sharp CDF centered at outcome gets lower CRPS than flat uniform CDF
    x = [float(i) for i in range(101)]
    flat = [i / 100.0 for i in range(101)]
    sharp = [0.0 if v < 49 else (0.5 if v == 50 else (0.25 if v == 49 else (0.75 if v == 51 else 1.0))) for v in x]
    assert crps_from_cdf(x, sharp, 50.0) < crps_from_cdf(x, flat, 50.0)


def test_deterministic_prior_hint_detects_horizon_and_structure():
    close_dt = datetime.now(timezone.utc) + timedelta(days=10)
    hint = deterministic_prior_hint(
        "Will S&P 500 price exceed $6,500 before 2027-06-01, or how many cuts occur?",
        "Resolves Yes if count is at least 2.",
        close_time=close_dt,
    )
    assert "Short horizon" in hint
    assert "GBM-style" in hint
    assert "Event-by-date hazard" in hint
    assert "Count structure" in hint


def test_triharness_aggregate_binary_multiple_choice_numeric_and_date():
    bot = _make_bot()

    # Binary: single extreme 0.999 outlier gets trimmed
    bq = BinaryQuestion(
        question_text="Will event X happen?",
        page_url="https://www.metaculus.com/questions/1/",
        id_of_question=1,
        id_of_post=1,
    )
    b_agg = asyncio.run(bot._aggregate_predictions([0.40, 0.42, 0.44, 0.46, 0.999], bq))
    assert isinstance(b_agg, float)
    assert 0.40 < b_agg < 0.50

    # Multiple Choice
    mcq = MultipleChoiceQuestion(
        question_text="Who wins?",
        page_url="https://www.metaculus.com/questions/2/",
        id_of_question=2,
        id_of_post=2,
        options=["Alpha", "Beta", "Gamma"],
    )
    mc_preds = [
        PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="Alpha", probability=0.50),
                PredictedOption(option_name="Beta", probability=0.35),
                PredictedOption(option_name="Gamma", probability=0.15),
            ]
        ),
        PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="Alpha", probability=0.55),
                PredictedOption(option_name="Beta", probability=0.30),
                PredictedOption(option_name="Gamma", probability=0.15),
            ]
        ),
        PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="Alpha", probability=0.45),
                PredictedOption(option_name="Beta", probability=0.40),
                PredictedOption(option_name="Gamma", probability=0.15),
            ]
        ),
    ]
    mc_agg = asyncio.run(bot._aggregate_predictions(mc_preds, mcq))
    assert isinstance(mc_agg, PredictedOptionList)
    d = mc_agg.to_dict()
    assert sum(d.values()) == pytest.approx(1.0, abs=1e-4)
    assert d["Alpha"] > d["Beta"] > d["Gamma"]

    # Numeric (both open and closed bounds)
    for open_bounds in (True, False):
        nq = NumericQuestion(
            question_text="What will metric M be?",
            page_url="https://www.metaculus.com/questions/3/",
            id_of_question=3,
            id_of_post=3,
            lower_bound=0.0,
            upper_bound=100.0,
            open_lower_bound=open_bounds,
            open_upper_bound=open_bounds,
            unit_of_measure="units",
        )
        p1 = NumericDistribution.from_question(
            [
                Percentile(percentile=0.1, value=20.0),
                Percentile(percentile=0.5, value=50.0),
                Percentile(percentile=0.9, value=80.0),
            ],
            nq,
        )
        p2 = NumericDistribution.from_question(
            [
                Percentile(percentile=0.1, value=30.0),
                Percentile(percentile=0.5, value=60.0),
                Percentile(percentile=0.9, value=85.0),
            ],
            nq,
        )
        n_agg = asyncio.run(bot._aggregate_predictions([p1, p2], nq))
        assert isinstance(n_agg, NumericDistribution)
        cdf = n_agg.get_cdf()
        assert len(cdf) == 201
        assert all(cdf[i].percentile < cdf[i + 1].percentile for i in range(200))
        if not open_bounds:
            assert cdf[0].percentile == 0.0
            assert cdf[-1].percentile == 1.0

    # Date question
    t0 = datetime(2027, 1, 1, tzinfo=timezone.utc)
    t1 = datetime(2028, 1, 1, tzinfo=timezone.utc)
    dq = DateQuestion(
        question_text="When will milestone D occur?",
        page_url="https://www.metaculus.com/questions/4/",
        id_of_question=4,
        id_of_post=4,
        lower_bound=t0,
        upper_bound=t1,
        open_lower_bound=True,
        open_upper_bound=True,
    )
    d_base, _ = build_deterministic_baseline_prediction(dq)
    d_agg = asyncio.run(bot._aggregate_predictions([d_base, d_base], dq))
    assert isinstance(d_agg, NumericDistribution)
    assert len(d_agg.get_cdf()) == 201


def test_budget_tracker_hard_cap():
    tracker = BudgetTracker(max_llm_calls=4, max_questions=2)
    with pytest.raises(ValueError, match="positive"):
        tracker.reserve_llm_call(0)
    with pytest.raises(ValueError, match="positive"):
        tracker.reserve_llm_call(-1)
    tracker.reserve_question()
    tracker.reserve_question()
    with pytest.raises(BudgetExceededError):
        tracker.reserve_question()
    tracker.reserve_llm_call(2)
    tracker.reserve_llm_call(2)
    with pytest.raises(BudgetExceededError):
        tracker.reserve_llm_call(1)


def test_poisson_large_lambda_no_overflow_and_nonfinite_weights():
    from quant_engine import poisson_at_least_k_prob

    p = poisson_at_least_k_prob(200.0, 200)
    assert 0.45 < p < 0.56
    with pytest.raises(ValueError, match="Invalid weights"):
        combine_numeric_cdfs([[0.1, 0.5, 0.9], [0.2, 0.6, 0.9]], weights=[float("nan"), 1.0])


def test_offline_backtest_cli_and_receipt(tmp_path: Path):
    receipt = tmp_path / "offline_receipt.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "backtest_resolved.py"),
            "--offline",
            "--seed",
            "42",
            "--out",
            str(receipt),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert receipt.is_file(), proc.stderr
    data = json.loads(receipt.read_text(encoding="utf-8"))
    assert data["binary_benchmark"]["n_questions"] == 120
    assert data["numeric_cdf_benchmark"]["strict_monotonicity_passed"] == "40/40"
    assert data["numeric_cdf_benchmark"]["boundary_semantics_passed"] == "40/40"
    # TriHarness trimmed pool must beat stock template median & single sample on log score, tail loss, and ECE
    metrics = data["binary_benchmark"]["metrics"]
    assert metrics["triharness_trimmed_pool"]["mean_log_score"] > metrics["template_median_01_99"]["mean_log_score"]
    assert metrics["triharness_trimmed_pool"]["mean_log_score"] > metrics["single_sample"]["mean_log_score"]
    assert metrics["triharness_trimmed_pool"]["worst_log_loss"] > metrics["template_median_01_99"]["worst_log_loss"]
    assert metrics["triharness_trimmed_pool"]["ece_10bin"] < metrics["template_median_01_99"]["ece_10bin"]
    # Anchoring with deterministic quant prior beats every baseline on mean log score & ECE
    assert metrics["triharness_pool_plus_quant_prior"]["mean_log_score"] > metrics["raw_linear_mean"]["mean_log_score"]
    assert metrics["triharness_pool_plus_quant_prior"]["ece_10bin"] < metrics["raw_linear_mean"]["ece_10bin"]
    # Mixture CDF beats single sample on CRPS and beats median CDF on Metaculus bin log score
    num = data["numeric_cdf_benchmark"]
    assert num["mean_crps_triharness_mixture"] < num["mean_crps_single"]
    assert num["mean_bin_log_score_triharness_mixture"] > num["mean_bin_log_score_median_cdf"]


def test_run_3_test_forecasts_offline_fixture_dry_run():
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_3_test_forecasts.py"),
            "--offline-fixture",
            "--count",
            "3",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["mode"] == "dry_run"
    assert payload["count"] == 3
    assert payload["success"] is True
    assert all(item["status"] == "validated_dry_run" for item in payload["results"])


def test_run_3_test_forecasts_blocks_offline_fixture_with_publish():
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_3_test_forecasts.py"),
            "--offline-fixture",
            "--publish",
            "--count",
            "3",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert "Cannot combine --offline-fixture with --publish" in proc.stderr


def test_run_3_test_forecasts_rejects_nonpositive_count():
    for bad in ("0", "-1"):
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "run_3_test_forecasts.py"),
                "--offline-fixture",
                "--count",
                bad,
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 2
        assert "positive integer" in proc.stderr


def test_combine_numeric_cdfs_rejects_nonfinite():
    with pytest.raises(ValueError, match="finite"):
        combine_numeric_cdfs([[0.1, float("nan"), 0.9]])
    with pytest.raises(ValueError, match="finite"):
        combine_numeric_cdfs([[0.1, float("inf"), 0.9]])


def test_pool_multiple_choice_floor_holds_for_60_options():
    sample = {f"opt_{i}": (0.99 if i == 0 else 0.01 / 59) for i in range(60)}
    pooled = pool_multiple_choice_probs([sample], floor=0.01)
    assert sum(pooled.values()) == pytest.approx(1.0, abs=1e-9)
    assert all(v >= 0.01 - 1e-12 for v in pooled.values())


def test_budget_tracker_enforced_in_run_research():
    bot = TriHarnessBot(
        research_reports_per_question=1,
        predictions_per_research_report=1,
        publish_reports_to_metaculus=False,
        llms={"researcher": "no_research"},
        budget=BudgetTracker(max_llm_calls=5, max_questions=1),
    )
    bq = BinaryQuestion(
        question_text="Q1?",
        page_url="https://www.metaculus.com/questions/10/",
        id_of_question=10,
        id_of_post=10,
    )
    assert asyncio.run(bot.run_research(bq)) == ""
    with pytest.raises(BudgetExceededError):
        asyncio.run(bot.run_research(bq))
