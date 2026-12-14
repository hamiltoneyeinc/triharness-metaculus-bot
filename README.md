# TriHarness — Open-Source Metaculus FutureEval Forecasting Bot

`triharness` is an open-source forecasting bot (original TriHarness components MIT-licensed; forked from Metaculus's [`metac-bot-template`](https://github.com/Metaculus/metac-bot-template)) built on [`forecasting-tools`](https://github.com/Metaculus/forecasting-tools) for the **Metaculus FutureEval** AI Forecasting Tournament and bi-weekly **MiniBench** rounds.

It pairs deterministic statistical calibration and proper-scoring aggregation (`quant_engine.py`) with structured LLM forecasting (`triharness_bot.py`) and per-run invocation guardrails (`BudgetTracker`) designed to operate cleanly within Metaculus's free OpenRouter/AskNews proxy credits.

## What TriHarness Adds Over Stock `FallTemplateBot2026`

| Component | Stock Template (`main.py`) | TriHarness (`triharness_bot.py` + `quant_engine.py`) |
|---|---|---|
| **Binary aggregation** | Simple median clamped to `[0.01, 0.99]` | Per-sample `[0.03, 0.97]` clamping + 20% trimmed log-odds pooling with Platt de-extremization (`k = 0.85`) |
| **Multiple-choice aggregation** | Raw arithmetic mean | Trimmed log-odds pooling per option with `0.01` probability floor and exact renormalization |
| **Numeric & date CDFs** | Pointwise median CDF | Proper probability-space linear mixture CDF with strict monotonicity and exact open (`[0.001, 0.999]`) vs closed (`0.0`/`1.0`) bound semantics |
| **Quantitative calibration** | Generic text prompt | Zero-cost `deterministic_prior_hint()` horizon + GBM/hazard/Poisson reference-class checklist prepended to prompts |
| **Run-level guardrails** | Unbounded questions/calls per run | `BudgetTracker` caps top-level questions (`run_research`) and bot LLM/research reservations per run (default `--max-llm-calls 120`; downstream parser validation samples and provider retries are outside the top-level counter); CLI defaults to non-publishing dry-run unless `--publish` is passed |

## Verified Offline Calibration Benchmark (`$0` Spend)

Reproduce locally at any time:

```bash
uv run python scripts/backtest_resolved.py --offline
```

Results match [`benchmarks/offline_backtest_receipt.json`](benchmarks/offline_backtest_receipt.json) verbatim (seed `42`; synthetic parametric stress test across 120 binary questions — 40 GBM price/threshold, 40 Weibull/exponential event-by-date hazard, 40 Poisson count — with simulated overconfident 5-sample ensembles and 12% tail hallucinations, plus 40 continuous 201-point CDF questions split 20 open / 20 closed bounds). Production-equivalent `triharness_trimmed_pool` applies the exact per-sample `[0.03, 0.97]` clamp used by `TriHarnessBot._run_forecast_on_binary`; `triharness_pool_plus_quant_prior` is an offline ablation blending 20% synthetic quantitative prior in log-odds space (whereas the operational bot supplies the deterministic prompt checklist):

| Method (Binary, n = 120 synthetic) | Mean Log Score | Worst Log Loss | Mean Brier | 10-Bin ECE |
|---|---:|---:|---:|---:|
| `single_sample` | -0.61662 | -4.60517 | 0.17766 | 0.11610 |
| `template_median_01_99` | -0.45619 | -3.19332 | 0.14895 | 0.07240 |
| `raw_linear_mean` | -0.45103 | -3.19150 | 0.14400 | 0.06986 |
| `triharness_trimmed_pool` (production pooling) | -0.45277 | **-2.71826** | 0.14644 | **0.05063** |
| `triharness_pool_plus_quant_prior` (offline 20% prior ablation) | **-0.44917** | **-2.69984** | 0.14500 | **0.04972** |

Peer-edge summary (`bootstrap_peer_edge`, 2,000 resamples, 90% CI):
- `triharness_trimmed_pool` vs `template_median_01_99`: mean log edge `+0.00342` (90% CI `[-0.01898, 0.02392]`, Brier improvement `+0.00251`; directionally positive on this synthetic suite, not statistically significant at 90% confidence).
- `triharness_pool_plus_quant_prior` vs `single_sample`: mean log edge `+0.16745` (90% CI `[0.05112, 0.29504]`, Brier improvement `+0.03266`).

Numeric 201-point CDF benchmark (`n = 40`: 20 open bounds + 20 closed bounds):
- Strict monotonicity: **40/40 passed**
- Open/closed boundary semantics: **40/40 passed**
- Discrete bin log-mass score (`cdf_bin_log_score`, finite-bin approximation to continuous log-density scoring): **-4.32205** (linear mixture) vs **-4.36270** (median CDF, `+0.04065` gain) vs **-5.21468** (single sample)
- Finite-grid trapezoidal CRPS (`crps_from_cdf`): **5.27557** (mixture) vs **5.24442** (median CDF) vs **6.54802** (single sample)

> **Note:** The offline suite above is a synthetic calibration stress test, not live Metaculus tournament scoring. Once `METACULUS_TOKEN` is configured, run `uv run python scripts/backtest_resolved.py --live` to audit live resolved Metaculus questions.

## Quick Start

### 1. Install dependencies

```bash
uv sync
```

### 2. Run the unit & integration test suite

```bash
uv run --with pytest pytest -v
```

### 3. Dry-run against live `bot-testing-area` questions (0 LLM calls, no keys required)

```bash
uv run python scripts/run_3_test_forecasts.py --count 3
```

### 4. Place 3 practice forecasts in `bot-testing-area` (unlocks free LLM credit application)

Create a `chmod 0600` credentials file containing `METACULUS_TOKEN=...` (and `OPENROUTER_API_KEY=...` once free credits arrive):

```bash
# With METACULUS_TOKEN + LLM key:
uv run python scripts/run_3_test_forecasts.py --count 3 --publish --env-file /path/to/metaculus-bot.env

# Or before LLM credits arrive (posts 3 deterministic calibrated baseline smoke-test forecasts):
uv run python scripts/run_3_test_forecasts.py --count 3 --publish --allow-quant-fallback --env-file /path/to/metaculus-bot.env
```

Note: `--offline-fixture` cannot be combined with `--publish`, and `--publish` exits non-zero if any requested forecast fails to submit.

### 5. Run live FutureEval + MiniBench forecasts

```bash
# Non-publishing dry-run (still calls your configured LLM, does not submit to Metaculus):
uv run python triharness_bot.py --mode tournament --max-questions 10 --max-llm-calls 120

# Publish live:
uv run python triharness_bot.py --mode tournament --max-questions 10 --max-llm-calls 120 --publish
```

When deploying via GitHub Actions, run `uv run python triharness_bot.py --mode tournament --max-questions 10 --max-llm-calls 120 --publish` with `METACULUS_TOKEN` and `OPENROUTER_API_KEY` stored as repository secrets.

## Repository Layout

- [`quant_engine.py`](quant_engine.py) — Deterministic log-odds pooling, multiple-choice pooling, monotonic open/closed CDF mixture, GBM/hazard/Poisson priors, ECE, finite-grid CRPS, discrete bin log-mass score, and bootstrap peer-edge CI.
- [`triharness_bot.py`](triharness_bot.py) — `TriHarnessBot` subclass of `FallTemplateBot2026` with custom `_aggregate_predictions`, quantitative calibration prompts, and `BudgetTracker`.
- [`scripts/backtest_resolved.py`](scripts/backtest_resolved.py) — `--offline` synthetic calibration benchmark and `--live` Metaculus resolved-question audit.
- [`scripts/run_3_test_forecasts.py`](scripts/run_3_test_forecasts.py) — 1-command practice forecast validator/publisher for `bot-testing-area`.
- [`test_quant_engine.py`](test_quant_engine.py) & [`test_triharness_bot.py`](test_triharness_bot.py) — Full pytest verification suite.
- [`main.py`](main.py) & [`bot_helpers.py`](bot_helpers.py) — Upstream Metaculus reference template and runtime helpers preserved verbatim.

## License

Original TriHarness components (`quant_engine.py`, `triharness_bot.py`, `scripts/`, `test_quant_engine.py`, `test_triharness_bot.py`, and `benchmarks/offline_backtest_receipt.json`) are released under the [MIT License](LICENSE). Upstream template files forked from [Metaculus/metac-bot-template](https://github.com/Metaculus/metac-bot-template) remain subject to their upstream repository terms and attribution.
