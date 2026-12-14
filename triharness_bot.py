"""TriHarness Open-Source Forecasting Bot for Metaculus FutureEval.

Extends Metaculus's FallTemplateBot2026 (forecasting-tools) with:
- Trimmed log-odds pooling with [0.03, 0.97] tail-risk protection for binary questions
- Trimmed log-odds pooling with probability floors for multiple-choice questions
- Proper probability-space linear mixture CDF pooling respecting open/closed bounds for numeric & date questions
- Zero-cost deterministic quantitative calibration checklists injected before LLM reasoning
- Per-run top-level question and LLM/research reservation guardrails (`BudgetTracker`) designed for free proxy credit budgets

License: MIT (100% open-source).
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import dotenv

from bot_helpers import (
    check_environment,
    print_run_summary_banner,
    print_startup_banner,
    silence_noisy_dependencies,
)

silence_noisy_dependencies()

from forecasting_tools import (  # noqa: E402
    BinaryQuestion,
    DateQuestion,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOption,
    PredictedOptionList,
    PredictionTypes,
    ReasonedPrediction,
    clean_indents,
)

from main import FallTemplateBot2026  # noqa: E402
from quant_engine import (  # noqa: E402
    clamp_prob,
    combine_numeric_cdfs,
    deterministic_prior_hint,
    pool_multiple_choice_probs,
    trimmed_log_odds_pool,
)

logger = logging.getLogger(__name__)


class BudgetExceededError(RuntimeError):
    """Raised when a run hits its configured LLM-call or question budget cap."""


@dataclass
class BudgetTracker:
    """Hard per-run guardrail preventing runaway token spend on free proxy credits."""

    max_llm_calls: int = 80
    max_questions: int = 10
    llm_calls: int = 0
    questions_seen: int = 0

    def reserve_llm_call(self, n: int = 1) -> None:
        if n <= 0:
            raise ValueError("Reservation count n must be positive")
        if self.llm_calls + n > self.max_llm_calls:
            raise BudgetExceededError(
                f"LLM call budget cap reached ({self.llm_calls}/{self.max_llm_calls})."
            )
        self.llm_calls += n

    def reserve_question(self) -> None:
        if self.questions_seen + 1 > self.max_questions:
            raise BudgetExceededError(
                f"Question budget cap reached ({self.questions_seen}/{self.max_questions})."
            )
        self.questions_seen += 1


class TriHarnessBot(FallTemplateBot2026):
    """Quantitatively calibrated, outlier-resistant ensemble bot built on forecasting-tools."""

    def __init__(
        self,
        *args: Any,
        binary_trim_fraction: float = 0.20,
        binary_extremize_k: float = 0.85,
        binary_clamp_lo: float = 0.03,
        binary_clamp_hi: float = 0.97,
        mc_option_floor: float = 0.01,
        budget: BudgetTracker | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.binary_trim_fraction = binary_trim_fraction
        self.binary_extremize_k = binary_extremize_k
        self.binary_clamp_lo = binary_clamp_lo
        self.binary_clamp_hi = binary_clamp_hi
        self.mc_option_floor = mc_option_floor
        self.budget = budget or BudgetTracker()

    async def _aggregate_predictions(
        self,
        predictions: list[PredictionTypes],
        question: MetaculusQuestion,
    ) -> PredictionTypes:
        """Aggregate ensemble samples with proper outlier-resistant scoring rules."""
        if not predictions:
            raise ValueError("Cannot aggregate empty list of predictions")

        if isinstance(question, BinaryQuestion):
            probs = [float(p) for p in predictions]  # type: ignore[arg-type]
            pooled = trimmed_log_odds_pool(
                probs,
                trim_fraction=self.binary_trim_fraction,
                extremize_k=self.binary_extremize_k,
                lo=self.binary_clamp_lo,
                hi=self.binary_clamp_hi,
            )
            logger.info(
                "TriHarness binary pool for %s: samples=%s -> %.4f",
                question.page_url,
                [round(x, 4) for x in probs],
                pooled,
            )
            return pooled

        if isinstance(question, MultipleChoiceQuestion):
            option_dicts = [
                pred.to_dict()  # type: ignore[union-attr]
                for pred in predictions
            ]
            pooled_map = pool_multiple_choice_probs(
                option_dicts,
                trim_fraction=self.binary_trim_fraction,
                floor=self.mc_option_floor,
            )
            ordered_names = [
                opt.option_name
                for opt in predictions[0].predicted_options  # type: ignore[union-attr]
            ]
            return PredictedOptionList(
                predicted_options=[
                    PredictedOption(option_name=name, probability=pooled_map[name])
                    for name in ordered_names
                ]
            )

        if isinstance(question, (NumericQuestion, DateQuestion)):
            dist_preds: list[NumericDistribution] = list(predictions)  # type: ignore[arg-type]
            cdfs = [pred.get_cdf() for pred in dist_preds]
            x_axis = [pt.value for pt in cdfs[0]]
            for cdf in cdfs[1:]:
                if len(cdf) != len(x_axis) or any(
                    cdf[i].value != x_axis[i] for i in range(len(x_axis))
                ):
                    raise ValueError("CDF x-axis mismatch across ensemble samples")

            y_matrix = [[pt.percentile for pt in cdf] for cdf in cdfs]
            pooled_y = combine_numeric_cdfs(
                y_matrix,
                open_lower_bound=question.open_lower_bound,
                open_upper_bound=question.open_upper_bound,
            )
            pooled_percentiles = [
                Percentile(value=x, percentile=y)
                for x, y in zip(x_axis, pooled_y)
            ]
            return NumericDistribution.from_question(
                pooled_percentiles,
                question,
                standardize_cdf=True,
            )

        return await super()._aggregate_predictions(predictions, question)

    async def run_research(self, question: MetaculusQuestion) -> str:
        """Enforce question and research-call budget caps before running search/research."""
        self.budget.reserve_question()
        researcher = self.get_llm("researcher")
        if researcher and researcher not in {"None", "no_research"}:
            self.budget.reserve_llm_call(1)
        return await super().run_research(question)

    def _quant_brief_for_question(self, question: MetaculusQuestion) -> str:
        close_time = getattr(question, "close_time", None)
        return deterministic_prior_hint(
            question_text=question.question_text,
            resolution_criteria=question.resolution_criteria or "",
            close_time=close_time,
        )

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        self.budget.reserve_llm_call(2)  # 1 forecaster + 1 parser pass
        quant_brief = self._quant_brief_for_question(question)
        prompt = clean_indents(
            f"""
            You are a disciplined superforecaster competing on strict proper log-score rules.

            Question:
            {question.question_text}

            Background:
            {question.background_info}

            Resolution Criteria (not yet satisfied):
            {question.resolution_criteria}

            {question.fine_print}

            {quant_brief}

            Research Summary:
            {research}

            Today is {datetime.now(timezone.utc).strftime("%Y-%m-%d")} UTC.

            Structured Forecasting Steps:
            (a) Outside view & historical base rate for this reference class over the exact remaining horizon.
            (b) Status quo outcome if current trajectory holds.
            (c) Inside-view evidence that pushes probability UP vs DOWN (explicitly weigh source reliability).
            (d) Pre-mortem: what concrete shock would make your initial lean wrong?
            (e) Final calibrated probability reflecting genuine uncertainty (avoid overconfident <3% or >97% unless mechanically locked).
            {self._get_conditional_disclaimer_if_necessary(question)}

            End with: "Probability: ZZ%", 0-100
            """
        )
        res = await self._binary_prompt_to_forecast(question, prompt)
        res.prediction_value = clamp_prob(
            res.prediction_value, lo=self.binary_clamp_lo, hi=self.binary_clamp_hi
        )
        return res

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        self.budget.reserve_llm_call(2)
        quant_brief = self._quant_brief_for_question(question)
        enriched_research = f"{quant_brief}\n\n{research}".strip()
        return await super()._run_forecast_on_multiple_choice(question, enriched_research)

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        self.budget.reserve_llm_call(2)
        quant_brief = self._quant_brief_for_question(question)
        enriched_research = f"{quant_brief}\n\n{research}".strip()
        return await super()._run_forecast_on_numeric(question, enriched_research)

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        self.budget.reserve_llm_call(2)
        quant_brief = self._quant_brief_for_question(question)
        enriched_research = f"{quant_brief}\n\n{research}".strip()
        return await super()._run_forecast_on_date(question, enriched_research)


def build_deterministic_baseline_prediction(
    question: MetaculusQuestion,
) -> tuple[Any, str]:
    """Build a zero-cost calibrated baseline prediction for smoke tests & offline validation.

    Produces a valid Metaculus API prediction object for Binary, MultipleChoice, Numeric,
    or Date questions without requiring any LLM API key.
    """
    quant_brief = deterministic_prior_hint(
        question_text=question.question_text,
        resolution_criteria=question.resolution_criteria or "",
        close_time=getattr(question, "close_time", None),
    )

    if isinstance(question, BinaryQuestion):
        prob = 0.50
        rationale = (
            "[TriHarness Deterministic Calibration Baseline — $0 Smoke Test]\n"
            f"{quant_brief}\n"
            "No live LLM credit key was active for this smoke-test run; submitting "
            "maximum-entropy neutral prior (50.0%) clamped inside [3%, 97%]."
        )
        return prob, rationale

    if isinstance(question, MultipleChoiceQuestion):
        n = len(question.options)
        if n == 0:
            raise ValueError("MultipleChoiceQuestion has no options")
        base_map = {opt: 1.0 / n for opt in question.options}
        pooled = pool_multiple_choice_probs([base_map], floor=0.01)
        pred = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name=opt, probability=pooled[opt])
                for opt in question.options
            ]
        )
        rationale = (
            "[TriHarness Deterministic Calibration Baseline — $0 Smoke Test]\n"
            f"{quant_brief}\n"
            f"Submitting calibrated uniform prior across {n} options."
        )
        return pred, rationale

    if isinstance(question, (NumericQuestion, DateQuestion)):
        lo_val = (
            question.lower_bound.timestamp()
            if isinstance(question, DateQuestion)
            else float(question.lower_bound)
        )
        hi_val = (
            question.upper_bound.timestamp()
            if isinstance(question, DateQuestion)
            else float(question.upper_bound)
        )
        span = hi_val - lo_val
        if span <= 0:
            raise ValueError(f"Invalid bounds: lower={lo_val}, upper={hi_val}")
        target_fracs = [0.10, 0.20, 0.40, 0.60, 0.80, 0.90]
        percentiles = [
            Percentile(percentile=q, value=lo_val + q * span)
            for q in target_fracs
        ]
        dist = NumericDistribution.from_question(
            percentiles, question, standardize_cdf=True
        )
        rationale = (
            "[TriHarness Deterministic Calibration Baseline — $0 Smoke Test]\n"
            f"{quant_brief}\n"
            "Submitting wide, strictly monotonic baseline CDF spanning [lower_bound, upper_bound]."
        )
        return dist, rationale

    raise TypeError(f"Unsupported question type for deterministic baseline: {type(question).__name__}")


def load_optional_env_file(env_file: str | None) -> bool:
    """Load an explicit env file without echoing its contents."""
    if env_file:
        path = Path(env_file)
        if path.is_file():
            dotenv.load_dotenv(dotenv_path=path, override=False)
            return True
        return False
    dotenv.load_dotenv(override=False)
    return False


def build_default_llms() -> dict[str, Any]:
    """Select free-credit-friendly OpenRouter/OpenAI/Anthropic models from environment."""
    if os.getenv("OPENROUTER_API_KEY"):
        return {
            "default": GeneralLlm(
                model="openrouter/openai/gpt-4.1-mini",
                temperature=0.3,
                timeout=45,
                allowed_tries=2,
            ),
            "parser": "openrouter/openai/gpt-4.1-mini",
            "summarizer": "openrouter/openai/gpt-4.1-mini",
            "researcher": (
                "asknews/news-summaries"
                if os.getenv("ASKNEWS_CLIENT_ID") and os.getenv("ASKNEWS_SECRET")
                else "keenable"
            ),
        }
    return {}


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Run TriHarness open-source forecasting bot (defaults to safe --dry-run)."
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["tournament", "metaculus_cup", "test_questions"],
        default="test_questions",
        help="Target tournament (default: test_questions).",
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Actually publish forecasts to Metaculus (default is dry-run).",
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=3,
        help="Hard cap on questions processed in one run (default: 3).",
    )
    parser.add_argument(
        "--max-llm-calls",
        type=int,
        default=120,
        help="Hard cap on top-level bot LLM/research reservations in one run (default: 120).",
    )
    parser.add_argument(
        "--predictions-per-report",
        type=int,
        default=5,
        help="Ensemble samples per question for trimmed log-odds pooling (default: 5).",
    )
    parser.add_argument(
        "--env-file",
        type=str,
        default=None,
        help="Optional path to chmod 0600 env file containing METACULUS_TOKEN & LLM key.",
    )
    args = parser.parse_args()

    load_optional_env_file(args.env_file)
    check_environment(strict=True)

    run_mode: Literal["tournament", "metaculus_cup", "test_questions"] = args.mode
    will_publish = bool(args.publish)
    print_startup_banner(run_mode, will_publish=will_publish)

    llms = build_default_llms()
    bot_kwargs: dict[str, Any] = {
        "research_reports_per_question": 1,
        "predictions_per_research_report": args.predictions_per_report,
        "use_research_summary_to_forecast": False,
        "publish_reports_to_metaculus": will_publish,
        "folder_to_save_reports_to": None,
        "skip_previously_forecasted_questions": run_mode != "test_questions",
        "extra_metadata_in_explanation": True,
        "budget": BudgetTracker(
            max_llm_calls=args.max_llm_calls,
            max_questions=args.max_questions,
        ),
    }
    if llms:
        bot_kwargs["llms"] = llms

    bot = TriHarnessBot(**bot_kwargs)
    client = MetaculusClient()

    if run_mode == "test_questions":
        questions = client.get_all_open_questions_from_tournament("bot-testing-area")
        questions = questions[: args.max_questions]
        reports = asyncio.run(bot.forecast_questions(questions, return_exceptions=True))
        tourney_url = "https://www.metaculus.com/tournament/bot-testing-area/"
    elif run_mode == "metaculus_cup":
        questions = client.get_all_open_questions_from_tournament(
            client.CURRENT_METACULUS_CUP_ID
        )
        questions = questions[: args.max_questions]
        reports = asyncio.run(bot.forecast_questions(questions, return_exceptions=True))
        tourney_url = "https://www.metaculus.com/tournament/metaculus-cup-fall-2026/"
    else:
        q_main = client.get_all_open_questions_from_tournament(
            client.CURRENT_AI_COMPETITION_ID
        )
        q_mini = client.get_all_open_questions_from_tournament(
            client.CURRENT_MINIBENCH_ID
        )
        questions = (q_main + q_mini)[: args.max_questions]
        reports = asyncio.run(bot.forecast_questions(questions, return_exceptions=True))
        tourney_url = "https://www.metaculus.com/tournament/fall-futureeval-2026/"

    bot.log_report_summary(reports)
    print_run_summary_banner(
        reports, will_publish=will_publish, tournament_url=tourney_url
    )
    failed = [r for r in reports if isinstance(r, BaseException)]
    if reports and len(failed) == len(reports):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
