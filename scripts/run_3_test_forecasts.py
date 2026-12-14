"""Place (or dry-run) 3 practice forecasts in Metaculus `bot-testing-area`.

Used to satisfy the >= 3 practice forecast prerequisite for Metaculus FutureEval
free LLM credit applications once METACULUS_TOKEN is saved.

Safety defaults:
- Defaults to --dry-run (fetches live public open questions from `bot-testing-area`
  and runs full validation without publishing anything or needing any secret).
- Requires explicit --publish + METACULUS_TOKEN to submit forecasts.
- Never prints or logs secret token values.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bot_helpers import silence_noisy_dependencies  # noqa: E402

silence_noisy_dependencies()

from forecasting_tools import (  # noqa: E402
    BinaryQuestion,
    DateQuestion,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    PredictedOptionList,
)

from triharness_bot import (  # noqa: E402
    BudgetTracker,
    TriHarnessBot,
    build_default_llms,
    build_deterministic_baseline_prediction,
    load_optional_env_file,
)

DEFAULT_SECRET_ENV = os.getenv("METACULUS_ENV_FILE", ".env")
SUPPORTED_TYPES = {"binary", "multiple_choice", "numeric", "date"}


def _fetch_public_testing_posts(limit: int = 12) -> list[dict[str, Any]]:
    resp = requests.get(
        "https://www.metaculus.com/api/posts/",
        params={"tournaments": "bot-testing-area", "statuses": "open", "limit": limit},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json().get("results", [])


def _offline_fixture_questions() -> list[MetaculusQuestion]:
    now = datetime.now(timezone.utc)
    return [
        BinaryQuestion(
            question_text="Will the practice binary calibration check pass?",
            page_url="https://www.metaculus.com/questions/999001/",
            id_of_question=999001,
            id_of_post=999001,
            background_info="Offline fixture binary question.",
            resolution_criteria="Resolves Yes if calibration smoke test succeeds.",
            fine_print="",
            close_time=now,
        ),
        MultipleChoiceQuestion(
            question_text="Which calibration tier will hold?",
            page_url="https://www.metaculus.com/questions/999002/",
            id_of_question=999002,
            id_of_post=999002,
            background_info="Offline fixture multiple-choice question.",
            resolution_criteria="Resolves to the observed tier.",
            fine_print="",
            options=["Tier A", "Tier B", "Tier C"],
            close_time=now,
        ),
        NumericQuestion(
            question_text="What will the offline numeric index equal?",
            page_url="https://www.metaculus.com/questions/999003/",
            id_of_question=999003,
            id_of_post=999003,
            background_info="Offline fixture numeric question.",
            resolution_criteria="Resolves to reported value between 0 and 100.",
            fine_print="",
            lower_bound=0.0,
            upper_bound=100.0,
            open_lower_bound=True,
            open_upper_bound=True,
            unit_of_measure="points",
            close_time=now,
        ),
    ]


def _post_json_to_question(post: dict[str, Any]) -> MetaculusQuestion | None:
    q = post.get("question")
    if not isinstance(q, dict):
        return None
    qtype = q.get("type")
    if qtype not in SUPPORTED_TYPES:
        return None
    post_id = int(post["id"])
    qid = int(q["id"])
    url = f"https://www.metaculus.com/questions/{post_id}/"
    title = str(post.get("title") or q.get("title") or "")
    bg = str(q.get("description") or "")
    rc = str(q.get("resolution_criteria") or "")
    fp = str(q.get("fine_print") or "")
    scaling = q.get("scaling") or {}

    if qtype == "binary":
        return BinaryQuestion(
            question_text=title,
            page_url=url,
            id_of_question=qid,
            id_of_post=post_id,
            background_info=bg,
            resolution_criteria=rc,
            fine_print=fp,
        )
    if qtype == "multiple_choice":
        opts = [str(o) for o in (q.get("options") or [])]
        if len(opts) < 2:
            return None
        return MultipleChoiceQuestion(
            question_text=title,
            page_url=url,
            id_of_question=qid,
            id_of_post=post_id,
            background_info=bg,
            resolution_criteria=rc,
            fine_print=fp,
            options=opts,
        )
    if qtype == "numeric":
        lo = scaling.get("range_min")
        hi = scaling.get("range_max")
        if lo is None or hi is None:
            return None
        return NumericQuestion(
            question_text=title,
            page_url=url,
            id_of_question=qid,
            id_of_post=post_id,
            background_info=bg,
            resolution_criteria=rc,
            fine_print=fp,
            lower_bound=float(lo),
            upper_bound=float(hi),
            open_lower_bound=bool(q.get("open_lower_bound", True)),
            open_upper_bound=bool(q.get("open_upper_bound", True)),
            zero_point=scaling.get("zero_point"),
            unit_of_measure=str(q.get("unit") or ""),
        )
    if qtype == "date":
        lo = scaling.get("range_min")
        hi = scaling.get("range_max")
        if lo is None or hi is None:
            return None
        return DateQuestion(
            question_text=title,
            page_url=url,
            id_of_question=qid,
            id_of_post=post_id,
            background_info=bg,
            resolution_criteria=rc,
            fine_print=fp,
            lower_bound=datetime.fromtimestamp(float(lo), tz=timezone.utc),
            upper_bound=datetime.fromtimestamp(float(hi), tz=timezone.utc),
            open_lower_bound=bool(q.get("open_lower_bound", True)),
            open_upper_bound=bool(q.get("open_upper_bound", True)),
        )
    return None


def _has_llm_key() -> bool:
    return any(bool(os.getenv(k, "").strip()) for k in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"))


def _publish_deterministic_prediction(
    client: MetaculusClient, question: MetaculusQuestion, prediction: Any, rationale: str
) -> None:
    if question.id_of_question is None or question.id_of_post is None:
        raise ValueError("Question missing Metaculus IDs")
    if isinstance(question, BinaryQuestion):
        client.post_binary_question_prediction(question.id_of_question, float(prediction))
    elif isinstance(question, MultipleChoiceQuestion):
        assert isinstance(prediction, PredictedOptionList)
        client.post_multiple_choice_question_prediction(question.id_of_question, prediction.to_dict())
    elif isinstance(question, (NumericQuestion, DateQuestion)):
        assert isinstance(prediction, NumericDistribution)
        client.post_numeric_question_prediction(question.id_of_question, [pt.percentile for pt in prediction.get_cdf()])
    else:
        raise TypeError(f"Unsupported type: {type(question).__name__}")
    client.post_question_comment(question.id_of_post, rationale, is_private=True)


def run_practice_forecasts(
    *,
    count: int = 3,
    publish: bool = False,
    allow_quant_fallback: bool = False,
    offline_fixture: bool = False,
    env_file: str | None = None,
) -> dict[str, Any]:
    if count <= 0:
        raise ValueError(f"count must be a positive integer (got {count}).")
    if offline_fixture and publish:
        raise ValueError("Cannot combine --offline-fixture with --publish (synthetic fixtures must never be submitted).")
    if env_file:
        load_optional_env_file(env_file)
    elif Path(DEFAULT_SECRET_ENV).is_file():
        try:
            load_optional_env_file(DEFAULT_SECRET_ENV)
        except OSError:
            pass
    has_token, has_llm = bool(os.getenv("METACULUS_TOKEN", "").strip()), _has_llm_key()
    if publish and not has_token:
        raise RuntimeError(f"Cannot --publish without METACULUS_TOKEN. Save METACULUS_TOKEN=... to {DEFAULT_SECRET_ENV} (chmod 0600) or pass --env-file.")

    if offline_fixture:
        questions, source = _offline_fixture_questions()[:count], "offline_fixture"
    elif publish:
        client = MetaculusClient()
        all_open = client.get_all_open_questions_from_tournament("bot-testing-area")
        questions = [q for q in all_open if isinstance(q, (BinaryQuestion, MultipleChoiceQuestion, NumericQuestion, DateQuestion))][:count]
        source = "metaculus_authenticated_client"
    else:
        questions = [q for post in _fetch_public_testing_posts(limit=max(12, count * 4)) if (q := _post_json_to_question(post)) is not None][:count]
        source = "metaculus_public_api_read_only"
    if not questions:
        raise RuntimeError("No supported open questions found in bot-testing-area.")

    if publish and has_llm and not allow_quant_fallback:
        llms = build_default_llms()
        bot_kwargs: dict[str, Any] = {
            "research_reports_per_question": 1, "predictions_per_research_report": 3,
            "use_research_summary_to_forecast": False, "publish_reports_to_metaculus": True,
            "skip_previously_forecasted_questions": False,
            "budget": BudgetTracker(max_llm_calls=count * 10, max_questions=count),
        }
        if llms:
            bot_kwargs["llms"] = llms
        reports = asyncio.run(TriHarnessBot(**bot_kwargs).forecast_questions(questions, return_exceptions=True))
        items, published_ok, failed_n = [], 0, 0
        for q, rep in zip(questions, reports):
            if isinstance(rep, BaseException):
                failed_n += 1
                items.append({"url": q.page_url, "type": type(q).__name__, "status": f"error: {rep}"})
            else:
                published_ok += 1
                items.append({"url": q.page_url, "type": type(q).__name__, "status": "published_llm"})
        return {
            "mode": "publish_llm", "source": source, "requested_count": count,
            "count": len(items), "published_count": published_ok, "failed_count": failed_n,
            "success": failed_n == 0 and published_ok == count, "results": items,
        }

    if publish and not has_llm and not allow_quant_fallback:
        raise RuntimeError("No LLM API key found (OPENROUTER_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY). Pass --allow-quant-fallback to publish 3 deterministic smoke-test forecasts.")

    client = MetaculusClient() if publish else None
    summary_items: list[dict[str, Any]] = []
    for q in questions:
        pred, rationale = build_deterministic_baseline_prediction(q)
        if isinstance(pred, float):
            preview: Any = round(pred, 4)
        elif isinstance(pred, PredictedOptionList):
            preview = {k: round(v, 4) for k, v in pred.to_dict().items()}
        elif isinstance(pred, NumericDistribution):
            cdf = pred.get_cdf()
            preview = {
                "cdf_points": len(cdf), "cdf_min": round(cdf[0].percentile, 5), "cdf_max": round(cdf[-1].percentile, 5),
                "strictly_increasing": all(cdf[i].percentile < cdf[i + 1].percentile for i in range(len(cdf) - 1)),
            }
        else:
            preview = str(pred)
        if publish and client is not None:
            _publish_deterministic_prediction(client, q, pred, rationale)
            status = "published_quant_smoke"
        else:
            status = "validated_dry_run"
        summary_items.append({"post_id": q.id_of_post, "url": q.page_url, "type": type(q).__name__, "title": q.question_text[:90], "prediction_preview": preview, "status": status})

    published_n = len(summary_items) if publish else 0
    return {
        "mode": "publish_quant_smoke" if publish else "dry_run", "source": source, "requested_count": count,
        "count": len(summary_items), "published_count": published_n, "failed_count": 0,
        "success": (published_n == count) if publish else (len(summary_items) == count), "results": summary_items,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate or publish 3 practice forecasts in Metaculus bot-testing-area.")
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--publish", action="store_true", help="Submit forecasts to Metaculus (default is safe read-only dry-run).")
    parser.add_argument("--allow-quant-fallback", action="store_true", help="Allow deterministic calibrated smoke-test forecasts if no LLM key is set yet.")
    parser.add_argument("--offline-fixture", action="store_true", help="Use local synthetic question fixtures instead of querying Metaculus API.")
    parser.add_argument("--env-file", type=str, default=None, help=f"Optional env file path (auto-checked: {DEFAULT_SECRET_ENV}).")
    args = parser.parse_args()
    try:
        out = run_practice_forecasts(count=args.count, publish=args.publish, allow_quant_fallback=args.allow_quant_fallback, offline_fixture=args.offline_fixture, env_file=args.env_file)
    except Exception as exc:
        print(f"[run_3_test_forecasts] {exc}", file=sys.stderr)
        return 2
    print(json.dumps(out, indent=2))
    return 0 if out.get("success", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
