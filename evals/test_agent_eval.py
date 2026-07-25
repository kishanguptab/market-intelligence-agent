"""LangSmith offline evaluation for the market intelligence agent."""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langsmith import Client
from langsmith.evaluation import EvaluationResult, evaluate
from langsmith.schemas import Example, Run
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.llm import create_chat_llm, validate_llm_credentials  # noqa: E402
from agent.market_agent import run_market_analysis  # noqa: E402
from tools.market_data import collect_ground_truth  # noqa: E402

load_dotenv()

logger = logging.getLogger(__name__)

DATASET_NAME = "market-intelligence-agent-eval"
REQUIRED_MARKDOWN_HEADERS = (
    "## Executive Summary",
    "## Quantitative Breakdown",
    "## Strategic Marketing Implications",
)

EVAL_EXAMPLES: list[dict[str, Any]] = [
    {
        "inputs": {"tickers": ["WMT", "TGT"]},
        "outputs": {
            "metadata": {
                "sector": "retail",
                "competitor_set": "big-box-retail",
                "notes": "Expect cross-retail positioning insights.",
            }
        },
    },
    {
        "inputs": {"tickers": ["AMZN", "WMT"]},
        "outputs": {
            "metadata": {
                "sector": "retail/ecommerce",
                "competitor_set": "omnichannel",
                "notes": "Expect ecommerce vs brick-and-mortar framing.",
            }
        },
    },
]


class FactualAccuracyGrade(BaseModel):
    """Structured output for the factual-accuracy LLM judge."""

    score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="1.0 if all cited numbers match ground truth; 0.0 if hallucinated.",
    )
    reasoning: str = Field(..., description="Brief justification for the score.")


class StrategicActionabilityGrade(BaseModel):
    """Structured output for the strategic-actionability LLM judge."""

    score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="1.0 if advice is concrete and actionable; 0.0 if only price regurgitation.",
    )
    reasoning: str = Field(..., description="Brief justification for the score.")


def _get_report_text(run: Run, example: Example) -> str:
    """Extract the agent's Markdown report from a LangSmith run."""
    outputs = run.outputs or {}
    if isinstance(outputs.get("output"), str):
        return outputs["output"]
    if isinstance(outputs.get("report"), str):
        return outputs["report"]
    reference = example.outputs or {}
    if isinstance(reference.get("report"), str):
        return reference["report"]
    return ""


def _get_tickers(example: Example) -> list[str]:
    inputs = example.inputs or {}
    tickers = inputs.get("tickers", [])
    if not isinstance(tickers, list):
        raise ValueError("Example inputs must include a 'tickers' list.")
    return [str(ticker).upper() for ticker in tickers]


def create_or_update_dataset(client: Client, dataset_name: str = DATASET_NAME) -> str:
    """Create a LangSmith dataset (or refresh examples) for offline evaluation."""
    try:
        dataset = client.read_dataset(dataset_name=dataset_name)
        logger.info("Using existing dataset: %s", dataset_name)
    except Exception:
        dataset = client.create_dataset(
            dataset_name=dataset_name,
            description="Competitor market intelligence agent evaluation set.",
        )
        logger.info("Created dataset: %s", dataset_name)

    for example in EVAL_EXAMPLES:
        client.create_example(
            inputs=example["inputs"],
            outputs=example["outputs"],
            dataset_id=dataset.id,
        )

    return dataset_name


def format_compliance_evaluator(run: Run, example: Example) -> dict[str, Any]:
    """Heuristic evaluator: verify required Markdown section headers are present."""
    report = _get_report_text(run, example)
    missing_headers = [header for header in REQUIRED_MARKDOWN_HEADERS if header not in report]
    score = 1.0 if not missing_headers else 0.0

    return {
        "key": "format_compliance",
        "score": score,
        "comment": (
            "All required Markdown headers present."
            if score == 1.0
            else f"Missing headers: {', '.join(missing_headers)}"
        ),
    }


def factual_accuracy_evaluator(run: Run, example: Example) -> EvaluationResult:
    """LLM-as-judge evaluator for numeric fidelity against yfinance ground truth."""
    report = _get_report_text(run, example)
    tickers = _get_tickers(example)
    ground_truth = collect_ground_truth(tickers)

    judge_llm = create_chat_llm(temperature=0.0, timeout=90).with_structured_output(
        FactualAccuracyGrade
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a strict financial fact-checker. Compare the analyst report "
                "against the ground-truth JSON from yfinance tool calls. "
                "Score 1.0 only if every numeric claim in the report (prices, % changes, "
                "market cap, forward P/E) matches the ground truth within reasonable rounding "
                "(±0.5% for percentages, ±1% for large market-cap figures). "
                "Score 0.0 if any number is invented, materially wrong, or unsupported.",
            ),
            (
                "human",
                "Ground truth JSON:\n{ground_truth}\n\nAnalyst report:\n{report}",
            ),
        ]
    )

    try:
        grade = (prompt | judge_llm).invoke(
            {
                "ground_truth": json.dumps(ground_truth, indent=2),
                "report": report,
            }
        )
        return EvaluationResult(
            key="factual_accuracy",
            score=grade.score,
            comment=grade.reasoning,
        )
    except Exception as exc:
        logger.warning("Factual accuracy evaluator failed: %s", exc)
        return EvaluationResult(
            key="factual_accuracy",
            score=0.0,
            comment=f"Evaluator error: {exc}",
        )


def strategic_actionability_evaluator(run: Run, example: Example) -> EvaluationResult:
    """LLM-as-judge evaluator for actionable marketing/business recommendations."""
    report = _get_report_text(run, example)
    metadata = (example.outputs or {}).get("metadata", {})

    judge_llm = create_chat_llm(temperature=0.0, timeout=90).with_structured_output(
        StrategicActionabilityGrade
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You evaluate strategic marketing memos. Score from 0.0 to 1.0 based on whether "
                "the 'Strategic Marketing Implications' section (and overall report) offers "
                "concrete, actionable business/marketing guidance (campaign ideas, positioning, "
                "budget allocation, channel strategy, competitive response). "
                "Score near 0.0 if the output only restates stock prices without strategic insight.",
            ),
            (
                "human",
                "Evaluation context metadata:\n{metadata}\n\nAnalyst report:\n{report}",
            ),
        ]
    )

    try:
        grade = (prompt | judge_llm).invoke(
            {
                "metadata": json.dumps(metadata, indent=2),
                "report": report,
            }
        )
        return EvaluationResult(
            key="strategic_actionability",
            score=grade.score,
            comment=grade.reasoning,
        )
    except Exception as exc:
        logger.warning("Strategic actionability evaluator failed: %s", exc)
        return EvaluationResult(
            key="strategic_actionability",
            score=0.0,
            comment=f"Evaluator error: {exc}",
        )


def agent_target(inputs: dict[str, Any]) -> dict[str, str]:
    """Target function passed to LangSmith evaluate() — runs the full agent pipeline."""
    tickers = inputs.get("tickers", [])
    if not isinstance(tickers, list) or not tickers:
        raise ValueError("inputs must contain a non-empty 'tickers' list.")

    try:
        report = run_market_analysis(tickers)
    except Exception as exc:
        logger.exception("Agent target failed for tickers=%s", tickers)
        report = f"# Evaluation Error\n\nAgent execution failed: {exc}"

    return {"output": report}


def run_evaluation(
    *,
    dataset_name: str = DATASET_NAME,
    experiment_prefix: str = "market-intel",
    max_concurrency: int = 1,
) -> Any:
    """Execute LangSmith evaluate() with all custom evaluators."""
    if not os.getenv("LANGCHAIN_API_KEY"):
        raise EnvironmentError(
            "LANGCHAIN_API_KEY is not set. Add your LangSmith key to .env."
        )
    validate_llm_credentials()

    client = Client()
    create_or_update_dataset(client, dataset_name=dataset_name)

    return evaluate(
        agent_target,
        data=dataset_name,
        evaluators=[
            format_compliance_evaluator,
            factual_accuracy_evaluator,
            strategic_actionability_evaluator,
        ],
        experiment_prefix=experiment_prefix,
        max_concurrency=max_concurrency,
        client=client,
        metadata={"agent": "market-intelligence", "framework": "langgraph"},
    )


def main() -> None:
    """Run the full LangSmith evaluation suite."""
    logging.basicConfig(level=logging.INFO)
    results = run_evaluation()
    print("\nEvaluation complete.")
    print(results)


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# Pytest unit tests (no API keys required for format compliance)
# ---------------------------------------------------------------------------


class _MockRun:
    """Lightweight stand-in for langsmith.schemas.Run in unit tests."""

    def __init__(self, outputs: dict[str, str]) -> None:
        self.outputs = outputs


class _MockExample:
    """Lightweight stand-in for langsmith.schemas.Example in unit tests."""

    def __init__(self, inputs: dict[str, list[str]], outputs: dict[str, object]) -> None:
        self.inputs = inputs
        self.outputs = outputs


def test_format_compliance_evaluator_passes_valid_report() -> None:
    """Heuristic evaluator should pass reports with all required headers."""
    report = (
        "## Executive Summary\nRetail peers moved modestly.\n\n"
        "## Quantitative Breakdown\nWMT +1.2% WoW.\n\n"
        "## Strategic Marketing Implications\nIncrease value messaging."
    )
    run = _MockRun(outputs={"output": report})
    example = _MockExample(inputs={"tickers": ["WMT"]}, outputs={})

    result = format_compliance_evaluator(run, example)  # type: ignore[arg-type]
    assert result["score"] == 1.0


def test_format_compliance_evaluator_fails_missing_header() -> None:
    """Heuristic evaluator should fail when a required header is absent."""
    report = "## Executive Summary\nOnly one section present."
    run = _MockRun(outputs={"output": report})
    example = _MockExample(inputs={"tickers": ["WMT"]}, outputs={})

    result = format_compliance_evaluator(run, example)  # type: ignore[arg-type]
    assert result["score"] == 0.0
