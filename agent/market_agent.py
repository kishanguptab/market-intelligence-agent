"""LangGraph market intelligence agent."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv()

from agent.llm import create_chat_llm, validate_llm_credentials  # noqa: E402
from tools.market_data import MARKET_DATA_TOOLS  # noqa: E402

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are an expert Strategic Business Analyst. Your job is to fetch weekly "
    "market performance for given competitor stock tickers, analyze the data, and "
    "write an Executive Market Brief. You must output exactly in Markdown format "
    "with three sections: 'Executive Summary', 'Quantitative Breakdown', and "
    "'Strategic Marketing Implications'.\n\n"
    "Use the available tools to retrieve live market data before writing your report. "
    "Cite specific numbers from the tool outputs (closing prices, % changes, market "
    "cap, forward P/E). Do not invent figures.\n\n"
    "Format your response with these exact headers:\n"
    "## Executive Summary\n"
    "## Quantitative Breakdown\n"
    "## Strategic Marketing Implications"
)


class CompetitorAnalysisRequest(BaseModel):
    """Validated request payload for market analysis."""

    tickers: list[str] = Field(
        ...,
        description="List of competitor stock tickers to analyze.",
        min_length=1,
    )

    @field_validator("tickers")
    @classmethod
    def normalize_tickers(cls, value: list[str]) -> list[str]:
        normalized = [ticker.strip().upper() for ticker in value if ticker.strip()]
        if not normalized:
            raise ValueError("At least one non-empty ticker is required.")
        return normalized


def create_market_agent(
    *,
    model_name: Optional[str] = None,
    temperature: float = 0.0,
    request_timeout: int = 300,
    max_retries: int = 2,
) -> Any:
    """Create a LangGraph ReAct agent with market data tools."""
    llm = create_chat_llm(
        model=model_name,
        temperature=temperature,
        timeout=request_timeout,
        max_retries=max_retries,
    )
    return create_react_agent(
        model=llm,
        tools=MARKET_DATA_TOOLS,
        prompt=SYSTEM_PROMPT,
    )


def _extract_final_report(messages: list[Any]) -> str:
    """Return the last AI message content from the agent state."""
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            content = message.content
            if isinstance(content, str) and content.strip():
                return content
            if isinstance(content, list):
                text_parts = [
                    block.get("text", "")
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text"
                ]
                combined = "\n".join(part for part in text_parts if part).strip()
                if combined:
                    return combined
    return ""


def run_market_analysis(
    tickers: list[str],
    *,
    model_name: Optional[str] = None,
    request_timeout: int = 300,
) -> str:
    """
    Execute the market intelligence agent for a list of competitor tickers.

    Returns the final Markdown Executive Market Brief.
    """
    request = CompetitorAnalysisRequest(tickers=tickers)
    agent_kwargs: dict[str, Any] = {"request_timeout": request_timeout}
    if model_name:
        agent_kwargs["model_name"] = model_name

    agent = create_market_agent(**agent_kwargs)

    user_prompt = (
        "Analyze the following competitor stock tickers and produce a complete "
        "Executive Market Brief in Markdown:\n"
        f"{', '.join(request.tickers)}\n\n"
        "For each ticker, call get_weekly_performance and get_company_info. "
        "Synthesize findings across competitors where relevant."
    )

    try:
        result = agent.invoke(
            {"messages": [HumanMessage(content=user_prompt)]},
            config={"recursion_limit": 25},
        )
    except Exception as exc:
        logger.exception("Agent execution failed")
        raise RuntimeError(f"Market analysis agent failed: {exc}") from exc

    report = _extract_final_report(result.get("messages", []))
    if not report:
        raise RuntimeError("Agent completed without producing a Markdown report.")
    return report


def main() -> None:
    """Run a sample competitor analysis from the command line."""
    logging.basicConfig(level=logging.INFO)

    validate_llm_credentials()

    competitors = ["WMT", "AMZN", "TGT"]
    print(f"Running market intelligence analysis for: {competitors}\n")
    report = run_market_analysis(competitors)
    print(report)


if __name__ == "__main__":
    main()
