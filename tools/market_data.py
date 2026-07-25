"""Market data tools backed by yfinance for the intelligence agent."""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

import pandas as pd
import yfinance as yf
from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)

YFINANCE_TIMEOUT_SECONDS = 30


class TickerInput(BaseModel):
    """Input schema for ticker-based market data tools."""

    ticker: str = Field(
        ...,
        description="Stock ticker symbol, e.g. 'WMT', 'AMZN', 'TGT'.",
        min_length=1,
        max_length=10,
    )

    @field_validator("ticker")
    @classmethod
    def normalize_ticker(cls, value: str) -> str:
        return value.strip().upper()


class WeeklyPerformanceResult(BaseModel):
    """Structured weekly performance payload returned by the tool."""

    ticker: str
    closing_prices: dict[str, float]
    week_over_week_pct_change: float
    latest_close: float
    period_start_close: float
    trading_days: int


class CompanyInfoResult(BaseModel):
    """Structured company fundamentals returned by the tool."""

    ticker: str
    market_cap: Optional[int]
    forward_pe: Optional[float]
    business_summary: str


def _fetch_price_history(ticker: str, period: str = "1mo") -> pd.DataFrame:
    """Fetch OHLCV history with graceful timeout and empty-data handling."""
    try:
        ticker_obj = yf.Ticker(ticker)
        history = ticker_obj.history(period=period, timeout=YFINANCE_TIMEOUT_SECONDS)
    except Exception as exc:
        logger.warning("yfinance history request failed for %s: %s", ticker, exc)
        raise RuntimeError(
            f"Failed to fetch price history for '{ticker}'. "
            "The data provider may be temporarily unavailable."
        ) from exc

    if history is None or history.empty:
        raise ValueError(f"No price history returned for ticker '{ticker}'.")

    return history


def _compute_weekly_performance(ticker: str) -> WeeklyPerformanceResult:
    """Compute last-five-day closes and week-over-week percentage change."""
    history = _fetch_price_history(ticker)
    history = history.dropna(subset=["Close"])
    last_five = history.tail(5)

    if len(last_five) < 2:
        raise ValueError(
            f"Insufficient trading data for '{ticker}'. "
            f"Need at least 2 sessions, got {len(last_five)}."
        )

    closing_prices = {
        index.strftime("%Y-%m-%d"): round(float(row["Close"]), 4)
        for index, row in last_five.iterrows()
    }

    period_start_close = float(last_five.iloc[0]["Close"])
    latest_close = float(last_five.iloc[-1]["Close"])
    week_over_week_pct_change = round(
        ((latest_close - period_start_close) / period_start_close) * 100, 4
    )

    return WeeklyPerformanceResult(
        ticker=ticker,
        closing_prices=closing_prices,
        week_over_week_pct_change=week_over_week_pct_change,
        latest_close=round(latest_close, 4),
        period_start_close=round(period_start_close, 4),
        trading_days=len(last_five),
    )


def _fetch_company_info(ticker: str) -> CompanyInfoResult:
    """Fetch market cap, forward P/E, and business summary."""
    try:
        ticker_obj = yf.Ticker(ticker)
        info: dict[str, Any] = ticker_obj.info or {}
    except Exception as exc:
        logger.warning("yfinance info request failed for %s: %s", ticker, exc)
        raise RuntimeError(
            f"Failed to fetch company info for '{ticker}'. "
            "The data provider may be temporarily unavailable."
        ) from exc

    market_cap = info.get("marketCap")
    forward_pe = info.get("forwardPE")
    business_summary = info.get("longBusinessSummary") or info.get("shortName") or ""

    return CompanyInfoResult(
        ticker=ticker,
        market_cap=int(market_cap) if market_cap is not None else None,
        forward_pe=round(float(forward_pe), 4) if forward_pe is not None else None,
        business_summary=business_summary.strip(),
    )


def fetch_weekly_performance_data(ticker: str) -> WeeklyPerformanceResult:
    """Public helper used by evaluators to retrieve ground-truth performance data."""
    normalized = TickerInput(ticker=ticker).ticker
    return _compute_weekly_performance(normalized)


def fetch_company_info_data(ticker: str) -> CompanyInfoResult:
    """Public helper used by evaluators to retrieve ground-truth company data."""
    normalized = TickerInput(ticker=ticker).ticker
    return _fetch_company_info(normalized)


def collect_ground_truth(tickers: list[str]) -> dict[str, Any]:
    """Aggregate tool outputs for all tickers (used by LangSmith evaluators)."""
    performance: dict[str, dict[str, Any]] = {}
    company_info: dict[str, dict[str, Any]] = {}

    for ticker in tickers:
        normalized = TickerInput(ticker=ticker).ticker
        try:
            performance[normalized] = fetch_weekly_performance_data(normalized).model_dump()
            company_info[normalized] = fetch_company_info_data(normalized).model_dump()
        except (RuntimeError, ValueError) as exc:
            logger.warning("Ground-truth fetch failed for %s: %s", normalized, exc)
            performance[normalized] = {"error": str(exc)}
            company_info[normalized] = {"error": str(exc)}

    return {"weekly_performance": performance, "company_info": company_info}


@tool(args_schema=TickerInput)
def get_weekly_performance(ticker: str) -> str:
    """Fetch the last 5 trading days of closing prices and week-over-week % change."""
    try:
        result = _compute_weekly_performance(TickerInput(ticker=ticker).ticker)
        return json.dumps(result.model_dump(), indent=2)
    except (RuntimeError, ValueError) as exc:
        return json.dumps({"ticker": ticker.upper(), "error": str(exc)})


@tool(args_schema=TickerInput)
def get_company_info(ticker: str) -> str:
    """Fetch market cap, forward P/E, and a short business summary for a ticker."""
    try:
        result = _fetch_company_info(TickerInput(ticker=ticker).ticker)
        return json.dumps(result.model_dump(), indent=2)
    except RuntimeError as exc:
        return json.dumps({"ticker": ticker.upper(), "error": str(exc)})


MARKET_DATA_TOOLS = [get_weekly_performance, get_company_info]
