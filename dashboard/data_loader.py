"""Load and shape market data for the dashboard."""

from __future__ import annotations

from typing import Any

import pandas as pd

from tools.market_data import (
    CompanyInfoResult,
    WeeklyPerformanceResult,
    fetch_company_info_data,
    fetch_weekly_performance_data,
)


def load_competitor_snapshot(tickers: list[str]) -> dict[str, Any]:
    """Fetch weekly performance and company info for all tickers."""
    performance: dict[str, WeeklyPerformanceResult] = {}
    company_info: dict[str, CompanyInfoResult] = {}
    errors: dict[str, str] = {}

    for ticker in tickers:
        try:
            performance[ticker] = fetch_weekly_performance_data(ticker)
            company_info[ticker] = fetch_company_info_data(ticker)
        except (RuntimeError, ValueError) as exc:
            errors[ticker] = str(exc)

    return {
        "performance": performance,
        "company_info": company_info,
        "errors": errors,
    }


def performance_summary_df(performance: dict[str, WeeklyPerformanceResult]) -> pd.DataFrame:
    """Build a summary table for KPI cards and bar charts."""
    rows = []
    for ticker, data in performance.items():
        rows.append(
            {
                "Ticker": ticker,
                "Latest Close ($)": data.latest_close,
                "Period Start ($)": data.period_start_close,
                "WoW Change (%)": data.week_over_week_pct_change,
                "Trading Days": data.trading_days,
            }
        )
    return pd.DataFrame(rows)


def company_summary_df(company_info: dict[str, CompanyInfoResult]) -> pd.DataFrame:
    """Build a fundamentals table for comparison charts."""
    rows = []
    for ticker, data in company_info.items():
        market_cap_b = (
            round(data.market_cap / 1_000_000_000, 2) if data.market_cap else None
        )
        rows.append(
            {
                "Ticker": ticker,
                "Market Cap ($B)": market_cap_b,
                "Forward P/E": data.forward_pe,
            }
        )
    return pd.DataFrame(rows)


def closing_prices_df(performance: dict[str, WeeklyPerformanceResult]) -> pd.DataFrame:
    """Long-format closing prices for multi-line time-series charts."""
    records: list[dict[str, Any]] = []
    for ticker, data in performance.items():
        for date_str, close in data.closing_prices.items():
            records.append(
                {
                    "Date": pd.to_datetime(date_str),
                    "Close ($)": close,
                    "Ticker": ticker,
                }
            )

    if not records:
        return pd.DataFrame(columns=["Date", "Close ($)", "Ticker"])

    frame = pd.DataFrame(records)
    return frame.sort_values(["Ticker", "Date"])
