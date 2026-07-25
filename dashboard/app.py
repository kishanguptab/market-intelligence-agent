"""Streamlit dashboard for competitor market intelligence results."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from agent.llm import validate_llm_credentials  # noqa: E402
from agent.market_agent import run_market_analysis  # noqa: E402
from dashboard.data_loader import (  # noqa: E402
    closing_prices_df,
    company_summary_df,
    load_competitor_snapshot,
    performance_summary_df,
)

DEFAULT_TICKERS = ["WMT", "AMZN", "TGT"]
TICKER_COLORS = {
    "WMT": "#0071CE",
    "AMZN": "#FF9900",
    "TGT": "#CC0000",
}


def _format_pct(value: float) -> str:
    sign = "+" if value > 0 else ""
    return f"{sign}{value:.2f}%"


def _render_header() -> None:
    st.set_page_config(
        page_title="Market Intelligence Dashboard",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("Competitor & Market Trend Intelligence")
    st.caption(
        "Live market data via yfinance · Strategic briefs powered by NVIDIA GLM · "
        "Traced in LangSmith"
    )


def _render_sidebar() -> list[str]:
    with st.sidebar:
        st.header("Controls")
        tickers = st.multiselect(
            "Competitor tickers",
            options=["WMT", "AMZN", "TGT", "COST", "KR", "HD", "LOW"],
            default=DEFAULT_TICKERS,
        )
        st.button("Refresh market data", use_container_width=True)
        st.divider()
        st.subheader("AI Executive Brief")
        if st.button(
            "Generate strategic report",
            type="primary",
            use_container_width=True,
        ):
            st.session_state.run_agent = True
        st.info(
            "Report generation calls NVIDIA GLM and may take 2–5 minutes for "
            "three tickers."
        )
    return tickers


def _render_kpis(summary: pd.DataFrame) -> None:
    if summary.empty:
        return

    cols = st.columns(len(summary))
    for col, (_, row) in zip(cols, summary.iterrows()):
        wow = float(row["WoW Change (%)"])
        delta_color = "normal" if wow >= 0 else "inverse"
        col.metric(
            label=f"{row['Ticker']} · Latest Close",
            value=f"${row['Latest Close ($)']:.2f}",
            delta=_format_pct(wow),
            delta_color=delta_color,
        )


def _render_price_chart(prices: pd.DataFrame) -> None:
    st.subheader("5-Day Closing Price Trend")
    if prices.empty:
        st.warning("No price history available.")
        return

    fig = px.line(
        prices,
        x="Date",
        y="Close ($)",
        color="Ticker",
        markers=True,
        color_discrete_map=TICKER_COLORS,
    )
    fig.update_layout(
        height=420,
        margin=dict(l=20, r=20, t=30, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_comparison_charts(
    performance_df: pd.DataFrame,
    company_df: pd.DataFrame,
) -> None:
    left, right = st.columns(2)

    with left:
        st.subheader("Week-over-Week Performance")
        if performance_df.empty:
            st.warning("No performance data.")
        else:
            colors = [
                "#16A34A" if value >= 0 else "#DC2626"
                for value in performance_df["WoW Change (%)"]
            ]
            fig = go.Figure(
                go.Bar(
                    x=performance_df["Ticker"],
                    y=performance_df["WoW Change (%)"],
                    marker_color=colors,
                    text=[_format_pct(v) for v in performance_df["WoW Change (%)"]],
                    textposition="outside",
                )
            )
            fig.update_layout(
                height=380,
                yaxis_title="WoW Change (%)",
                margin=dict(l=20, r=20, t=20, b=20),
            )
            fig.add_hline(y=0, line_dash="dot", line_color="#94A3B8")
            st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Market Cap Comparison")
        if company_df.empty or company_df["Market Cap ($B)"].isna().all():
            st.warning("No market cap data.")
        else:
            fig = px.bar(
                company_df,
                x="Ticker",
                y="Market Cap ($B)",
                color="Ticker",
                color_discrete_map=TICKER_COLORS,
                text="Market Cap ($B)",
            )
            fig.update_traces(texttemplate="$%{text}B", textposition="outside")
            fig.update_layout(
                height=380,
                showlegend=False,
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)


def _render_fundamentals_table(
    performance_df: pd.DataFrame,
    company_df: pd.DataFrame,
) -> None:
    st.subheader("Quantitative Snapshot")
    if performance_df.empty:
        return

    merged = performance_df.merge(company_df, on="Ticker", how="left")
    display = merged.rename(
        columns={
            "Latest Close ($)": "Latest Close",
            "Period Start ($)": "Period Start",
            "WoW Change (%)": "WoW %",
            "Market Cap ($B)": "Market Cap (B)",
        }
    )
    st.dataframe(
        display.style.format(
            {
                "Latest Close": "${:.2f}",
                "Period Start": "${:.2f}",
                "WoW %": "{:+.2f}%",
                "Market Cap (B)": "${:.2f}B",
                "Forward P/E": "{:.2f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )


def _render_report_section() -> None:
    st.subheader("Executive Market Brief")
    report = st.session_state.get("agent_report")
    if not report:
        st.markdown(
            "_Click **Generate strategic report** in the sidebar to produce an "
            "AI-written Executive Market Brief for the selected tickers._"
        )
        return
    st.markdown(report)


def main() -> None:
    _render_header()

    if "agent_report" not in st.session_state:
        st.session_state.agent_report = None

    tickers = _render_sidebar()
    if not tickers:
        st.warning("Select at least one ticker to continue.")
        return

    with st.spinner("Loading live market data..."):
        snapshot = load_competitor_snapshot(tickers)

    if snapshot["errors"]:
        for ticker, message in snapshot["errors"].items():
            st.error(f"{ticker}: {message}")

    performance_df = performance_summary_df(snapshot["performance"])
    company_df = company_summary_df(snapshot["company_info"])
    prices_df = closing_prices_df(snapshot["performance"])

    _render_kpis(performance_df)
    st.divider()
    _render_price_chart(prices_df)
    _render_comparison_charts(performance_df, company_df)
    _render_fundamentals_table(performance_df, company_df)
    st.divider()
    _render_report_section()

    if st.session_state.pop("run_agent", False):
        try:
            validate_llm_credentials()
        except EnvironmentError as exc:
            st.error(str(exc))
            return

        with st.spinner(
            f"Generating strategic report for {', '.join(tickers)} via NVIDIA GLM..."
        ):
            try:
                st.session_state.agent_report = run_market_analysis(tickers)
            except RuntimeError as exc:
                st.error(f"Agent failed: {exc}")
                return

        st.rerun()


if __name__ == "__main__":
    main()
