import pandas as pd
import plotly.express as px
import streamlit as st

from screener import (
    compute_trending_sectors,
    fetch_market_metrics,
    fetch_nifty750_constituents,
)

st.set_page_config(
    page_title="Nifty 750 | 52-Week High & Volume Screener",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Nifty 750 — 52-Week High & Volume Surge Screener")
st.caption(
    "Screen Nifty Total Market (750) stocks trading near their 52-week high with "
    "above-average volume, and spot trending sectors."
)


@st.cache_data(ttl=60 * 60 * 24, show_spinner=False)
def load_constituents(force_refresh: bool = False) -> pd.DataFrame:
    return fetch_nifty750_constituents(force_refresh=force_refresh)


@st.cache_data(ttl=60 * 30, show_spinner=False)
def load_market_data(constituents_df: pd.DataFrame) -> pd.DataFrame:
    progress_bar = st.progress(0.0, text="Starting market data download...")

    def _on_progress(pct: float, msg: str) -> None:
        progress_bar.progress(min(max(pct, 0.0), 1.0), text=msg)

    df = fetch_market_metrics(constituents_df, batch_size=100, progress_callback=_on_progress)
    progress_bar.empty()
    return df


# --- Sidebar Controls ---
with st.sidebar:
    st.header("Screener Filters")

    max_dist_pct = st.slider(
        "Max Distance from 52W High (%)",
        min_value=0.0,
        max_value=20.0,
        value=5.0,
        step=0.5,
        help="0% means at 52-week high. 5% means within 5% below the 52-week high.",
    )

    min_vol_ratio = st.slider(
        "Min Volume Ratio (vs 20D Avg)",
        min_value=1.0,
        max_value=5.0,
        value=1.5,
        step=0.1,
        help="Latest day volume divided by 20-day average volume.",
    )

    only_positive_day = st.checkbox("Only positive 1D change (> 0%)", value=False)

    st.divider()
    st.subheader("Data Controls")
    if st.button("🔄 Refresh Market Data", use_container_width=True):
        load_market_data.clear()
        st.rerun()

    if st.button("📋 Refresh Nifty 750 List", use_container_width=True):
        load_constituents.clear()
        fetch_nifty750_constituents(force_refresh=True)
        load_market_data.clear()
        st.rerun()


# --- Load Data ---
try:
    constituents = load_constituents()
except Exception as exc:
    st.error(f"Failed to load Nifty 750 constituents: {exc}")
    st.stop()

market_df = load_market_data(constituents)

if market_df.empty:
    st.warning("No market data could be retrieved. Please try refreshing.")
    st.stop()

# Sector multiselect in sidebar (populated after data load)
all_sectors = sorted(market_df["Sector"].dropna().unique().tolist())
selected_sectors = st.sidebar.multiselect(
    "Filter by Sector",
    options=all_sectors,
    default=[],
    placeholder="All sectors",
)

# --- Filter Screened Stocks ---
screened = market_df[
    (market_df["Dist from 52W High (%)"] <= max_dist_pct)
    & (market_df["Volume Ratio"] >= min_vol_ratio)
].copy()

if only_positive_day:
    screened = screened[screened["1D Change (%)"] > 0]

if selected_sectors:
    screened = screened[screened["Sector"].isin(selected_sectors)]

screened = screened.sort_values(
    by=["Volume Ratio", "Dist from 52W High (%)"],
    ascending=[False, True],
).reset_index(drop=True)

near_high_count = int((market_df["Dist from 52W High (%)"] <= max_dist_pct).sum())
trending_sectors = compute_trending_sectors(
    market_df, max_dist_pct=max_dist_pct, min_vol_ratio=min_vol_ratio
)
top_sector = trending_sectors.iloc[0]["Sector"] if not trending_sectors.empty else "N/A"

# --- Top KPIs ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Universe Loaded", f"{len(market_df)} stocks")
col2.metric(f"Near 52W High (≤{max_dist_pct}%)", f"{near_high_count}")
col3.metric("Breakout Candidates", f"{len(screened)}")
col4.metric("Top Trending Sector", top_sector)

# --- Tabs ---
tab_screener, tab_sectors = st.tabs(["🎯 Breakout Screener", "🔥 Trending Sectors"])

with tab_screener:
    st.subheader(f"Screened Stocks ({len(screened)})")

    if screened.empty:
        st.info(
            "No stocks match the current filters. Try increasing 'Max Distance from 52W High (%)' "
            "or lowering 'Min Volume Ratio'."
        )
    else:
        csv_bytes = screened.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Screened CSV",
            data=csv_bytes,
            file_name="nifty750_52w_high_volume_screener.csv",
            mime="text/csv",
        )

        st.dataframe(
            screened,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Close": st.column_config.NumberColumn(format="₹%.2f"),
                "52W High": st.column_config.NumberColumn(format="₹%.2f"),
                "Dist from 52W High (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "1D Change (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "1M Return (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Latest Volume": st.column_config.NumberColumn(format="%d"),
                "Avg Vol (20D)": st.column_config.NumberColumn(format="%d"),
                "Volume Ratio": st.column_config.NumberColumn(format="%.2fx"),
            },
        )

        st.subheader("Distance from 52W High vs. Volume Ratio")
        fig_scatter = px.scatter(
            screened,
            x="Dist from 52W High (%)",
            y="Volume Ratio",
            color="Sector",
            hover_name="Symbol",
            hover_data=["Company Name", "Close", "52W High", "1D Change (%)", "1M Return (%)"],
            title="Breakout Candidates: Closer to 0% & Higher Volume Ratio = Stronger",
        )
        fig_scatter.update_layout(height=480)
        st.plotly_chart(fig_scatter, use_container_width=True)

with tab_sectors:
    st.subheader("Trending Sectors in Nifty 750")
    st.caption(
        "Ranked by Trend Score (combines breakout candidates, % of sector near 52W high, "
        "1-month return, and average volume ratio)."
    )

    if trending_sectors.empty:
        st.info("No sector data available.")
    else:
        top_n = trending_sectors.head(15)
        fig_bar = px.bar(
            top_n.sort_values("Trend Score", ascending=True),
            x="Trend Score",
            y="Sector",
            orientation="h",
            color="Breakout Candidates",
            hover_data=["Near 52W High", "Total Stocks", "% Near 52W High", "Avg 1M Return (%)"],
            title="Top 15 Trending Sectors",
            color_continuous_scale="YlOrRd",
        )
        fig_bar.update_layout(height=520)
        st.plotly_chart(fig_bar, use_container_width=True)

        st.dataframe(
            trending_sectors,
            use_container_width=True,
            hide_index=True,
            column_config={
                "% Near 52W High": st.column_config.NumberColumn(format="%.1f%%"),
                "Avg Vol Ratio": st.column_config.NumberColumn(format="%.2fx"),
                "Avg 1M Return (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Avg Dist 52W High (%)": st.column_config.NumberColumn(format="%.2f%%"),
            },
        )
