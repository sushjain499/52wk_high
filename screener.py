import io
import os
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import requests
import yfinance as yf

NIFTY_750_CSV_URL = (
    "https://www.niftyindices.com/IndexConstituent/ind_niftytotalmarket_list.csv"
)
CACHE_DIR = Path(__file__).parent / "data"
CONSTITUENTS_CACHE = CACHE_DIR / "nifty750_constituents.csv"


def fetch_nifty750_constituents(force_refresh: bool = False) -> pd.DataFrame:
    """Fetch Nifty Total Market (750) constituents from NSE, with local CSV cache."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if CONSTITUENTS_CACHE.exists() and not force_refresh:
        df = pd.read_csv(CONSTITUENTS_CACHE)
        if not df.empty and "Symbol" in df.columns:
            return df

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "text/csv,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Referer": "https://www.niftyindices.com/",
    }

    resp = requests.get(NIFTY_750_CSV_URL, headers=headers, timeout=20)
    resp.raise_for_status()

    df = pd.read_csv(io.StringIO(resp.text))
    df.columns = [c.strip() for c in df.columns]

    # Filter out non-equity series if any (e.g., keep EQ/BE or valid symbols)
    if "Symbol" in df.columns:
        df["Symbol"] = df["Symbol"].astype(str).str.strip()
        df = df[df["Symbol"].str.len() > 0].drop_duplicates(subset=["Symbol"])

    if "Industry" not in df.columns:
        df["Industry"] = "Unknown"
    else:
        df["Industry"] = df["Industry"].fillna("Unknown").astype(str).str.strip()

    if "Company Name" not in df.columns:
        df["Company Name"] = df["Symbol"]

    df.to_csv(CONSTITUENTS_CACHE, index=False)
    return df


def _extract_ticker_df(raw: pd.DataFrame, yf_symbol: str, single: bool) -> Optional[pd.DataFrame]:
    """Extract OHLCV DataFrame for a single ticker from yfinance download output."""
    if raw is None or raw.empty:
        return None
    if single:
        sub = raw.copy()
    else:
        if not isinstance(raw.columns, pd.MultiIndex):
            return None
        if yf_symbol not in raw.columns.get_level_values(0):
            return None
        sub = raw[yf_symbol].copy()

    sub = sub.dropna(subset=["Close", "High", "Volume"])
    if len(sub) < 22:
        return None
    return sub


def fetch_market_metrics(
    constituents: pd.DataFrame,
    batch_size: int = 100,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> pd.DataFrame:
    """Download 1Y daily data for all constituents and compute 52W high & volume metrics."""
    symbols = constituents["Symbol"].tolist()
    meta_map = constituents.set_index("Symbol")[["Company Name", "Industry"]].to_dict("index")

    records = []
    total_batches = max(1, (len(symbols) + batch_size - 1) // batch_size)

    for idx in range(0, len(symbols), batch_size):
        batch_syms = symbols[idx : idx + batch_size]
        yf_syms = [f"{s}.NS" for s in batch_syms]
        batch_num = idx // batch_size + 1

        if progress_callback:
            progress_callback(
                (batch_num - 1) / total_batches,
                f"Downloading batch {batch_num}/{total_batches} ({len(batch_syms)} stocks)...",
            )

        try:
            raw = yf.download(
                tickers=yf_syms,
                period="1y",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
        except Exception:
            continue

        single = len(yf_syms) == 1
        for sym, yf_sym in zip(batch_syms, yf_syms):
            sub = _extract_ticker_df(raw, yf_sym, single)
            if sub is None:
                continue

            close = float(sub["Close"].iloc[-1])
            prev_close = float(sub["Close"].iloc[-2])
            high_52w = float(sub["High"].max())
            if high_52w <= 0 or close <= 0:
                continue

            dist_52w_pct = ((high_52w - close) / high_52w) * 100.0
            day_chg_pct = ((close - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0

            # 1-month (~21 trading days) return
            if len(sub) >= 22:
                close_1m = float(sub["Close"].iloc[-22])
                ret_1m_pct = ((close - close_1m) / close_1m) * 100.0 if close_1m > 0 else 0.0
            else:
                ret_1m_pct = 0.0

            latest_vol = float(sub["Volume"].iloc[-1])
            avg_vol_20d = float(sub["Volume"].iloc[-21:-1].mean())
            vol_ratio = (latest_vol / avg_vol_20d) if avg_vol_20d > 0 else 0.0

            meta = meta_map.get(sym, {})
            records.append(
                {
                    "Symbol": sym,
                    "Company Name": meta.get("Company Name", sym),
                    "Sector": meta.get("Industry", "Unknown"),
                    "Close": round(close, 2),
                    "52W High": round(high_52w, 2),
                    "Dist from 52W High (%)": round(dist_52w_pct, 2),
                    "1D Change (%)": round(day_chg_pct, 2),
                    "1M Return (%)": round(ret_1m_pct, 2),
                    "Latest Volume": int(latest_vol),
                    "Avg Vol (20D)": int(avg_vol_20d),
                    "Volume Ratio": round(vol_ratio, 2),
                }
            )

    if progress_callback:
        progress_callback(1.0, "Completed market data download.")

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    return df


def compute_trending_sectors(
    df: pd.DataFrame,
    max_dist_pct: float = 5.0,
    min_vol_ratio: float = 1.5,
) -> pd.DataFrame:
    """Aggregate universe metrics by sector to identify trending sectors."""
    if df.empty:
        return pd.DataFrame()

    work = df.copy()
    work["Near 52W High"] = work["Dist from 52W High (%)"] <= max_dist_pct
    work["Vol Surge"] = work["Volume Ratio"] >= min_vol_ratio
    work["Breakout Candidate"] = work["Near 52W High"] & work["Vol Surge"]

    grouped = (
        work.groupby("Sector", as_index=False)
        .agg(
            Total_Stocks=("Symbol", "count"),
            Near_52W_High=("Near 52W High", "sum"),
            Vol_Surge_Stocks=("Vol Surge", "sum"),
            Breakout_Candidates=("Breakout Candidate", "sum"),
            Avg_Vol_Ratio=("Volume Ratio", "mean"),
            Avg_1M_Return=("1M Return (%)", "mean"),
            Avg_Dist_52W_High=("Dist from 52W High (%)", "mean"),
        )
    )

    grouped["% Near 52W High"] = (
        (grouped["Near_52W_High"] / grouped["Total_Stocks"]) * 100.0
    ).round(1)
    grouped["Avg Vol Ratio"] = grouped["Avg_Vol_Ratio"].round(2)
    grouped["Avg 1M Return (%)"] = grouped["Avg_1M_Return"].round(2)
    grouped["Avg Dist 52W High (%)"] = grouped["Avg_Dist_52W_High"].round(2)

    # Trend score rewards breakout candidates, % near 52W high, and 1M return
    grouped["Trend Score"] = (
        grouped["Breakout_Candidates"] * 3.0
        + grouped["% Near 52W High"] * 0.4
        + grouped["Avg 1M Return (%)"].clip(lower=-20, upper=50) * 0.5
        + (grouped["Avg Vol Ratio"] - 1.0).clip(lower=0) * 5.0
    ).round(1)

    grouped = grouped.rename(
        columns={
            "Total_Stocks": "Total Stocks",
            "Near_52W_High": "Near 52W High",
            "Vol_Surge_Stocks": "Vol Surge Stocks",
            "Breakout_Candidates": "Breakout Candidates",
        }
    )[
        [
            "Sector",
            "Trend Score",
            "Breakout Candidates",
            "Near 52W High",
            "Total Stocks",
            "% Near 52W High",
            "Vol Surge Stocks",
            "Avg Vol Ratio",
            "Avg 1M Return (%)",
            "Avg Dist 52W High (%)",
        ]
    ]

    return grouped.sort_values(
        by=["Trend Score", "Breakout Candidates", "Avg 1M Return (%)"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
