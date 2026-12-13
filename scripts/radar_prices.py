"""Monthly price history (split-adjusted closes) from Yahoo Finance, cached.

{symbol: {"2016-06": 123.4, ...}} - NSE symbols map to SYMBOL.NS, BSE codes to CODE.BO.
"""
from __future__ import annotations

import gzip
import json
import logging
from datetime import datetime, timedelta

import pandas as pd

from common import CACHE_DIR, IST

log = logging.getLogger("screener")
PRICE_FILE = CACHE_DIR / "prices_monthly.json.gz"


def yahoo_ticker(symbol: str, exchange: str) -> str:
    return f"{symbol}.BO" if exchange == "BSE" or str(symbol).isdigit() else f"{symbol}.NS"


def load_prices() -> dict:
    if PRICE_FILE.exists():
        with gzip.open(PRICE_FILE, "rt", encoding="utf-8") as f:
            return json.load(f)
    return {"fetched_at": None, "series": {}}


def save_prices(data: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with gzip.open(PRICE_FILE, "wt", encoding="utf-8") as f:
        json.dump(data, f)


def fetch_prices(universe: pd.DataFrame, data: dict | None = None, max_age_days=10,
                 years=13, chunk=80) -> dict:
    import yfinance as yf

    data = data or load_prices()
    fresh = data.get("fetched_at") and datetime.fromisoformat(data["fetched_at"]) > \
        datetime.now(IST) - timedelta(days=max_age_days)
    todo = [r for r in universe.itertuples() if not (fresh and r.symbol in data["series"])]
    log.info("Yahoo prices: %d tickers to download", len(todo))
    start = (datetime.now() - timedelta(days=365 * years)).strftime("%Y-%m-%d")
    for i in range(0, len(todo), chunk):
        part = todo[i:i + chunk]
        tick = {yahoo_ticker(r.symbol, r.exchange): r.symbol for r in part}
        try:
            df = yf.download(list(tick), start=start, interval="1mo", auto_adjust=True,
                             progress=False, threads=True, group_by="ticker")
        except Exception as e:  # noqa: BLE001
            log.warning("Yahoo chunk %d failed: %s", i // chunk, e)
            continue
        for yt, sym in tick.items():
            try:
                close = (df[yt]["Close"] if isinstance(df.columns, pd.MultiIndex) else df["Close"]).dropna()
            except KeyError:
                continue
            if len(close):
                data["series"][sym] = {d.strftime("%Y-%m"): round(float(v), 4) for d, v in close.items()}
        if (i // chunk) % 10 == 0:
            log.info("  prices %d/%d", min(i + chunk, len(todo)), len(todo))
    data["fetched_at"] = datetime.now(IST).isoformat(timespec="seconds")
    save_prices(data)
    log.info("Price series held: %d", len(data["series"]))
    return data


def price_at(series: dict, ym: str, back=3):
    """Close for month ym (YYYY-MM), or the nearest earlier month within `back` months."""
    if not series:
        return None
    y, m = map(int, ym.split("-"))
    for _ in range(back + 1):
        v = series.get(f"{y:04d}-{m:02d}")
        if v:
            return v
        m -= 1
        if m == 0:
            y, m = y - 1, 12
    return None


def latest_price(series: dict):
    if not series:
        return None, None
    k = max(series)
    return series[k], k
