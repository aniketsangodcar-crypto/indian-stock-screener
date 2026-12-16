"""Writes the JSON the GitHub Pages dashboard (docs/index.html) reads.

docs/data/{date}.json  - full results + top picks for that day
docs/data/latest.json  - copy of the newest day
docs/data/dates.json   - list of available days, newest first (last 60 kept)
"""
from __future__ import annotations

import json
import math

import pandas as pd

from common import DISCLAIMER, ROOT

DOCS_DATA = ROOT / "docs" / "data"
KEEP_DAYS = 60
COLS = ["Stock Name", "Ticker", "Industry", "Is Financial", "Mkt Cap", "Price", "Change %", "P/E", "P/B",
        "ROE", "ROE Avg", "ROE Median", "ROCE", "D/E", "Promoter Holding", "Sales CAGR", "PAT CAGR",
        "FCF Streak", "CFO/PAT", "Listed Years", "Young/SME", "Debtor Days", "Pledge %",
        "Altman Z", "ROA", "NIM", "GNPA", "CAR",
        "T1_Profitability", "T2_Valuation", "T3_Moat", "T4_Growth", "T5_BalanceSheet",
        "T6_CashFlow", "T7_Safety", "Tests Passed", "Final Status", "Red Flags", "Score",
        "Target Price", "Upside %", "Target Bull", "Target Bear", "Growth Used", "Exit PE",
        "Fwd EPS", "From Earnings %", "From Rerating %", "Growth Capped", "Path"]


def _clean(v):
    if isinstance(v, float):
        return None if math.isnan(v) else round(v, 2)
    if hasattr(v, "item"):
        return _clean(v.item())
    return v


def write(df: pd.DataFrame, picks: pd.DataFrame, date: str, meta: dict) -> None:
    DOCS_DATA.mkdir(parents=True, exist_ok=True)
    cols = [c for c in COLS if c in df.columns]
    rows = [[_clean(v) for v in r] for r in df[cols].itertuples(index=False)]
    payload = {
        "date": date, **meta, "disclaimer": DISCLAIMER, "columns": cols, "rows": rows,
        "picks": [{"Ticker": t, "reason": "", "path": ""} for t in picks["Ticker"]],
    }
    text = json.dumps(payload, separators=(",", ":"))
    (DOCS_DATA / f"{date}.json").write_text(text)
    (DOCS_DATA / "latest.json").write_text(text)

    dates = sorted({p.stem for p in DOCS_DATA.glob("????-??-??.json")}, reverse=True)
    for old in dates[KEEP_DAYS:]:
        (DOCS_DATA / f"{old}.json").unlink()
    (DOCS_DATA / "dates.json").write_text(json.dumps(dates[:KEEP_DAYS]))


def add_reasons(date: str, reasons: dict) -> None:
    """Called by telegram_bot after the LLM writes one-liners."""
    for name in (f"{date}.json", "latest.json"):
        p = DOCS_DATA / name
        if not p.exists():
            continue
        data = json.loads(p.read_text())
        if data.get("date") != date:
            continue
        for pick in data["picks"]:
            rr = reasons.get(pick["Ticker"])
            if isinstance(rr, dict):
                pick["reason"], pick["path"] = rr.get("why", ""), rr.get("path", "")
            elif rr:
                pick["reason"] = rr
        p.write_text(json.dumps(data, separators=(",", ":")))
