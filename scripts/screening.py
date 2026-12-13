"""7-test screening framework (India), sector logic, red flags and ranking.

compute_metrics() turns a raw fundamentals record into one flat row.
screen() applies thresholds from rules/screening_rules.yaml to those rows,
so the Streamlit UI can re-screen instantly when thresholds change.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

PASS, FAIL, NA, NOT_APPLICABLE = "PASS", "FAIL", "NA", "N/A"
TEST_COLS = ["T1_Profitability", "T2_Valuation", "T3_Moat", "T4_Growth",
             "T5_BalanceSheet", "T6_CashFlow", "T7_Safety"]


# ---------------------------------------------------------------- helpers
def _ok(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def _last(vals, n=None):
    vals = [v for v in (vals or []) if _ok(v)]
    return vals[-n:] if n else vals


def _latest(vals):
    v = _last(vals)
    return v[-1] if v else None


def cagr(series, years):
    s = list(series or [])
    if len(s) < years + 1:
        return None
    start, end = s[-years - 1], s[-1]
    if not (_ok(start) and _ok(end)) or start <= 0 or end <= 0:
        return None
    return ((end / start) ** (1 / years) - 1) * 100


def _by_label(labels, vals):
    return {l: v for l, v in zip(labels or [], vals or []) if _ok(v)}


def _sum_maps(*maps):
    keys = set.intersection(*(set(m) for m in maps)) if maps else set()
    return {k: sum(m[k] for m in maps) for k in keys}


def is_financial(rec: dict, cfg: dict) -> bool:
    f = cfg["financials"]
    sym = rec.get("symbol", "")
    if sym in f.get("force_non_financial", []):
        return False
    if sym in f.get("force_financial", []):
        return True
    if rec.get("fin_layout"):
        return True
    text = f"{rec.get('industry', '')} {rec.get('name', '')}".lower()
    return any(k in text for k in f["name_keywords"]) and rec.get("fin_layout") is not False


# ---------------------------------------------------------------- metrics
def compute_metrics(rec: dict, cfg: dict) -> dict:
    if rec.get("flat"):
        return _metrics_from_flat(rec)
    t = cfg["tests"]
    pl, bs, cf = rec.get("pl", {}), rec.get("bs", {}), rec.get("cf", {})
    labels = pl.get("labels", [])

    equity = _sum_maps(_by_label(bs.get("labels"), bs.get("equity_capital")),
                       _by_label(bs.get("labels"), bs.get("reserves")))
    np_map = _by_label(labels, pl.get("net_profit"))
    ta_map = _by_label(bs.get("labels"), bs.get("total_assets"))

    # ROE per fiscal year on average equity
    roe_hist = []
    for i, lab in enumerate(labels):
        if lab not in np_map or lab not in equity:
            continue
        prev = labels[i - 1] if i > 0 else None
        base = (equity[lab] + equity[prev]) / 2 if prev in equity else equity[lab]
        if base > 0:
            roe_hist.append(np_map[lab] / base * 100)
    roe_win = roe_hist[-t["profitability"]["years"]:]

    # OPM trend
    opm = _last(pl.get("opm"), t["competitive_advantage"]["opm_years"])
    opm_slope = float(np.polyfit(range(len(opm)), opm, 1)[0]) if len(opm) >= 3 else None

    # FCF proxy streak (CFO + CFI), counted back from the latest year
    fcf = [a + b for a, b in zip(cf.get("cfo") or [], cf.get("cfi") or [])
           if _ok(a) and _ok(b)]
    streak = 0
    for v in reversed(fcf):
        if v > 0:
            streak += 1
        else:
            break

    # Latest balance sheet
    eq_latest = None
    if bs.get("labels"):
        last = bs["labels"][-1]
        eq_latest = equity.get(last)
    borrow = _latest(bs.get("borrowings"))
    de = (borrow or 0) / eq_latest if eq_latest and eq_latest > 0 else None

    # Valuation
    price, mcap, bv = rec.get("price"), rec.get("mcap"), rec.get("book_value")
    pe = rec.get("pe")
    ttm_eps = (rec.get("ttm") or {}).get("eps")
    if rec.get("price_refreshed") and _ok(ttm_eps) and ttm_eps > 0 and _ok(price):
        pe = price / ttm_eps
    if _ok(ttm_eps) and ttm_eps <= 0:
        pe = None
    pb = price / bv if _ok(price) and _ok(bv) and bv > 0 else None

    # Altman Z (original manufacturing form, Screener-line approximations)
    z = None
    ta = _latest(bs.get("total_assets"))
    ttm = rec.get("ttm") or {}
    sales_now = ttm.get("sales") if _ok(ttm.get("sales")) else _latest(pl.get("sales"))
    pbt = ttm.get("pbt") if _ok(ttm.get("pbt")) else _latest(pl.get("pbt"))
    intr = ttm.get("interest") if _ok(ttm.get("interest")) else _latest(pl.get("interest"))
    oth_a, oth_l = _latest(bs.get("other_assets")), _latest(bs.get("other_liabilities"))
    reserves = _latest(bs.get("reserves"))
    tl = (borrow or 0) + (oth_l or 0)
    if all(_ok(x) for x in (ta, sales_now, pbt, oth_a, oth_l, reserves, mcap)) and ta > 0 and tl > 0:
        z = (1.2 * (oth_a - oth_l) / ta + 1.4 * reserves / ta
             + 3.3 * (pbt + (intr or 0)) / ta + 0.6 * mcap / tl + 1.0 * sales_now / ta)

    # Lender metrics: ROA and NIM proxy on average total assets
    roa = nim = None
    if labels and labels[-1] in np_map and labels[-1] in ta_map:
        lab = labels[-1]
        prev = labels[-2] if len(labels) > 1 else None
        avg_ta = (ta_map[lab] + ta_map[prev]) / 2 if prev in ta_map else ta_map[lab]
        if avg_ta > 0:
            roa = np_map[lab] / avg_ta * 100
            rev = _by_label(labels, pl.get("sales")).get(lab)
            it = _by_label(labels, pl.get("interest")).get(lab)
            if _ok(rev) and _ok(it):
                nim = (rev - it) / avg_ta * 100

    g = t["growth"]["years"]
    return {
        "Stock Name": rec.get("name"), "Ticker": rec.get("symbol"),
        "Industry": rec.get("industry", ""), "Is Financial": is_financial(rec, cfg),
        "Mkt Cap": mcap, "Price": price, "Change %": rec.get("change_pct"), "P/E": pe, "P/B": pb,
        "ROE": _latest(roe_hist) if roe_hist else rec.get("roe_top"),
        "ROCE": _latest((rec.get("roce_hist") or {}).get("values")) or rec.get("roce_top"),
        "D/E": de, "Promoter Holding": rec.get("promoter_pct"),
        "Pledge %": rec.get("pledge_pct"),
        "ROE Avg": float(np.mean(roe_win)) if roe_win else None,
        "ROE Min": float(np.min(roe_win)) if roe_win else None,
        "ROE Years": len(roe_win),
        "OPM Latest": opm[-1] if opm else None,
        "OPM Avg": float(np.mean(opm)) if opm else None,
        "OPM Slope": opm_slope,
        "Sales CAGR": cagr(pl.get("sales"), g), "PAT CAGR": cagr(pl.get("net_profit"), g),
        "FCF Streak": streak if fcf else None,
        "Altman Z": z, "ROA": roa, "NIM": nim, "GNPA": None, "CAR": None,
        "Data Source": rec.get("source", ""), "Fetched": rec.get("fetched_at", ""),
    }


def _metrics_from_flat(rec: dict) -> dict:
    f = rec["flat"]
    g = lambda k: f.get(k) if _ok(f.get(k)) else None  # noqa: E731
    return {
        "Stock Name": rec["name"], "Ticker": rec["symbol"], "Industry": g("Industry") or "",
        "Is Financial": False, "Mkt Cap": g("Market Capitalization"),
        "Price": g("Current Price"), "P/E": g("Price to Earning"),
        "P/B": g("Price to book value"), "ROE": g("Return on equity"),
        "ROCE": g("Return on capital employed"), "D/E": g("Debt to equity"),
        "Promoter Holding": g("Promoter holding"), "Pledge %": g("Pledged percentage"),
        "ROE Avg": g("Average return on equity 10Years"),
        "ROE Min": g("Average return on equity 10Years"),  # export has no per-year floor
        "ROE Years": 10 if g("Average return on equity 10Years") else 0,
        "OPM Latest": g("OPM"), "OPM Avg": g("OPM"), "OPM Slope": 0.0 if g("OPM") else None,
        "Sales CAGR": g("Sales growth 3Years"), "PAT CAGR": g("Profit growth 3Years"),
        "FCF Streak": None, "Altman Z": g("Altman Z Score"),
        "ROA": None, "NIM": None, "GNPA": None, "CAR": None,
        "Data Source": "csv", "Fetched": rec.get("fetched_at", ""),
    }


# ---------------------------------------------------------------- tests
def _test(*conds):
    """Each cond is (value, predicate). Any missing value -> NA."""
    if any(not _ok(v) for v, _ in conds):
        return NA
    return PASS if all(p(v) for v, p in conds) else FAIL


def apply_bank_overrides(df: pd.DataFrame, bank_df: pd.DataFrame) -> pd.DataFrame:
    if bank_df.empty:
        return df
    m = bank_df.set_index("ticker")
    for col, src in (("GNPA", "gnpa_pct"), ("CAR", "car_pct"), ("NIM", "nim_pct")):
        if src in m:
            vals = df["Ticker"].map(m[src])
            df[col] = vals.where(vals.notna(), df[col])
    return df


def screen(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    t, fin = cfg["tests"], cfg["financials"]
    na_fail = cfg.get("missing_data_counts_as_fail", True)
    out = df.copy()
    res = {c: [] for c in TEST_COLS}

    for _, r in out.iterrows():
        p, v, ca = t["profitability"], t["valuation"], t["competitive_advantage"]
        roe_ok_years = (r["ROE Years"] or 0) >= p["min_years_required"]
        t1 = _test((r["ROE Avg"], lambda x: x > p["roe_avg_min"]),
                   (r["ROE Min"], lambda x: x >= p["roe_each_year_min"]))
        if t1 == PASS and not roe_ok_years:
            t1 = NA
        t2 = _test((r["P/E"], lambda x: 0 < x < v["pe_max"]),
                   (r["P/B"], lambda x: 0 < x < v["pb_max"]))
        t4 = _test((r["Sales CAGR"], lambda x: x > t["growth"]["sales_cagr_min"]),
                   (r["PAT CAGR"], lambda x: x > t["growth"]["pat_cagr_min"]))
        sf = t["financial_safety"]
        pledge = r["Pledge %"]
        if not _ok(pledge):
            pledge_res = PASS if sf["pledge_unknown_counts_as_pass"] else NA
        else:
            pledge_res = PASS if pledge < sf["pledge_max"] else FAIL

        if r["Is Financial"]:
            t3 = _test((r["ROA"], lambda x: x > fin["roa_min"]),
                       (r["NIM"], lambda x: x > fin["nim_min"]))
            t5 = _test((r["GNPA"], lambda x: x < fin["gnpa_max"]),
                       (r["CAR"], lambda x: x > fin["car_min"]))
            t6 = NOT_APPLICABLE
            t7 = pledge_res
        else:
            t3 = _test((r["ROCE"], lambda x: x > ca["roce_min"]),
                       (r["OPM Latest"], lambda x: x >= (r["OPM Avg"] or 0) - ca["opm_tolerance_pp"]),
                       (r["OPM Slope"], lambda x: x >= ca["opm_min_slope_pp"]))
            t5 = _test((r["D/E"], lambda x: x < t["balance_sheet"]["de_max"]))
            t6 = _test((r["FCF Streak"], lambda x: x >= t["cash_flow"]["consecutive_years"]))
            z = _test((r["Altman Z"], lambda x: x > sf["altman_z_min"]))
            t7 = FAIL if FAIL in (z, pledge_res) else (NA if NA in (z, pledge_res) else PASS)

        for col, val in zip(TEST_COLS, (t1, t2, t3, t4, t5, t6, t7)):
            res[col].append(val)

    for col in TEST_COLS:
        out[col] = res[col]

    def passed(row):
        n = 0
        for c in TEST_COLS:
            if row[c] == PASS:
                n += 1
            elif row[c] == NOT_APPLICABLE and fin["not_applicable_counts_as_pass"]:
                n += 1
            elif row[c] == NA and not na_fail:
                n += 1
        return n

    out["Tests Passed"] = out.apply(passed, axis=1)
    st = cfg["status"]
    out["Final Status"] = np.where(
        out["Tests Passed"] >= st["green_min_tests"], "Green",
        np.where(out["Tests Passed"] >= st["yellow_min_tests"], "Yellow", "Red"))
    return out


# ---------------------------------------------------------------- red flags
def apply_red_flags(df: pd.DataFrame, cfg: dict, asm_gsm: set, manual: pd.DataFrame) -> pd.DataFrame:
    rf = cfg["red_flags"]
    out = df.copy()
    man = manual.set_index("ticker") if not manual.empty else pd.DataFrame()

    def truthy(x):
        return str(x).strip().lower() in ("1", "true", "yes", "y")

    flags = []
    for i, r in out.iterrows():
        f = []
        tk = r["Ticker"]
        m = man.loc[tk] if tk in man.index else None
        pledge = r["Pledge %"]
        if m is not None and _ok(m.get("pledge_pct")):
            pledge = float(m["pledge_pct"])
            out.at[i, "Pledge %"] = pledge
        if _ok(pledge) and pledge > rf["pledge_max"]:
            f.append(f"Pledge {pledge:.0f}%")
        if m is not None and truthy(m.get("auditor_resigned")):
            f.append("Auditor resigned")
        if m is not None and _ok(m.get("rpt_pct_revenue")) and float(m["rpt_pct_revenue"]) > rf["rpt_max_pct_revenue"]:
            f.append(f"RPT {float(m['rpt_pct_revenue']):.0f}% of revenue")
        if tk in asm_gsm or (m is not None and truthy(m.get("asm_gsm"))):
            f.append("ASM/GSM")
        flags.append("; ".join(f))
    out["Red Flags"] = flags
    return out


# ---------------------------------------------------------------- ranking
def rank(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Sort by tests passed, then a quality-value score (ROCE high, P/E low, P/B low)."""
    out = df.copy()
    pct = lambda s, asc: s.rank(pct=True, ascending=asc).fillna(0)  # noqa: E731
    out["Score"] = (pct(out["ROCE"].where(~out["Is Financial"], out["ROA"] * 10), True)
                    + pct(out["P/E"], False) + pct(out["P/B"], False)) / 3
    order = {"Green": 0, "Yellow": 1, "Red": 2}
    out["_o"] = out["Final Status"].map(order)
    out = out.sort_values(["_o", "Tests Passed", "Score"], ascending=[True, False, False])
    return out.drop(columns="_o").reset_index(drop=True)


def top_picks(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    ranked = rank(df, cfg)
    if cfg["red_flags"]["exclude_flagged_from_top10"]:
        ranked = ranked[ranked["Red Flags"] == ""]
    ranked = ranked[ranked["Final Status"] != "Red"]
    return ranked.head(cfg["output"]["top_n"])


def reason_fallback(r: pd.Series) -> str:
    bits = []
    if _ok(r.get("ROE Avg")):
        bits.append(f"ROE avg {r['ROE Avg']:.0f}%")
    if _ok(r.get("ROCE")) and not r.get("Is Financial"):
        bits.append(f"ROCE {r['ROCE']:.0f}%")
    if _ok(r.get("P/E")):
        bits.append(f"P/E {r['P/E']:.1f}")
    if _ok(r.get("Sales CAGR")):
        bits.append(f"3y sales CAGR {r['Sales CAGR']:.0f}%")
    return ", ".join(bits) or "Passes most quality and value tests"
