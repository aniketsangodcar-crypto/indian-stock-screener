"""Point-in-time features: what a stock looked like at a past (or today's) decision date,
using only annual results published by then."""
from __future__ import annotations

import math
import re

import numpy as np

FEATURES = {  # name: (label when the stock ranks high on it, label when it ranks low)
    "log_mcap": ("Larger company", "Small company"),
    "earn_yield": ("Cheap on earnings", "Expensive on earnings"),
    "pb": ("High price to book", "Low price to book"),
    "roce": ("High ROCE", "Low ROCE"),
    "roce_chg3": ("ROCE rising", "ROCE falling"),
    "roe": ("High ROE", "Low ROE"),
    "sales_cagr3": ("Fast sales growth", "Slow sales growth"),
    "pat_cagr3": ("Fast profit growth", "Slow profit growth"),
    "sales_accel": ("Growth speeding up", "Growth slowing"),
    "opm": ("High margins", "Thin margins"),
    "opm_chg3": ("Margins widening", "Margins shrinking"),
    "de": ("High debt", "Low debt"),
    "cfo_pat3": ("Cash backs profit", "Profit not turning to cash"),
    "fcf_pos3": ("Positive free cash flow", "Reinvesting heavily"),
    "dilution3": ("Issuing shares", "No share dilution"),
    "promoter": ("High promoter stake", "Low promoter stake"),
    "asset_turn": ("High asset turnover", "Asset-heavy"),
    "int_cover": ("Strong interest cover", "Uses debt"),
    "peg_inv": ("Growth cheap for its P/E", "Growth pricey for its P/E"),
    "mom12": ("Strong 12-month momentum", "Weak 12-month momentum"),
}


def _ok(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def _year(label: str):
    m = re.search(r"(\d{4})", label or "")
    return int(m.group(1)) if m else None


def _map(labels, vals):
    return {l: v for l, v in zip(labels or [], vals or []) if _ok(v)}


def _cagr(a, b, n):
    if not (_ok(a) and _ok(b)) or a <= 0 or b <= 0 or n <= 0:
        return None
    return ((b / a) ** (1 / n) - 1) * 100


MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}


def annual_index(rec: dict, decision_year: int | None):
    """Index of the latest annual column that was public by 1 July of decision_year:
    a fiscal year ending by 31 March of that year (None = latest available)."""
    labels = (rec.get("pl") or {}).get("labels") or []
    if not labels:
        return None
    if decision_year is None:
        return len(labels) - 1
    ok = []
    for i, l in enumerate(labels):
        y, mon = _year(l), MONTHS.get((l or "")[:3], 3)
        if y is not None and (y < decision_year or (y == decision_year and mon <= 3)):
            ok.append(i)
    return ok[-1] if ok else None


def features_at(rec: dict, fy_year: int | None, mcap_t0: float | None,
                price_t0=None, price_12m_before=None) -> dict | None:
    pl, bs, cf = rec.get("pl") or {}, rec.get("bs") or {}, rec.get("cf") or {}
    i = annual_index(rec, fy_year)
    if i is None:
        return None
    L = pl["labels"]
    lab = L[i]
    s = lambda k: (pl.get(k) or [None] * len(L))  # noqa: E731
    sales, npf, opm, pbt, intr = s("sales"), s("net_profit"), s("opm"), s("pbt"), s("interest")

    def at(arr, j):
        return arr[j] if 0 <= j < len(arr) and _ok(arr[j]) else None

    bsm = {k: _map(bs.get("labels"), bs.get(k)) for k in
           ("equity_capital", "reserves", "borrowings", "total_assets")}
    cfm = {k: _map(cf.get("labels"), cf.get(k)) for k in ("cfo", "cfi")}
    roce_m = _map((rec.get("roce_hist") or {}).get("labels"), (rec.get("roce_hist") or {}).get("values"))
    prom_m = _map((rec.get("promoter_hist") or {}).get("labels"), (rec.get("promoter_hist") or {}).get("values"))

    def equity(l):
        e, r = bsm["equity_capital"].get(l), bsm["reserves"].get(l)
        return e + r if _ok(e) and _ok(r) else None

    years_hist = sum(1 for j in range(i + 1) if at(sales, j) is not None)
    np_i, sales_i, eq_i = at(npf, i), at(sales, i), equity(lab)
    f = {"_label": lab, "_years": years_hist, "_np": np_i, "_mcap": mcap_t0, "_price": price_t0}

    f["log_mcap"] = math.log10(mcap_t0) if _ok(mcap_t0) and mcap_t0 > 0 else None
    f["earn_yield"] = np_i / mcap_t0 * 100 if _ok(np_i) and _ok(mcap_t0) and mcap_t0 > 0 else None
    f["pb"] = mcap_t0 / eq_i if _ok(mcap_t0) and _ok(eq_i) and eq_i > 0 else None

    def roce(j):
        if j < 0:
            return None
        l = L[j]
        if l in roce_m:
            return roce_m[l]
        e, b = equity(l), bsm["borrowings"].get(l, 0)
        p, it = at(pbt, j), at(intr, j)
        if _ok(e) and _ok(p) and (e + (b or 0)) > 0:
            return (p + (it or 0)) / (e + (b or 0)) * 100
        return None

    f["roce"] = roce(i)
    r3 = roce(i - 3)
    f["roce_chg3"] = f["roce"] - r3 if _ok(f["roce"]) and _ok(r3) else None
    prev_eq = equity(L[i - 1]) if i > 0 else None
    base_eq = (eq_i + prev_eq) / 2 if _ok(eq_i) and _ok(prev_eq) else eq_i
    f["roe"] = np_i / base_eq * 100 if _ok(np_i) and _ok(base_eq) and base_eq > 0 else None

    n = 3 if i >= 3 else i
    f["sales_cagr3"] = _cagr(at(sales, i - n), sales_i, n) if n else None
    f["pat_cagr3"] = _cagr(at(npf, i - n), np_i, n) if n else None
    prior = _cagr(at(sales, i - 6), at(sales, i - 3), 3) if i >= 6 else None
    f["sales_accel"] = f["sales_cagr3"] - prior if _ok(f["sales_cagr3"]) and _ok(prior) else None
    f["opm"] = at(opm, i)
    o3 = at(opm, i - 3)
    f["opm_chg3"] = f["opm"] - o3 if _ok(f["opm"]) and _ok(o3) else None
    b = bsm["borrowings"].get(lab)
    f["de"] = (b or 0) / eq_i if _ok(eq_i) and eq_i > 0 else None

    last3 = [L[j] for j in range(max(0, i - 2), i + 1)]
    cfo3 = [cfm["cfo"].get(l) for l in last3]
    np3 = [at(npf, j) for j in range(max(0, i - 2), i + 1)]
    if all(_ok(x) for x in cfo3) and all(_ok(x) for x in np3) and sum(np3) > 0:
        f["cfo_pat3"] = sum(cfo3) / sum(np3)
    else:
        f["cfo_pat3"] = None
    fcf = [cfm["cfo"].get(l, None) is not None and cfm["cfi"].get(l, None) is not None
           and (cfm["cfo"][l] + cfm["cfi"][l]) > 0 for l in last3]
    has_cf = any(l in cfm["cfo"] for l in last3)
    f["fcf_pos3"] = sum(fcf) / 3 if has_cf else None
    ec_i, ec_3 = bsm["equity_capital"].get(lab), bsm["equity_capital"].get(L[i - 3]) if i >= 3 else None
    f["dilution3"] = (ec_i / ec_3 - 1) * 100 if _ok(ec_i) and _ok(ec_3) and ec_3 > 0 else None
    y = _year(lab)
    prom = [v for l, v in prom_m.items() if _year(l) in (y, (y or 0) - 1)]
    f["promoter"] = prom[-1] if prom else None
    ta = bsm["total_assets"].get(lab)
    f["asset_turn"] = sales_i / ta if _ok(sales_i) and _ok(ta) and ta > 0 else None
    it = at(intr, i)
    p = at(pbt, i)
    f["int_cover"] = min((p + it) / it, 50) if _ok(p) and _ok(it) and it > 0 else (50 if _ok(p) and p > 0 else None)
    pe = 100 / f["earn_yield"] if _ok(f["earn_yield"]) and f["earn_yield"] > 0 else None
    f["peg_inv"] = f["pat_cagr3"] / pe if _ok(f["pat_cagr3"]) and _ok(pe) else None
    f["mom12"] = (price_t0 / price_12m_before - 1) * 100 if _ok(price_t0) and _ok(price_12m_before) and price_12m_before > 0 else None

    for k in FEATURES:  # tame extreme values
        v = f.get(k)
        if _ok(v):
            f[k] = float(np.clip(v, -1e4, 1e4))
    return f
