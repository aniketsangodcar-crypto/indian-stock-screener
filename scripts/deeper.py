"""One Level Deeper-style evaluation, computed from the Screener.in records this repo already collects.

  six_checks       return on capital, cash vs profit, debt, margin trend, pledge, price vs sector  (x of 6)
  gain_breakdown   our addition: the 12-month price move split into profit growth, P/E change, dividends
  counting_on      the profit growth the current P/E already assumes
  multibagger      sales, profit and margin rising together, plus quality gates; grouped in P/E bands
  turnaround       a bad year, profits rising again, share price still down

Rule kept from the method: nothing is estimated to fill a gap. A figure we don't have makes the check
"unknown" (None) with the reason, never a pass or a fail. Thresholds live in THRESH and are published."""
import math
import statistics

THRESH = {
    "roce_min": 15.0,             # % , latest full year
    "cash_ratio_min": 0.8,        # cash from operations / profit after tax, summed over 3 years
    "de_max": 1.0,                # borrowings / net worth, latest balance sheet
    "margin_drop_max": 1.0,       # EBITDA (operating) margin may fall at most 1 point vs the year before
    "pe_premium_max": 1.25,       # P/E at most 25% above the sector median
    "sector_min_peers": 5,        # fewer peers with a positive P/E -> compare with the large-cap median
    "large_cap_n": 50,            # "Nifty 50" proxy: the 50 largest companies by market cap
    # multibagger list
    "mb_q_sales_yoy": 15.0, "mb_q_profit_yoy": 20.0, "mb_q_op_yoy": 20.0,
    "mb_3y_sales_cagr": 15.0, "mb_3y_profit_cagr": 15.0,     # assumption: the source does not publish these two
    "mb_mcap_min": 500.0, "mb_pe_max": 100.0,
    # turnaround list
    "ta_q_op_ratio": 1.2, "ta_q_opm_gain": 1.0, "ta_ttm_op_ratio": 1.05, "ta_q_sales_ratio": 1.05,
    "ta_qoq_op_floor": 0.9, "ta_mcap_min": 500.0,
    # what the price is counting on
    "cost_of_equity": 0.12, "exit_pe": 15.0, "years": 10,
}
COMMODITY = ("metal", "steel", "aluminium", "copper", "zinc", "mining", "sugar", "oil", "gas", "refiner",
             "fertili", "cement", "paper", "commodity", "petrochem", "polymer", "coal")


# ---------------------------------------------------------------- helpers
def _ok(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def _last(vals, k=1):
    v = [x for x in (vals or []) if _ok(x)]
    return v[-k] if len(v) >= k else None


def _by_label(labels, vals):
    return {l: v for l, v in zip(labels or [], vals or []) if _ok(v)}


def _cagr(a, b, years):
    if not (_ok(a) and _ok(b)) or a <= 0 or b <= 0 or years <= 0:
        return None
    return ((b / a) ** (1 / years) - 1) * 100


def _pct(a, b):
    """% change from a to b; None when a is not a positive base."""
    return (b / a - 1) * 100 if _ok(a) and _ok(b) and a > 0 else None


def is_lender(rec):
    ind = (rec.get("industry") or "").lower()
    return bool(rec.get("fin_layout")) or any(k in ind for k in ("bank", "finance", "nbfc", "lending", "insurance"))


def _check(key, label, value, passed, rule, note=""):
    return {"key": key, "label": label, "value": value, "pass": passed, "rule": rule, "note": note}


# ---------------------------------------------------------------- sector P/E medians
def pe_medians(records):
    """{industry segment: median P/E} for every segment with enough positive-P/E companies,
    plus '_large_cap' = median P/E of the 50 largest companies (the fallback comparison)."""
    seg = {}
    for r in records:
        pe = r.get("pe")
        if not (_ok(pe) and pe > 0):
            continue
        for s in _segments(r.get("industry")):
            seg.setdefault(s, []).append(pe)
    out = {s: statistics.median(v) for s, v in seg.items() if len(v) >= THRESH["sector_min_peers"]}
    big = sorted((r for r in records if _ok(r.get("mcap")) and _ok(r.get("pe")) and r["pe"] > 0),
                 key=lambda r: -r["mcap"])[:THRESH["large_cap_n"]]
    out["_large_cap"] = statistics.median([r["pe"] for r in big]) if big else None
    return out


def _segments(industry):
    """Screener's breadcrumb 'Sector / Industry / Basic industry', most specific first."""
    parts = [p.strip() for p in (industry or "").split("/") if p.strip()]
    return list(reversed(parts))


def sector_pe_for(rec, med):
    for s in _segments(rec.get("industry")):
        if s in med:
            return med[s], s
    return med.get("_large_cap"), "50 largest companies"


# ---------------------------------------------------------------- the six checks
def six_checks(rec, med):
    lender = is_lender(rec)
    pl, cf, bs = rec.get("pl") or {}, rec.get("cf") or {}, rec.get("bs") or {}
    out = []

    if lender:
        roe = rec.get("roe_top")
        out.append(_check("roce", "Return on capital", roe, roe >= THRESH["roce_min"] if _ok(roe) else None,
                          f"ROE ≥ {THRESH['roce_min']:.0f}% (lender: ROE replaces ROCE)",
                          "" if _ok(roe) else "ROE not published"))
    else:
        roce = _last((rec.get("roce_hist") or {}).get("values"))
        out.append(_check("roce", "Return on capital", roce, roce >= THRESH["roce_min"] if _ok(roce) else None,
                          f"ROCE ≥ {THRESH['roce_min']:.0f}%, latest full year", "" if _ok(roce) else "ROCE not published"))

    if lender:
        out.append(_check("cash", "Cash vs profit", None, "n/a", "not meaningful for lenders",
                          "a lender's operating cash flow mostly reflects loan growth"))
    else:
        cfo, np_ = _by_label(cf.get("labels"), cf.get("cfo")), _by_label(pl.get("labels"), pl.get("net_profit"))
        yrs = [l for l in (pl.get("labels") or []) if l in cfo and l in np_][-3:]
        ratio, note = None, ""
        if len(yrs) < 3:
            note = f"only {len(yrs)} year(s) with both figures"
        elif sum(np_[l] for l in yrs) <= 0:
            note = "3-year profit is not positive"
        else:
            ratio = sum(cfo[l] for l in yrs) / sum(np_[l] for l in yrs)
        out.append(_check("cash", "Cash vs profit", ratio,
                          ratio >= THRESH["cash_ratio_min"] if ratio is not None else (False if "not positive" in note else None),
                          f"cash from operations ≥ {THRESH['cash_ratio_min']}× profit over 3 years", note))

    if lender:
        out.append(_check("debt", "Debt to equity", None, "n/a", "not meaningful for lenders",
                          "borrowing is a lender's raw material"))
    else:
        b, e, r = _last(bs.get("borrowings")), _last(bs.get("equity_capital")), _last(bs.get("reserves"))
        nw = (e or 0) + (r or 0) if _ok(e) else None
        de = (b or 0) / nw if nw and nw > 0 else None
        out.append(_check("debt", "Debt to equity", de, de < THRESH["de_max"] if de is not None else
                          (False if nw is not None and nw <= 0 else None),
                          f"debt below {THRESH['de_max']:.0f}× equity", "negative net worth" if nw is not None and nw <= 0
                          else ("" if de is not None else "balance sheet not published")))

    opm = [x for x in (pl.get("opm") or []) if _ok(x)]
    if len(opm) >= 2:
        d = opm[-1] - opm[-2]
        out.append(_check("margin", "Margin trend", d, d >= -THRESH["margin_drop_max"],
                          f"operating margin no more than {THRESH['margin_drop_max']:.0f} point below last year",
                          f"{opm[-2]:.1f}% → {opm[-1]:.1f}%"))
    else:
        out.append(_check("margin", "Margin trend", None, None, "operating margin vs last year", "fewer than 2 years"))

    pl_pct = rec.get("pledge_pct")
    out.append(_check("pledge", "Promoter pledge", pl_pct if _ok(pl_pct) else 0.0,
                      not (_ok(pl_pct) and pl_pct > 0), "no promoter shares pledged",
                      f"{pl_pct:.1f}% of promoter holding pledged" if _ok(pl_pct) and pl_pct > 0
                      else "none reported in Screener's summary (not checked against the XBRL filing)"))

    pe = rec.get("pe")
    sec, basis = sector_pe_for(rec, med)
    if not (_ok(pe) and pe > 0):
        out.append(_check("price", "Price vs sector", None, False, "P/E ≤ 1.25× sector median",
                          "loss-making or no P/E, so the price can't be judged on earnings"))
    elif not _ok(sec):
        out.append(_check("price", "Price vs sector", pe, None, "P/E ≤ 1.25× sector median", "no sector median"))
    else:
        out.append(_check("price", "Price vs sector", round(pe / sec, 2), pe <= THRESH["pe_premium_max"] * sec,
                          f"P/E at most {THRESH['pe_premium_max'] - 1:.0%} above the sector median",
                          f"P/E {pe:.1f} vs {sec:.1f} median ({basis})"))

    judged = [c for c in out if c["pass"] in (True, False)]
    return {"checks": out, "passed": sum(1 for c in judged if c["pass"] is True),
            "of": len(judged), "unknown": [c["key"] for c in out if c["pass"] is None]}


# ---------------------------------------------------------------- gain breakdown (our addition)
def _ttm(vals, offset=0):
    v = list(vals or [])
    seg = v[len(v) - 4 - offset: len(v) - offset] if len(v) >= 4 + offset else []
    return sum(seg) if len(seg) == 4 and all(_ok(x) for x in seg) else None


def gain_breakdown(rec, ret_12m, ret_from=None):
    """Splits the 12-month share-price change into profit growth and change in P/E, plus dividend yield.
    price = P/E × profit / shares, so (1 + price change) = (1 + profit growth) × (1 + P/E change),
    ignoring changes in share count. Uses net profit, not EPS, so splits and bonuses don't distort it."""
    if not _ok(ret_12m):
        return {"meaningful": False, "reason": "no full year of price history"}
    q = rec.get("quarters") or {}
    now, then = _ttm(q.get("net_profit")), _ttm(q.get("net_profit"), 4)
    dy = rec.get("dividend_yield")
    base = {"price_change_pct": round(ret_12m, 1), "since": ret_from,
            "dividend_yield_pct": round(dy, 1) if _ok(dy) else None,
            "profit_window": _window(q.get("labels"))}
    if now is None or then is None:
        return {**base, "meaningful": False, "reason": "fewer than 8 quarters of profit published"}
    if now <= 0 or then <= 0:
        return {**base, "meaningful": False,
                "reason": "profit was negative in one of the two years, so P/E has no meaning",
                "profit_ttm": now, "profit_ttm_prev": then}
    g = now / then - 1
    pe_chg = (1 + ret_12m / 100) / (1 + g) - 1
    lp, lg = math.log1p(ret_12m / 100), math.log1p(g)
    share = lg / lp if abs(lp) > 1e-9 else None
    return {**base, "meaningful": True, "profit_growth_pct": round(g * 100, 1),
            "pe_change_pct": round(pe_chg * 100, 1), "profit_ttm": round(now, 1), "profit_ttm_prev": round(then, 1),
            "profit_share_of_move": round(share, 2) if share is not None else None,
            "summary": _gain_words(ret_12m, g * 100, pe_chg * 100, dy)}


def _window(labels):
    l = list(labels or [])
    return f"{l[-4]}–{l[-1]} vs {l[-8]}–{l[-5]}" if len(l) >= 8 else None


def _gain_words(r, g, p, dy):
    move = f"The share price {'rose' if r >= 0 else 'fell'} {abs(r):.0f}% in 12 months."
    prof = f"Profit {'grew' if g >= 0 else 'fell'} {abs(g):.0f}%"
    pe = (f"and the market now pays {abs(p):.0f}% {'more' if p >= 0 else 'less'} for each rupee of profit "
          f"(P/E {'up' if p >= 0 else 'down'})")
    div = f" Dividends added about {dy:.1f}%." if _ok(dy) and dy >= 0.1 else ""
    return f"{move} {prof}, {pe}.{div}"


# ---------------------------------------------------------------- what the price is counting on
def counting_on(rec):
    """The yearly profit growth for 10 years that the current P/E needs, if the stock then trades at an
    ordinary P/E of 15 and you want 12% a year: P/E_now = (1+g)^10 × 15 / 1.12^10 (dividends ignored)."""
    pe = rec.get("pe")
    if not (_ok(pe) and pe > 0):
        return {"meaningful": False, "reason": "loss-making or no P/E"}
    n, k, x = THRESH["years"], THRESH["cost_of_equity"], THRESH["exit_pe"]
    g = (pe * (1 + k) ** n / x) ** (1 / n) - 1
    pl = rec.get("pl") or {}
    hist = _cagr(_last(pl.get("net_profit"), 4), _last(pl.get("net_profit")), 3)
    words = f"At P/E {pe:.0f}, the price assumes profit grows about {g * 100:.0f}% a year for {n} years."
    if hist is not None:
        words += f" The last 3 years delivered {hist:.0f}% a year."
    return {"meaningful": True, "implied_growth_pct": round(g * 100, 1),
            "hist_3y_profit_cagr_pct": round(hist, 1) if hist is not None else None, "summary": words,
            "assumptions": {"years": n, "cost_of_equity_pct": k * 100, "exit_pe": x}}


# ---------------------------------------------------------------- quarterly helpers
def quarter_stats(rec):
    q = rec.get("quarters") or {}
    s, op, opm, npf = (list(q.get(k) or []) for k in ("sales", "op_profit", "opm", "net_profit"))
    yo = lambda v: _pct(v[-5], v[-1]) if len(v) >= 5 else None  # noqa: E731
    return {"label": (q.get("labels") or [None])[-1] if q.get("labels") else None,
            "sales_yoy": yo(s), "profit_yoy": yo(npf), "op_yoy": yo(op),
            "opm": opm[-1] if opm and _ok(opm[-1]) else None, "opm_prev_year": opm[-5] if len(opm) >= 5 and _ok(opm[-5]) else None,
            "op": op[-1] if op and _ok(op[-1]) else None, "op_prev_year": op[-5] if len(op) >= 5 and _ok(op[-5]) else None,
            "op_prev_q": op[-2] if len(op) >= 2 and _ok(op[-2]) else None, "ttm_op": _ttm(op), "ttm_np": _ttm(npf),
            "np": npf[-1] if npf and _ok(npf[-1]) else None, "np_prev_year": npf[-5] if len(npf) >= 5 and _ok(npf[-5]) else None,
            "sales": s[-1] if s and _ok(s[-1]) else None, "sales_prev_year": s[-5] if len(s) >= 5 and _ok(s[-5]) else None,
            "op_series": [x if _ok(x) else None for x in op[-9:]], "op_labels": list(q.get("labels") or [])[-9:]}


def _gt(x, t):
    return x > t if _ok(x) else None


def _lt(x, t):
    return x < t if _ok(x) else None


# ---------------------------------------------------------------- multibagger list
def multibagger(rec, six, qs):
    pl = rec.get("pl") or {}
    sales3 = _cagr(_last(pl.get("sales"), 4), _last(pl.get("sales")), 3)
    prof3 = _cagr(_last(pl.get("net_profit"), 4), _last(pl.get("net_profit")), 3)
    ck = {c["key"]: c for c in six["checks"]}
    lender = is_lender(rec)
    checks = {
        "q_sales": _gt(qs["sales_yoy"], THRESH["mb_q_sales_yoy"]),
        "q_profit": _gt(qs["profit_yoy"], THRESH["mb_q_profit_yoy"]),
        "q_op": _gt(qs["op_yoy"], THRESH["mb_q_op_yoy"]) if not lender else True,
        "q_margin": (qs["opm"] > qs["opm_prev_year"]) if _ok(qs["opm"]) and _ok(qs["opm_prev_year"]) else None,
        "sales_3y": _gt(sales3, THRESH["mb_3y_sales_cagr"]),
        "profit_3y": _gt(prof3, THRESH["mb_3y_profit_cagr"]),
        "mcap": _gt(rec.get("mcap"), THRESH["mb_mcap_min"]),
        "roce": ck["roce"]["pass"],
        "debt": True if ck["debt"]["pass"] == "n/a" else ck["debt"]["pass"],
        "cash": True if ck["cash"]["pass"] == "n/a" else ck["cash"]["pass"],
        "pledge": ck["pledge"]["pass"],
        "pe": _lt(rec.get("pe"), THRESH["mb_pe_max"]) if _ok(rec.get("pe")) and rec["pe"] > 0 else False,
    }
    passed = all(v is True for v in checks.values())
    pe = rec.get("pe")
    band = None if not passed else ("under 30" if pe < 30 else "30 to 60" if pe <= 60 else "over 60")
    tags = []
    if _ok(qs["profit_yoy"]) and _ok(qs["sales_yoy"]) and qs["profit_yoy"] > max(50, 3 * max(qs["sales_yoy"], 0)):
        tags.append("profit spike")
    ph = [v for v in ((rec.get("promoter_hist") or {}).get("values") or []) if _ok(v)]
    if len(ph) >= 2 and abs(ph[-1] - ph[-2]) >= 2:
        tags.append(f"promoter holding {'up' if ph[-1] > ph[-2] else 'down'} {abs(ph[-1] - ph[-2]):.1f} pts")
    if any(k in (rec.get("industry") or "").lower() for k in COMMODITY):
        tags.append("commodity prices")
    if len(ph) and len(ph) < 2:
        tags.append("listed under 2 years")
    if lender:
        tags.append("finance company")
    return {"passed": passed, "band": band, "checks": checks, "failed": [k for k, v in checks.items() if v is not True],
            "tags": tags, "sales_3y_cagr": sales3, "profit_3y_cagr": prof3}


# ---------------------------------------------------------------- turnaround list
def turnaround(rec, qs, ret_12m):
    pl, cf = rec.get("pl") or {}, rec.get("cf") or {}
    pbt, intr, opm_a = list(pl.get("pbt") or []), list(pl.get("interest") or []), [x for x in (pl.get("opm") or []) if _ok(x)]
    ebit = [p + (i or 0) for p, i in zip(pbt, intr) if _ok(p)]
    op_a = _last(pl.get("op_profit"))
    hurt_ebit = ebit[-1] < statistics.mean(ebit[-5:]) if len(ebit) >= 5 else None
    hurt_opm = opm_a[-1] < statistics.mean(opm_a[-5:]) if len(opm_a) >= 5 else None
    ratio = lambda a, b: a / b if _ok(a) and _ok(b) and b > 0 else None  # noqa: E731
    checks = {
        "hurt_ebit": hurt_ebit, "hurt_margin": hurt_opm,
        "heal_q_op": _gt(ratio(qs["op"], qs["op_prev_year"]), THRESH["ta_q_op_ratio"])
        if not (_ok(qs["op"]) and _ok(qs["op_prev_year"]) and qs["op_prev_year"] <= 0 < qs["op"]) else True,
        "heal_q_margin": (qs["opm"] - qs["opm_prev_year"] > THRESH["ta_q_opm_gain"])
        if _ok(qs["opm"]) and _ok(qs["opm_prev_year"]) else None,
        "heal_ttm_op": _gt(ratio(qs["ttm_op"], op_a), THRESH["ta_ttm_op_ratio"]),
        "heal_q_sales": _gt(ratio(qs["sales"], qs["sales_prev_year"]), THRESH["ta_q_sales_ratio"]),
        "hold_qoq": (qs["op"] >= THRESH["ta_qoq_op_floor"] * qs["op_prev_q"]) if _ok(qs["op"]) and _ok(qs["op_prev_q"])
        and qs["op_prev_q"] > 0 else (qs["op"] > 0 if _ok(qs["op"]) else None),
        "hold_cash": _gt(_last(cf.get("cfo")), 0),
        "price_down": _lt(ret_12m, 0),
        "mcap": _gt(rec.get("mcap"), THRESH["ta_mcap_min"]),
    }
    passed = all(v is True for v in checks.values())
    still_loss = passed and _ok(qs["ttm_np"]) and qs["ttm_np"] < 0
    tags = ["one good quarter so far"] if _ok(qs["op_prev_q"]) and qs["op_prev_q"] < 0 else []
    return {"passed": passed, "still_in_loss": still_loss, "checks": checks,
            "failed": [k for k, v in checks.items() if v is not True], "tags": tags}


# ---------------------------------------------------------------- one record per company
def evaluate(rec, med, ret_12m=None, ret_from=None):
    six = six_checks(rec, med)
    qs = quarter_stats(rec)
    return {"symbol": rec.get("symbol"), "name": rec.get("name"), "industry": rec.get("industry"),
            "price": rec.get("price"), "mcap": rec.get("mcap"), "pe": rec.get("pe"),
            "six": six, "gain": gain_breakdown(rec, ret_12m, ret_from), "counting_on": counting_on(rec),
            "quarter": {k: (round(v, 1) if isinstance(v, float) else v) for k, v in qs.items()},
            "multibagger": multibagger(rec, six, qs), "turnaround": turnaround(rec, qs, ret_12m),
            "ret_12m": ret_12m}


# ---------------------------------------------------------------- page data
REASON = {"q_sales": "quarterly sales growth slowed", "q_profit": "quarterly profit growth slowed",
          "q_op": "operating profit growth slowed", "q_margin": "margin no longer rising",
          "sales_3y": "3-year sales growth below bar", "profit_3y": "3-year profit growth below bar",
          "mcap": "market cap below ₹500 Cr", "roce": "return on capital below 15%", "debt": "caught by the debt filter",
          "cash": "caught by the cash filter", "pledge": "caught by the pledge filter", "pe": "P/E above 100"}


def _compact(e):
    s = e["six"]
    return {"s": e["symbol"], "n": e["name"], "i": e["industry"], "p": e["price"], "mc": e["mcap"], "pe": e["pe"],
            "r12": e["ret_12m"], "sc": s["passed"], "of": s["of"],
            "ck": [[c["key"], c["pass"], c["value"] if not isinstance(c["value"], float) else round(c["value"], 2), c["note"]]
                   for c in s["checks"]],
            "g": e["gain"], "co": e["counting_on"].get("summary"), "q": {k: e["quarter"].get(k) for k in
                                                                          ("label", "sales_yoy", "profit_yoy", "op_yoy", "opm", "opm_prev_year")}}


def build(records, ret_map, date, last_snapshot=None):
    """records: {symbol: Screener record}. ret_map: {symbol: (ret_12m, from_date)} from Wave Screener.
    BSE-only codes (numeric) are left out: they have no NSE price history to measure a 12-month move."""
    recs = [r for s, r in records.items() if not str(s).isdigit()]
    med = pe_medians(recs)
    evals = []
    for r in recs:
        rt, frm = ret_map.get(r.get("symbol"), (None, None))
        try:
            evals.append(evaluate(r, med, rt, frm))
        except Exception as e:  # noqa: BLE001 - one odd page must not stop the list
            evals.append({"symbol": r.get("symbol"), "error": str(e)})
    good = [e for e in evals if "error" not in e]
    prev = set((last_snapshot or {}).get("symbols", []))
    mb = [e for e in good if e["multibagger"]["passed"]]
    mb.sort(key=lambda e: (e["symbol"] in prev, -(e["quarter"].get("sales_yoy") or 0)))
    mb_rows = [{**_compact(e), "band": e["multibagger"]["band"], "new": e["symbol"] not in prev if prev else None,
                "tags": e["multibagger"]["tags"], "s3": e["multibagger"]["sales_3y_cagr"], "p3": e["multibagger"]["profit_3y_cagr"]}
               for e in mb]
    by_sym = {e["symbol"]: e for e in good}
    dropped = [{"s": s, "n": by_sym[s]["name"] if s in by_sym else s,
                "why": "; ".join(REASON[k] for k in by_sym[s]["multibagger"]["failed"][:2]) if s in by_sym else "no longer covered"}
               for s in sorted(prev - {e["symbol"] for e in mb})]
    ta = [e for e in good if e["turnaround"]["passed"]]
    ta.sort(key=lambda e: e["ret_12m"] if e["ret_12m"] is not None else 0)
    ta_rows = [{**_compact(e), "still_loss": e["turnaround"]["still_in_loss"], "tags": e["turnaround"]["tags"],
                "ops": e["quarter"].get("op_series"), "opl": e["quarter"].get("op_labels")} for e in ta]
    return {"date": date, "thresholds": THRESH, "sector_pe_medians": {k: round(v, 1) for k, v in med.items() if v},
            "companies": [_compact(e) for e in good],
            "multibagger": {"rows": mb_rows, "dropped": dropped, "compared_with": (last_snapshot or {}).get("date")},
            "turnaround": {"rows": [r for r in ta_rows if not r["still_loss"]], "still_in_loss": [r for r in ta_rows if r["still_loss"]]},
            "errors": [e for e in evals if "error" in e][:20],
            "coverage": {"companies": len(good), "with_12m_price": sum(1 for e in good if e["ret_12m"] is not None),
                         "with_8_quarters": sum(1 for e in good if len(e["quarter"].get("op_labels") or []) >= 8)}}
