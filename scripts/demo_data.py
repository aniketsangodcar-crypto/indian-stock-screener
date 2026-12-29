"""Synthetic fundamentals for offline testing (--demo). Company names are fake."""
from __future__ import annotations

import random

YEARS = [f"Mar {y}" for y in range(2015, 2027)]  # 12 fiscal years


def _grow(start, rate, n, noise=0.0, rnd=None):
    out, v = [], start
    for _ in range(n):
        out.append(round(v, 2))
        v *= 1 + rate + (rnd.uniform(-noise, noise) if rnd else 0)
    return out


def _quarters(last_sales, opm, g, rnd):
    """13 quarters ending with the latest year's run-rate, growing at about g a year."""
    qg = (1 + g) ** 0.25
    labels = [f"{m} {y}" for y in range(2023, 2027) for m in ("Mar", "Jun", "Sep", "Dec")][-13:]
    sales = [round(last_sales / 4 / qg ** (12 - i) * rnd.uniform(0.97, 1.03), 2) for i in range(13)]
    opms = [round(opm + rnd.uniform(-1, 1), 2) for _ in range(13)]
    op = [round(sv * o / 100, 2) for sv, o in zip(sales, opms)]
    return {"labels": labels, "sales": sales, "op_profit": op, "opm": opms,
            "net_profit": [round(x * 0.62, 2) for x in op], "eps": []}


def make_record(symbol, name, *, sales0=1000, g=0.18, opm=22.0, opm_drift=0.0,
                roe=0.22, de=0.1, fcf_pos=True, pe=18, pb_mult=None, promoter=60.0,
                financial=False, rnd=None, industry="Demo Industry", listed_years=10,
                cfo_ratio=1.1, debtor_days=60):
    rnd = rnd or random.Random(symbol)
    n = len(YEARS)
    sales = _grow(sales0, g, n, 0.02, rnd)
    opms = [round(opm + opm_drift * i + rnd.uniform(-0.5, 0.5), 2) for i in range(n)]
    net = [round(s * (o / 100) * 0.62, 2) for s, o in zip(sales, opms)]
    equity = [round(p / roe, 2) for p in net]
    eq_cap = [round(e * 0.05, 2) for e in equity]
    reserves = [round(e - c, 2) for e, c in zip(equity, eq_cap)]
    borrow = [round(e * de, 2) for e in equity]
    other_l = [round(s * 0.15, 2) for s in sales]
    other_a = [round(s * 0.35, 2) for s in sales]
    total = [round(e + b + l, 2) for e, b, l in zip(equity, borrow, other_l)]
    interest = [round(b * 0.09, 2) for b in borrow]
    pbt = [round(p / 0.75, 2) for p in net]
    cfo = [round(p * cfo_ratio, 2) for p in net]
    cfi = [round(-p * (0.5 if fcf_pos else 1.6), 2) for p in net]
    shares = 100.0
    eps_ttm = net[-1] * 1.05 / shares
    price = round(eps_ttm * pe, 2)
    book = equity[-1] / shares
    if pb_mult:
        price = round(book * pb_mult, 2)
    if financial:
        sales = [round(t * 0.09, 2) for t in total]       # interest earned
        interest = [round(t * 0.05, 2) for t in total]    # interest expended
    return {
        "symbol": symbol, "name": name, "industry": industry,
        "fin_layout": financial, "source": "demo",
        "fetched_at": "2026-12-13T09:00:00+05:30",
        "price": price, "mcap": round(price * shares, 2), "pe": round(price / eps_ttm, 2),
        "book_value": round(book, 2), "roce_top": None, "roe_top": None,
        "pl": {"labels": YEARS, "sales": sales, "opm": opms, "interest": interest,
               "pbt": pbt, "net_profit": net, "eps": [round(p / shares, 2) for p in net]},
        "ttm": {"sales": sales[-1] * 1.05, "pbt": pbt[-1] * 1.05,
                "interest": interest[-1], "eps": eps_ttm},
        "bs": {"labels": YEARS, "equity_capital": eq_cap, "reserves": reserves,
               "borrowings": borrow, "other_liabilities": other_l,
               "other_assets": other_a, "total_assets": total},
        "cf": {"labels": YEARS, "cfo": cfo, "cfi": cfi},
        "roce_hist": {"labels": YEARS, "values": [round(roe * 100 * 1.2, 1)] * n},
        "promoter_pct": promoter, "pledge_pct": None,
        "promoter_hist": {"labels": YEARS[-listed_years:], "values": [promoter] * listed_years},
        "quarters": _quarters(sales[-1], opms[-1], g, rnd),
        "dividend_yield": round(rnd.uniform(0, 2.5), 1),
        "debtor_hist": {"labels": YEARS, "values": [debtor_days] * n},
    }


def demo_universe(n_random=40, seed=7) -> dict:
    rnd = random.Random(seed)
    recs = [
        make_record("DEMOSTAR", "Demo Star Industries", pe=12),         # passes all 7
        make_record("DEMOPRIC", "Demo Pricey Tech", pe=60),             # fails valuation
        make_record("DEMODEBT", "Demo Leveraged Infra", de=1.4),        # fails D/E
        make_record("DEMOSLOW", "Demo Slow Foods", g=0.05),             # fails growth
        make_record("DEMOBURN", "Demo Capex Burner", fcf_pos=False),    # fails FCF
        make_record("DEMOPLDG", "Demo Pledged Chem"),                   # red flag via manual file
        make_record("DEMOBANK", "Demo Bank Ltd", financial=True, roe=0.16,
                    de=8.0, industry="Banks"),
    ]
    for i in range(n_random):
        recs.append(make_record(
            f"DEMO{i:03d}", f"Demo Company {i:03d}",
            sales0=rnd.uniform(200, 5000), g=rnd.uniform(0.02, 0.30),
            opm=rnd.uniform(8, 30), opm_drift=rnd.uniform(-0.8, 0.5),
            roe=rnd.uniform(0.08, 0.32), de=rnd.uniform(0, 1.2),
            fcf_pos=rnd.random() > 0.25, pe=rnd.uniform(8, 55),
            promoter=rnd.uniform(30, 75), rnd=random.Random(i)))
    return {r["symbol"]: r for r in recs}
