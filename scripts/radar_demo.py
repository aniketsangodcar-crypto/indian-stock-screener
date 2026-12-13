"""Synthetic history for offline testing of the radar. Names are fake.

Prices follow earnings x a P/E that drifts, with a planted pattern: small, high-ROCE,
fast-growing, cheap, cash-generative companies compound faster. The backtest should find it.
"""
from __future__ import annotations

import math
import random

YEARS = list(range(2015, 2027))


def _company(i, rnd):
    q = rnd.random()                                   # hidden quality 0..1
    g = -0.05 + 0.40 * q + rnd.gauss(0, 0.06)          # sales growth
    roce = 6 + 30 * q + rnd.gauss(0, 4)
    opm0 = 6 + 18 * q + rnd.gauss(0, 3)
    sales0 = 10 ** rnd.uniform(1.5, 3.3)
    pe0 = max(4, 30 - 18 * q * rnd.random() + rnd.gauss(0, 6))
    sales, opm, net = [], [], []
    s = sales0
    for k, _ in enumerate(YEARS):
        s *= 1 + g + rnd.gauss(0, 0.05)
        o = opm0 + (1.0 * q - 0.3) * k + rnd.gauss(0, 1)
        sales.append(round(s, 2)); opm.append(round(o, 1)); net.append(round(s * o / 100 * 0.65, 2))
    eq = [max(n, 0.5) / (roce / 100) for n in net]
    cap = [round(e * 0.08, 2) for e in eq]
    labels = [f"Mar {y}" for y in YEARS]
    cfo = [round(n * (0.7 + 0.6 * q), 2) for n in net]
    cfi = [round(-n * (0.9 - 0.5 * q), 2) for n in net]
    rec = {
        "symbol": f"RDR{i:04d}", "name": f"Radar Demo {i:04d}", "industry": "Demo / Demo",
        "pl": {"labels": labels, "sales": sales, "opm": opm, "net_profit": net,
               "pbt": [round(n / 0.75, 2) for n in net], "interest": [round(s * 0.01, 2) for s in sales]},
        "bs": {"labels": labels, "equity_capital": cap, "reserves": [round(e - c, 2) for e, c in zip(eq, cap)],
               "borrowings": [round(e * (0.6 - 0.5 * q), 2) for e in eq], "total_assets": [round(e * 1.6, 2) for e in eq]},
        "cf": {"labels": labels, "cfo": cfo, "cfi": cfi},
        "roce_hist": {"labels": labels, "values": [round(roce + rnd.gauss(0, 2), 1) for _ in labels]},
        "promoter_hist": {"labels": labels, "values": [round(40 + 30 * q, 1)] * len(labels)},
    }
    # monthly prices: earnings (smoothed) x pe path; shares = 10
    series, pe = {}, pe0
    for y in range(2014, 2027):
        k = min(max(y - 2015, 0), len(net) - 1)
        e = max(net[k], 0.2)
        for mth in range(1, 13):
            if y == 2026 and mth > 11:
                break
            pe = max(3, pe * (1 + rnd.gauss(0.003 * (q - 0.4), 0.03)))
            series[f"{y}-{mth:02d}"] = round(e * pe / 10 * 1e7 / 1e7, 4)
    price_now = series[max(series)]
    rec["price"] = price_now
    rec["mcap"] = round(price_now * 10, 2)            # crore, with 10 "crore shares"
    return rec, series


def demo_data(n=600, seed=11):
    rnd = random.Random(seed)
    records, prices = {}, {}
    for i in range(n):
        rec, ser = _company(i, rnd)
        records[rec["symbol"]] = rec
        prices[rec["symbol"]] = ser
    return records, prices
