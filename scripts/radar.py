"""Multibagger Radar - deep scan every 15 days.

  python scripts/radar.py --demo            # offline, synthetic data
  python scripts/radar.py --limit 300       # quick real run
  python scripts/radar.py                   # full run (hours: refreshes every stock)

1. Refresh fundamentals for the whole universe (time-boxed) and monthly prices.
2. Backtest: for each past decision date (1 July of each vintage year) build the features
   each stock had then, and label whether its price rose >= target_multiple within the horizon.
3. Learn a logistic model on the training vintages, judge it on the later (unseen) vintages.
4. Refit on every vintage and score today's stocks -> the radar list.
Writes docs/data/radar/latest.json for docs/radar.html.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

from common import DISCLAIMER, IST, ROOT, load_rules, setup_logging, today_ist
from radar_features import FEATURES, features_at
from radar_prices import latest_price, price_at

RADAR_RULES = ROOT / "rules" / "radar_rules.yaml"
OUT_DIR = ROOT / "docs" / "data" / "radar"


def _ok(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def mcap_then(rec, p_then, p_now, mcap_now):
    """Market cap at a past date: today's cap scaled by the split-adjusted price
    (ignores shares issued since - see dilution3)."""
    if _ok(p_then) and _ok(p_now) and p_now > 0 and _ok(mcap_now):
        return mcap_now * p_then / p_now
    return None


def passes_gates(f, g) -> bool:
    if not f or not _ok(f.get("_mcap")):
        return False
    if not (g["min_mcap_cr"] <= f["_mcap"] <= g["max_mcap_cr"]):
        return False
    if f["_years"] < g["min_years_history"]:
        return False
    if g["require_profit"] and not (_ok(f["_np"]) and f["_np"] > 0):
        return False
    if _ok(f.get("de")) and f["de"] > g["max_de"]:
        return False
    return True


# ---------------------------------------------------------------- datasets
def vintage_rows(records, prices, year, rr):
    bt, g = rr["backtest"], rr["gates"]
    t0 = f"{year}-06"
    t_end = f"{year + bt['horizon_years']}-06"
    rows = []
    for sym, rec in records.items():
        ser = prices.get(sym)
        p0, pe_ = price_at(ser, t0), price_at(ser, t_end)
        p12 = price_at(ser, f"{year - 1}-06")
        pnow, _ = latest_price(ser)
        f = features_at(rec, year, mcap_then(rec, p0, pnow, rec.get("mcap")), p0, p12)
        if not passes_gates(f, g) or not _ok(pe_):
            continue
        f.update({"symbol": sym, "name": rec.get("name", sym), "vintage": year,
                  "ret": pe_ / p0, "label": int(pe_ / p0 >= bt["target_multiple"]),
                  "ret_to_now": (pnow / p0) if _ok(pnow) else None})
        rows.append(f)
    return pd.DataFrame(rows)


def live_rows(records, prices, rr):
    rows = []
    for sym, rec in records.items():
        ser = prices.get(sym)
        pnow, ym = latest_price(ser)
        price = rec.get("price") or pnow
        p12 = price_at(ser, _shift(ym, -12)) if ym else None
        f = features_at(rec, None, rec.get("mcap"), pnow, p12)
        if not passes_gates(f, rr["gates"]):
            continue
        f.update({"symbol": sym, "name": rec.get("name", sym), "industry": rec.get("industry", ""),
                  "price": price, "fy": f["_label"]})
        rows.append(f)
    return pd.DataFrame(rows)


def _shift(ym, months):
    y, m = map(int, ym.split("-"))
    m += months
    y += (m - 1) // 12
    m = (m - 1) % 12 + 1
    return f"{y:04d}-{m:02d}"


# ---------------------------------------------------------------- model
def rank_features(df, cols):
    """Percentile rank within each date (0..1); missing -> 0.5 (neutral)."""
    out = df.copy()
    grp = out["vintage"] if "vintage" in out else pd.Series(0, index=out.index)
    for c in cols:
        out[c + "_r"] = out.groupby(grp)[c].rank(pct=True).fillna(0.5)
    return out


def fit(train, cols, C):
    from sklearn.linear_model import LogisticRegression
    X = train[[c + "_r" for c in cols]].values - 0.5
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000)
    m.fit(X, train["label"].values)
    return m


def score(m, df, cols):
    X = df[[c + "_r" for c in cols]].values - 0.5
    return m.predict_proba(X)[:, 1]


def evaluate(df, top_n):
    out = []
    for v, d in df.groupby("vintage"):
        d = d.sort_values("score", ascending=False)
        top = d.head(top_n)
        out.append({"vintage": int(v), "stocks": len(d), "base_rate": round(d["label"].mean() * 100, 1),
                    "top_hit_rate": round(top["label"].mean() * 100, 1),
                    "top_hits": int(top["label"].sum()), "top_n": len(top),
                    "lift": round(top["label"].mean() / d["label"].mean(), 2) if d["label"].mean() else None,
                    "median_ret_top": round(top["ret"].median(), 2), "median_ret_all": round(d["ret"].median(), 2),
                    "multibaggers_total": int(d["label"].sum()),
                    "caught_share": round(top["label"].sum() / d["label"].sum() * 100, 1) if d["label"].sum() else None})
    return out


def _describe(c, row):
    hi, lo = FEATURES[c]
    return hi if row[c + "_r"] >= 0.5 else lo


def reasons(row, coefs, cols, k=3):
    """Traits pushing the score up (strengths) and down (watch), worded by where the stock sits."""
    contrib = {c: coefs[c] * (row[c + "_r"] - 0.5) for c in cols}
    best = sorted(contrib, key=contrib.get, reverse=True)[:k]
    weak = sorted(contrib, key=contrib.get)[:2]
    return ([_describe(c, row) for c in best if contrib[c] > 0],
            [_describe(c, row) for c in weak if contrib[c] < 0])


# ---------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--budget-min", type=float, default=None)
    ap.add_argument("--no-fetch", action="store_true", help="use cached data only")
    ap.add_argument("--telegram", action="store_true", help="send the top 10 to Telegram")
    a = ap.parse_args(argv)
    date = today_ist()
    log = setup_logging(date, "screener")
    rr = yaml.safe_load(open(RADAR_RULES, encoding="utf-8"))
    cfg = load_rules()
    t0 = time.time()
    log.info("=== Multibagger Radar %s ===", date)

    if a.demo:
        from radar_demo import demo_data
        records, prices = demo_data()
    else:
        import data_sources as ds
        from radar_prices import fetch_prices, load_prices
        session = ds.make_session()
        uni = ds.fetch_universe(cfg, session)
        if a.limit:
            uni = uni.head(a.limit)
        cache = ds.load_cache()
        if not a.no_fetch:
            budget = (a.budget_min or rr["run"]["fetch_budget_minutes"]) * 60
            cache = ds.refresh_fundamentals(uni, cache, cfg, max_fetch=-1, session=session,
                                            max_age_days=rr["run"]["refresh_older_than_days"],
                                            deadline=time.time() + budget)
            ds.save_cache(cache)
        pdata = load_prices() if a.no_fetch else fetch_prices(uni)
        records = {s: cache[s] for s in uni["symbol"] if s in cache and "pl" in cache[s]}
        prices = pdata["series"]
    log.info("Records: %d | price series: %d", len(records), len(prices))

    bt = rr["backtest"]
    cols = list(FEATURES)
    frames = [vintage_rows(records, prices, y, rr) for y in bt["vintages"]]
    hist = pd.concat([f for f in frames if len(f)], ignore_index=True) if any(len(f) for f in frames) else pd.DataFrame()
    if hist.empty or hist["label"].sum() < 5:
        log.error("Not enough history to backtest (%d rows, %d multibaggers)", len(hist),
                  int(hist["label"].sum()) if len(hist) else 0)
        return 1
    coverage = {c: float(hist[c].notna().mean()) for c in cols}
    cols = [c for c in cols if coverage[c] >= rr["model"]["min_feature_coverage"]]
    log.info("Backtest rows %d, multibaggers %d, features used %d", len(hist), int(hist["label"].sum()), len(cols))

    hist = rank_features(hist, cols)
    train = hist[hist["vintage"].isin(bt["train_vintages"])]
    test = hist[hist["vintage"].isin(bt["test_vintages"])].copy()
    m = fit(train, cols, rr["model"]["regularisation_C"])
    hist["score"] = score(m, hist, cols)
    test["score"] = score(m, test, cols)
    ev_test = evaluate(test, bt["top_n"])
    ev_train = evaluate(hist[hist["vintage"].isin(bt["train_vintages"])], bt["top_n"])
    for e in ev_train + ev_test:
        log.info("  %s %d: top-%d hit %.1f%% vs base %.1f%% (lift %s)", "test " if e in ev_test else "train",
                 e["vintage"], e["top_n"], e["top_hit_rate"], e["base_rate"], e["lift"])

    # past picks, as the out-of-sample model would have ranked them
    past = []
    for v, d in test.groupby("vintage"):
        d = d.sort_values("score", ascending=False).head(15)
        past.append({"vintage": int(v), "picks": [{"symbol": r.symbol, "name": r.name, "ret": round(r.ret, 2),
                     "ret_to_now": round(r.ret_to_now, 2) if _ok(r.ret_to_now) else None,
                     "hit": bool(r.label)} for r in d.itertuples()]})

    # final model on all vintages -> today's radar
    final = fit(hist, cols, rr["model"]["regularisation_C"])
    coefs = dict(zip(cols, final.coef_[0]))
    live = live_rows(records, prices, rr)
    if live.empty:
        log.error("No stocks passed the gates today")
        return 1
    live["vintage"] = 0
    live = rank_features(live, cols)
    live["score"] = score(final, live, cols)
    live["pct"] = live["score"].rank(pct=True) * 100
    live = live.sort_values("score", ascending=False)
    top = live.head(rr["output"]["radar_size"])

    radar = []
    for _, r in top.iterrows():
        good, weak = reasons(r, coefs, cols)
        radar.append({
            "symbol": r["symbol"], "name": r["name"], "industry": r.get("industry", ""),
            "score": round(float(r["score"]) * 100, 1), "percentile": round(float(r["pct"]), 1),
            "price": _r(r.get("price")), "mcap": _r(r["_mcap"], 0), "fy": r["fy"],
            "pe": _r(100 / r["earn_yield"]) if _ok(r["earn_yield"]) and r["earn_yield"] > 0 else None,
            **{c: _r(r.get(c)) for c in FEATURES},
            "strengths": good, "watch": weak})

    payload = {
        "date": date, "generated_at": datetime.now(IST).isoformat(timespec="seconds"),
        "demo": a.demo, "disclaimer": DISCLAIMER,
        "settings": {"target_multiple": bt["target_multiple"], "horizon_years": bt["horizon_years"],
                     "top_n": bt["top_n"], "train_vintages": bt["train_vintages"],
                     "test_vintages": bt["test_vintages"], "gates": rr["gates"]},
        "universe": {"records": len(records), "passed_gates_today": int(len(live)),
                     "backtest_rows": int(len(hist)), "multibaggers_in_history": int(hist["label"].sum())},
        "backtest": {"train": ev_train, "test": ev_test, "past_picks": past},
        "weights": sorted([{"feature": c, "label": FEATURES[c][0] if w >= 0 else FEATURES[c][1],
                            "weight": round(float(w), 3),
                            "coverage": round(coverage[c] * 100)} for c, w in coefs.items()],
                          key=lambda x: -abs(x["weight"])),
        "radar": radar,
        "runtime_min": round((time.time() - t0) / 60, 1),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, separators=(",", ":"), default=float)
    (OUT_DIR / "latest.json").write_text(text)
    (OUT_DIR / f"{date}.json").write_text(text)
    runs = sorted({p.stem for p in OUT_DIR.glob("????-??-??.json")}, reverse=True)
    (OUT_DIR / "runs.json").write_text(json.dumps(runs[:24]))
    log.info("Radar: %d names; out-of-sample hit rate %s; done in %.1f min", len(radar),
             [float(e["top_hit_rate"]) for e in ev_test], payload["runtime_min"])
    if a.telegram:
        send_telegram(payload, log)
    return 0


def send_telegram(p, log):
    import html
    import os
    import requests
    tok, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    t = p["backtest"]["test"]
    hit = sum(e["top_hit_rate"] for e in t) / len(t)
    base = sum(e["base_rate"] for e in t) / len(t)
    lines = [f"📡 <b>Multibagger Radar · {p['date']}</b>",
             f"Scanned {p['universe']['records']:,} companies. On unseen years the top "
             f"{p['settings']['top_n']} hit {p['settings']['target_multiple']}× in "
             f"{p['settings']['horizon_years']} yrs {hit:.0f}% of the time vs {base:.0f}% at random.", ""]
    for i, r in enumerate(p["radar"][:10], 1):
        lines.append(f"{i}. <b>{html.escape(r['name'])}</b> ({html.escape(str(r['symbol']))}) · "
                     f"score {r['score']:.0f} · ₹{r['mcap'] or 0:,.0f} Cr")
        lines.append("    " + html.escape(", ".join(r["strengths"])))
    lines += ["", "Full list: https://aniketsangodcar-crypto.github.io/indian-stock-screener/radar.html",
              f"<i>{html.escape(DISCLAIMER)}</i>"]
    text = "\n".join(lines)[:4000]
    if not tok or not chat:
        print(text)
        return
    r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                      json={"chat_id": chat, "text": text, "parse_mode": "HTML",
                            "disable_web_page_preview": True}, timeout=30)
    log.info("Telegram: %s", "sent" if r.ok else r.text)


def _r(v, d=2):
    return round(float(v), d) if _ok(v) else None


if __name__ == "__main__":
    sys.exit(main())
