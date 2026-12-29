"""Daily Indian stock screen.

  python scripts/daily_screen.py                 # full run (network)
  python scripts/daily_screen.py --demo          # offline, synthetic data
  python scripts/daily_screen.py --limit 50      # quick test on 50 stocks
  python scripts/daily_screen.py --send-telegram # also send Telegram now

Outputs: output/{date}_results.csv, output/{date}_top10.json, docs/data/*.json (dashboard), logs/{date}.txt,
and a Google Sheet tab when GOOGLE_CREDENTIALS + GSHEET_ID are set.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime

import pandas as pd

from common import DISCLAIMER, IST, OUTPUT_DIR, ROOT, load_rules, resolve, setup_logging, today_ist
import data_sources as ds
from screening import (TEST_COLS, apply_bank_overrides, apply_red_flags,
                       compute_metrics, rank, screen, top_picks,
                       young_picks)


def gather(cfg, args, log) -> tuple[dict, set]:
    """Return ({symbol: record}, asm_gsm_symbols)."""
    if args.demo:
        from demo_data import demo_universe
        log.info("DEMO mode: synthetic data, no network")
        return demo_universe(), set()

    if cfg["data"]["provider"] == "csv":
        path = resolve("data/screener_export.csv")
        log.info("CSV provider: %s", path)
        records = ds.load_csv_export(path)
    else:
        session = ds.make_session()
        uni = ds.fetch_universe(cfg, session)
        limit = args.limit or cfg["universe"].get("limit") or 0
        if limit:
            uni = uni.head(limit)
        cache = ds.load_cache()
        cache = ds.refresh_fundamentals(uni, cache, cfg, args.max_fetch, session)
        ds.save_cache(cache)
        records = {s: cache[s] for s in uni["symbol"] if s in cache}
        missing = len(uni) - len(records)
        if missing:
            log.info("%d stocks not yet cached (picked up in later runs)", missing)

        if cfg["data"]["use_nse_bhavcopy"]:
            prices, _ = ds.fetch_nse_prices(session)
            for sym, rec in records.items():
                px, prev, series = prices.get(sym, (None, None, None))
                if series:
                    rec["nse_series"] = str(series).strip()
                if px and prev:
                    rec["change_pct"] = (float(px) / float(prev) - 1) * 100
                if px and rec.get("price"):
                    if rec.get("mcap"):
                        rec["mcap"] = rec["mcap"] * px / rec["price"]
                    rec["price"] = float(px)
                    rec["price_refreshed"] = True

    asm = set() if args.demo else ds.fetch_asm_gsm(cfg["red_flags"]["nse_asm_urls"])
    return records, asm


WAVE_JSON = "https://aniketsangodcar-crypto.github.io/wave-screener/data.json"
SNAP_EVERY_DAYS = 14          # a new multibagger list every fortnight; past lists are kept unchanged


def wave_returns(log):
    """{symbol: (12-month % change, start date)} from Wave Screener's split-adjusted prices."""
    try:
        import requests
        d = requests.get(WAVE_JSON, timeout=60).json()
        return {s["symbol"]: (s["t"].get("ret_12m"), s["t"].get("ret_12m_from")) for s in d.get("stocks", [])}
    except Exception as e:  # noqa: BLE001
        log.warning("Wave Screener returns unavailable (%s): 12-month moves left blank", e)
        return {}


def write_deeper(records, date, demo, log):
    import deeper
    from datetime import date as _d
    out = ROOT / "docs" / "data"
    snap_dir = out / "multibagger"
    snap_dir.mkdir(parents=True, exist_ok=True)
    idx_path = snap_dir / "index.json"
    idx = json.loads(idx_path.read_text()) if idx_path.exists() else {"snapshots": []}
    last = json.loads((snap_dir / f"{idx['snapshots'][0]}.json").read_text()) if idx["snapshots"] else None
    if demo:                                   # synthetic 12-month moves so the page can be previewed
        import random
        rnd = random.Random(7)
        rets = {s: (round(rnd.uniform(-45, 120), 1), "2098-01-01") for s in records}
    else:
        rets = wave_returns(log)
    page = deeper.build(records, rets, date, last)
    page["generated_at"] = datetime.now(IST).isoformat(timespec="seconds")
    page["demo"] = demo
    (out / "deeper.json").write_text(json.dumps(page, separators=(",", ":"), default=str))
    due = not last or (_d.fromisoformat(date) - _d.fromisoformat(last["date"])).days >= SNAP_EVERY_DAYS
    if due and not demo:
        snap = {"date": date, "symbols": [r["s"] for r in page["multibagger"]["rows"]], "rows": page["multibagger"]["rows"]}
        (snap_dir / f"{date}.json").write_text(json.dumps(snap, separators=(",", ":"), default=str))
        idx["snapshots"] = [date] + [d for d in idx["snapshots"] if d != date]
        idx_path.write_text(json.dumps(idx))
    log.info("Deeper: %d companies | multibagger %d | turnaround %d | 12m prices for %d",
             page["coverage"]["companies"], len(page["multibagger"]["rows"]),
             len(page["turnaround"]["rows"]), page["coverage"]["with_12m_price"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="offline synthetic data")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-fetch", type=int, default=None)
    ap.add_argument("--date", default=today_ist())
    ap.add_argument("--no-sheet", action="store_true")
    ap.add_argument("--send-telegram", action="store_true")
    ap.add_argument("--rules", default=None)
    args = ap.parse_args(argv)

    date = args.date
    log = setup_logging(date)
    cfg = load_rules(args.rules)
    t0 = time.time()
    log.info("=== Indian Stock Screener run %s ===", date)

    if cfg["schedule"].get("skip_weekends") and datetime.now(IST).weekday() >= 5:
        log.info("Weekend - skipping per config")
        return 0

    records, asm = gather(cfg, args, log)
    if not records:
        log.error("No fundamentals available; aborting")
        return 1

    rows = []
    for sym, rec in records.items():
        try:
            rows.append(compute_metrics(rec, cfg))
        except Exception as e:  # noqa: BLE001 - one bad page must not kill the run
            log.warning("metrics failed for %s: %s", sym, e)
    df = pd.DataFrame(rows)

    df = apply_bank_overrides(df, ds.load_override_csv(cfg["financials"]["metrics_file"]))
    manual = ds.load_override_csv(cfg["red_flags"]["manual_file"])
    if args.demo:
        manual = pd.DataFrame([{"ticker": "DEMOPLDG", "pledge_pct": 35,
                                "auditor_resigned": "false", "rpt_pct_revenue": 0,
                                "asm_gsm": "false"}])
    df = apply_red_flags(df, cfg, asm, manual)
    df = rank(screen(df, cfg), cfg)
    from target import add_targets
    df = add_targets(df, cfg)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_DIR / f"{date}_results.csv", index=False)
    picks = top_picks(df, cfg)
    young = young_picks(df, cfg)
    payload = {"date": date, "generated_at": datetime.now(IST).isoformat(timespec="seconds"),
               "universe_screened": len(df), "demo": args.demo, "disclaimer": DISCLAIMER,
               "picks": json.loads(picks.to_json(orient="records")),
               "young_picks": json.loads(young.to_json(orient="records"))}
    (OUTPUT_DIR / f"{date}_top10.json").write_text(json.dumps(payload, indent=2))
    import dashboard_data
    dashboard_data.write(df, picks, date, {
        "young": list(young["Ticker"]),
        "generated_at": payload["generated_at"], "universe_screened": len(df), "demo": args.demo})

    try:
        write_deeper(records, date, args.demo, log)
    except Exception as e:  # noqa: BLE001 - the Deeper page must never stop the daily screen
        log.warning("deeper page data failed: %s", e)

    counts = df["Final Status"].value_counts().to_dict()
    log.info("Screened %d | Green %d | Yellow %d | Red %d | flagged %d",
             len(df), counts.get("Green", 0), counts.get("Yellow", 0), counts.get("Red", 0),
             int((df["Red Flags"] != "").sum()))
    for col in TEST_COLS:
        log.info("  %-16s pass=%d", col, int((df[col] == "PASS").sum()))
    log.info("Top picks: %s", ", ".join(picks["Ticker"]) or "none")

    if not args.no_sheet:
        try:
            from gsheet_writer import write_results
            url = write_results(df, date, cfg)
            if url:
                log.info("Sheet: %s", url)
        except Exception as e:  # noqa: BLE001
            log.error("Google Sheets write failed: %s", e)

    if args.send_telegram:
        import telegram_bot
        telegram_bot.main(["--date", date])

    log.info("Done in %.0fs", time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
