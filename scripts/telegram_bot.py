"""Send "Top 10 Value Picks for {date}" to Telegram with one-line LLM reasons.

Usage:
  python scripts/telegram_bot.py            # today's picks (falls back to latest)
  python scripts/telegram_bot.py --dry-run  # print instead of sending
Env: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, GEMINI_API_KEY (optional)
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sys
from datetime import datetime

import requests

from common import DISCLAIMER, OUTPUT_DIR, load_rules, setup_logging, today_ist
from llm import one_liners
from screening import reason_fallback


def latest_picks(date: str):
    exact = OUTPUT_DIR / f"{date}_top10.json"
    if exact.exists():
        return date, json.loads(exact.read_text())
    files = sorted(OUTPUT_DIR.glob("*_top10.json"))
    if not files:
        return None, None
    f = files[-1]
    return f.name.split("_")[0], json.loads(f.read_text())


def build_message(date: str, data_date: str, picks: list[dict], reasons: dict,
                  young: list[dict] | None = None) -> str:
    nice = datetime.strptime(date, "%Y-%m-%d").strftime("%d %b %Y")
    lines = [f"📈 <b>Top {len(picks)} Value Picks for {nice}</b>"]
    if data_date != date:
        lines.append(f"<i>(latest screen available: {data_date})</i>")
    lines.append("")
    if not picks:
        lines.append("No stocks cleared the screen today.")
    for i, p in enumerate(picks, 1):
        status = "🟢" if p["Final Status"] == "Green" else "🟡"
        note = reasons.get(p["Ticker"], {})
        if isinstance(note, str):
            note = {"why": note, "path": ""}
        lines.append(f"{i}. {status} <b>{html.escape(str(p['Stock Name']))}</b> "
                     f"({html.escape(str(p['Ticker']))}) · {p['Tests Passed']}/7")
        cmp_, tgt, up = p.get("Price"), p.get("Target Price"), p.get("Upside %")
        if cmp_ and tgt:
            cap = ", growth capped" if p.get("Growth Capped") else ""
            lines.append(f"    CMP ₹{cmp_:,.1f} → model target ₹{tgt:,.0f} ({up:+.0f}%, 2y{cap})")
        lines.append(f"    {html.escape(note.get('why', ''))}")
        if note.get("path"):
            lines.append(f"    <i>Path: {html.escape(note['path'])}</i>")
    if young:
        lines += ["", "🌱 <b>Young / SME watch</b> <i>(listed &lt; 5y or SME board; higher risk)</i>"]
        for p in young:
            cfo = p.get("CFO/PAT")
            lines.append(f"• {html.escape(str(p['Stock Name']))} ({html.escape(str(p['Ticker']))})"
                         f" · {p['Tests Passed']}/7" + (f" · CFO/PAT {cfo:.1f}x" if cfo else ""))
    lines += ["", f"<i>{DISCLAIMER}</i>"]
    text = "\n".join(lines)
    if len(text) > 4000:  # Telegram limit: drop the path lines first
        text = "\n".join(l for l in lines if not l.startswith("    <i>Path"))
    return text[:4000]


def send(text: str) -> None:
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    chat = os.environ["TELEGRAM_CHAT_ID"]
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      json={"chat_id": chat, "text": text, "parse_mode": "HTML",
                            "disable_web_page_preview": True}, timeout=30)
    if not r.ok:
        raise RuntimeError(f"Telegram error {r.status_code}: {r.text}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=today_ist())
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    log = setup_logging(a.date)
    cfg = load_rules()

    data_date, payload = latest_picks(a.date)
    if payload is None:
        log.error("No screening output found in /output")
        return 1
    picks = payload["picks"]
    reasons = one_liners(picks, cfg, reason_fallback)
    try:
        import dashboard_data
        dashboard_data.add_reasons(data_date, reasons)
    except Exception as e:  # noqa: BLE001
        log.warning("Could not add reasons to dashboard: %s", e)
    text = build_message(a.date, data_date, picks, reasons, payload.get("young_picks") or [])

    if a.dry_run or not os.getenv("TELEGRAM_BOT_TOKEN") or not os.getenv("TELEGRAM_CHAT_ID"):
        if not a.dry_run:
            log.warning("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set; printing message")
        print(text)
        return 0
    send(text)
    log.info("Telegram message sent (%d picks)", len(picks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
