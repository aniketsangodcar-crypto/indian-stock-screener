"""One-line stock reasons from a free LLM tier (Gemini or Groq).

One batched request for all picks; falls back to rule-based reasons on any error.
"""
from __future__ import annotations

import json
import logging
import os
import re

import requests

log = logging.getLogger("screener")

PROMPT = """You write one-line notes for an educational Indian stock screener.
For each stock below, write ONE factual line (max 18 words) explaining why it
passed the screen, using only the numbers given. No buy/sell advice, no price targets.
Return ONLY a JSON object mapping ticker to the line.

{rows}"""


def _provider(cfg: dict, key: str) -> str:
    p = cfg["llm"].get("provider", "auto")
    if p != "auto":
        return p
    return "groq" if key.startswith("gsk_") else "gemini"


def _call(cfg: dict, key: str, prompt: str) -> str:
    if _provider(cfg, key) == "groq":
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": cfg["llm"]["groq_model"], "temperature": 0.3,
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=60)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    models = cfg["llm"]["gemini_model"]
    models = [models] if isinstance(models, str) else models
    last = None
    for model in models:  # first model that exists wins (Google retires names over time)
        r = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            headers={"x-goog-api-key": key},
            json={"contents": [{"parts": [{"text": prompt}]}],
                  "generationConfig": {"temperature": 0.3}},
            timeout=60)
        if r.status_code == 404:
            log.warning("Gemini model %s not found, trying next", model)
            last = r
            continue
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    last.raise_for_status()


def one_liners(picks: list[dict], cfg: dict, fallback) -> dict[str, str]:
    reasons = {p["Ticker"]: fallback(p) for p in picks}
    key = (os.getenv("GEMINI_API_KEY") or os.getenv("GPT_API_KEY") or "").strip()
    if not key or not picks:
        log.info("No GEMINI_API_KEY; using rule-based reasons")
        return reasons
    fields = ["Ticker", "Stock Name", "Tests Passed", "P/E", "P/B", "ROE Avg",
              "ROCE", "D/E", "Sales CAGR", "PAT CAGR", "Is Financial", "ROA"]
    rows = "\n".join(json.dumps({k: (round(v, 1) if isinstance(v, float) else v)
                                 for k, v in p.items() if k in fields}) for p in picks)
    try:
        text = _call(cfg, key, PROMPT.format(rows=rows))
        m = re.search(r"\{.*\}", text, re.S)
        data = json.loads(m.group(0)) if m else {}
        for tk, line in data.items():
            if tk in reasons and isinstance(line, str) and line.strip():
                reasons[tk] = line.strip()
        log.info("LLM reasons received for %d stocks", len(data))
    except Exception as e:  # noqa: BLE001
        log.warning("LLM call failed (%s); using rule-based reasons", e)
    return reasons
