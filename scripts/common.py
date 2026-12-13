"""Shared helpers: paths, config, IST dates, logging."""
from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

ROOT = Path(__file__).resolve().parents[1]
RULES_FILE = ROOT / "rules" / "screening_rules.yaml"
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
OUTPUT_DIR = ROOT / "output"
LOG_DIR = ROOT / "logs"
IST = ZoneInfo("Asia/Kolkata")

DISCLAIMER = ("Educational content only. Not SEBI-registered investment advice. "
              "Do your own research before investing.")


def today_ist() -> str:
    return datetime.now(IST).strftime("%Y-%m-%d")


def load_rules(path: str | Path | None = None) -> dict:
    with open(path or RULES_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(rel: str | None) -> Path | None:
    if not rel:
        return None
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p


def setup_logging(date: str, name: str = "screener") -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    fh = logging.FileHandler(LOG_DIR / f"{date}.txt", encoding="utf-8")
    sh = logging.StreamHandler(sys.stdout)
    for h in (fh, sh):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger
