"""Data fetching: stock universe, Screener.in fundamentals (cached), NSE prices,
NSE ASM/GSM lists, and the manual / bank override files.

All network calls fail soft: a failure is logged and the run continues with
whatever data is cached.
"""
from __future__ import annotations

import gzip
import io
import json
import logging
import re
import time
import zipfile
from datetime import datetime, timedelta

import pandas as pd
import requests
from bs4 import BeautifulSoup

from common import CACHE_DIR, DATA_DIR, IST, resolve

log = logging.getLogger("screener")

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
CACHE_FILE = CACHE_DIR / "fundamentals.json.gz"
UNIVERSE_FILE = DATA_DIR / "universe.csv"


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"})
    return s


def _get(session, url, retries=3, **kw):
    for attempt in range(retries):
        try:
            r = session.get(url, timeout=30, **kw)
            if r.status_code == 429:
                wait = 30 * (attempt + 1)
                log.warning("429 from %s, sleeping %ss", url, wait)
                time.sleep(wait)
                continue
            return r
        except requests.RequestException as e:
            log.warning("GET %s failed (%s), attempt %d", url, e, attempt + 1)
            time.sleep(3 * (attempt + 1))
    return None


# ---------------------------------------------------------------- universe
def fetch_universe(cfg: dict, session=None) -> pd.DataFrame:
    """NSE equity list + BSE active equities not on NSE (deduped by ISIN)."""
    session = session or make_session()
    ucfg = cfg["universe"]
    frames = []

    if "NSE" in ucfg["exchanges"]:
        r = _get(session, "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv")
        if r is not None and r.ok:
            df = pd.read_csv(io.StringIO(r.text))
            df.columns = [c.strip() for c in df.columns]
            df = df[df["SERIES"].str.strip().isin(ucfg["nse_series"])]
            frames.append(pd.DataFrame({
                "symbol": df["SYMBOL"].str.strip(),
                "name": df["NAME OF COMPANY"].str.strip(),
                "exchange": "NSE",
                "isin": df["ISIN NUMBER"].str.strip(),
            }))
            log.info("NSE universe: %d", len(frames[-1]))
        else:
            log.warning("NSE equity list unavailable")

    if "BSE" in ucfg["exchanges"]:
        url = ("https://api.bseindia.com/BseIndiaAPI/api/ListofScripData/w?"
               "Group=&Scripcode=&industry=&segment=Equity&status=Active")
        r = _get(session, url, headers={"Referer": "https://www.bseindia.com/"})
        try:
            data = r.json() if r is not None and r.ok else []
            bse = pd.DataFrame({
                "symbol": [str(d.get("SCRIP_CD", "")).strip() for d in data],
                "name": [str(d.get("Scrip_Name", "")).strip() for d in data],
                "exchange": "BSE",
                "isin": [str(d.get("ISIN_NUMBER", "")).strip() for d in data],
            })
            frames.append(bse)
            log.info("BSE universe: %d", len(bse))
        except ValueError:
            log.warning("BSE scrip list unavailable")

    extra = resolve(ucfg.get("extra_file"))
    if extra and extra.exists():
        frames.append(pd.read_csv(extra, dtype=str))

    if not frames:
        if UNIVERSE_FILE.exists():
            log.warning("Using last saved universe file")
            return pd.read_csv(UNIVERSE_FILE, dtype=str)
        raise RuntimeError("No stock universe available (network down and no saved file)")

    uni = pd.concat(frames, ignore_index=True)
    uni = uni[uni["symbol"].astype(bool)]
    has_isin = uni["isin"].fillna("").str.len() > 0
    uni = pd.concat([uni[has_isin].drop_duplicates("isin", keep="first"), uni[~has_isin]])
    uni = uni.drop_duplicates("symbol").reset_index(drop=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    uni.to_csv(UNIVERSE_FILE, index=False)
    log.info("Universe after dedupe: %d stocks", len(uni))
    return uni


# ---------------------------------------------------------------- cache
def load_cache() -> dict:
    if CACHE_FILE.exists():
        with gzip.open(CACHE_FILE, "rt", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with gzip.open(CACHE_FILE, "wt", encoding="utf-8") as f:
        json.dump(cache, f)


def stale_symbols(universe: pd.DataFrame, cache: dict, max_age_days: int) -> list[str]:
    """Missing first, then oldest cached."""
    now = datetime.now(IST)
    missing, old = [], []
    for sym in universe["symbol"]:
        rec = cache.get(sym)
        if not rec:
            missing.append(sym)
            continue
        age = now - datetime.fromisoformat(rec["fetched_at"])
        if age > timedelta(days=max_age_days):
            old.append((rec["fetched_at"], sym))
    return missing + [s for _, s in sorted(old)]


# ---------------------------------------------------------------- screener.in
def _num(text: str):
    t = (text or "").replace(",", "").replace("%", "").replace("₹", "")
    t = t.replace("Cr.", "").replace("\xa0", " ").strip()
    if t in ("", "-", "--"):
        return None
    try:
        return float(t)
    except ValueError:
        return None


def _label(td) -> str:
    t = td.get_text(" ", strip=True).replace("\xa0", " ")
    return re.sub(r"\s*\+\s*$", "", t).strip()


def parse_table(node):
    table = node.find("table") if node is not None else None
    if table is None or table.find("thead") is None:
        return [], {}
    headers = [th.get_text(strip=True) for th in table.find("thead").find_all("th")][1:]
    rows = {}
    for tr in table.find("tbody").find_all("tr"):
        tds = tr.find_all("td")
        if len(tds) > 1:
            rows[_label(tds[0])] = [_num(td.get_text(strip=True)) for td in tds[1:]]
    return headers, rows


def pick(rows: dict, *names):
    lower = {k.lower(): v for k, v in rows.items()}
    for n in names:
        if n.lower() in lower:
            return lower[n.lower()]
    for n in names:
        for k, v in lower.items():
            if k.startswith(n.lower()):
                return v
    return None


def parse_screener_html(html: str, symbol: str) -> dict | None:
    soup = BeautifulSoup(html, "lxml")
    pl_h, pl = parse_table(soup.find(id="profit-loss"))
    if not pl_h or not any(v is not None for vals in pl.values() for v in vals):
        return None
    bs_h, bs = parse_table(soup.find(id="balance-sheet"))
    cf_h, cf = parse_table(soup.find(id="cash-flow"))
    rt_h, rt = parse_table(soup.find(id="ratios"))
    q_h, q = parse_table(soup.find(id="quarters"))
    shp_node = soup.find(id="quarterly-shp") or soup.find(id="shareholding")
    _, shp = parse_table(shp_node)
    yshp_h, yshp = parse_table(soup.find(id="yearly-shp"))

    top = {}
    for li in soup.select("#top-ratios li"):
        name = li.select_one(".name")
        nums = [_num(n.get_text(strip=True)) for n in li.select(".number")]
        if name and nums:
            top[name.get_text(strip=True)] = nums[0]

    h1 = soup.find("h1")
    peers = soup.select("#peers a[href*='/market/']")
    industry = " / ".join(a.get_text(strip=True) for a in peers)

    is_fin_layout = pick(pl, "Financing Profit") is not None or (
        pick(pl, "Sales") is None and pick(pl, "Revenue") is not None)

    ttm_idx = pl_h.index("TTM") if "TTM" in pl_h else None
    annual_idx = [i for i, h in enumerate(pl_h) if h != "TTM"]

    def ann(row):
        return [row[i] for i in annual_idx] if row else []

    def ttm(row):
        return row[ttm_idx] if (row and ttm_idx is not None) else None

    sales = pick(pl, "Sales", "Revenue")
    promoters = pick(shp, "Promoters")
    pledge = None
    for li in soup.select("#analysis li, .pros li, .cons li"):
        m = re.search(r"pledged\s+([\d.]+)\s*%", li.get_text(" ", strip=True), re.I)
        if m:
            pledge = float(m.group(1))
            break
    return {
        "symbol": symbol,
        "name": h1.get_text(strip=True) if h1 else symbol,
        "industry": industry,
        "fin_layout": is_fin_layout,
        "fetched_at": datetime.now(IST).isoformat(timespec="seconds"),
        "price": top.get("Current Price"),
        "mcap": top.get("Market Cap"),
        "pe": top.get("Stock P/E"),
        "book_value": top.get("Book Value"),
        "roce_top": top.get("ROCE"),
        "roe_top": top.get("ROE"),
        "pl": {
            "labels": [pl_h[i] for i in annual_idx],
            "sales": ann(sales),
            "opm": ann(pick(pl, "OPM %", "Financing Margin %")),
            "interest": ann(pick(pl, "Interest")),
            "pbt": ann(pick(pl, "Profit before tax")),
            "net_profit": ann(pick(pl, "Net Profit")),
            "eps": ann(pick(pl, "EPS in Rs")),
            "op_profit": ann(pick(pl, "Operating Profit", "Financing Profit")),
            "depreciation": ann(pick(pl, "Depreciation")),
            "payout": ann(pick(pl, "Dividend Payout")),
        },
        "quarters": {                                  # newest last, as Screener prints them
            "labels": q_h,
            "sales": pick(q, "Sales", "Revenue") or [],
            "op_profit": pick(q, "Operating Profit", "Financing Profit") or [],
            "opm": pick(q, "OPM %", "Financing Margin %") or [],
            "net_profit": pick(q, "Net Profit") or [],
            "eps": pick(q, "EPS in Rs") or [],
        },
        "dividend_yield": top.get("Dividend Yield"),
        "ttm": {
            "sales": ttm(sales), "pbt": ttm(pick(pl, "Profit before tax")),
            "interest": ttm(pick(pl, "Interest")), "eps": ttm(pick(pl, "EPS in Rs")),
        },
        "bs": {
            "labels": bs_h,
            "equity_capital": pick(bs, "Equity Capital") or [],
            "reserves": pick(bs, "Reserves") or [],
            "borrowings": pick(bs, "Borrowings", "Borrowing") or [],
            "other_liabilities": pick(bs, "Other Liabilities") or [],
            "other_assets": pick(bs, "Other Assets") or [],
            "total_assets": pick(bs, "Total Assets") or [],
        },
        "cf": {
            "labels": cf_h,
            "cfo": pick(cf, "Cash from Operating Activity") or [],
            "cfi": pick(cf, "Cash from Investing Activity") or [],
        },
        "roce_hist": {"labels": rt_h, "values": pick(rt, "ROCE %") or []},
        "promoter_pct": next((v for v in reversed(promoters) if v is not None), None)
        if promoters else None,
        "pledge_pct": pledge,
        "debtor_hist": {"labels": rt_h, "values": pick(rt, "Debtor Days") or []},
        "promoter_hist": {"labels": yshp_h, "values": pick(yshp, "Promoters") or []},
    }


def fetch_screener(symbol: str, session, prefer_consolidated=True) -> dict | None:
    paths = ([f"/company/{symbol}/consolidated/", f"/company/{symbol}/"]
             if prefer_consolidated else [f"/company/{symbol}/"])
    for path in paths:
        r = _get(session, "https://www.screener.in" + path)
        if r is None or r.status_code == 404:
            continue
        if not r.ok:
            log.warning("Screener %s -> HTTP %s", symbol, r.status_code)
            continue
        rec = parse_screener_html(r.text, symbol)
        if rec:
            rec["source"] = "screener" + ("-consolidated" if "consolidated" in path else "")
            return rec
    return None


def refresh_fundamentals(universe, cache, cfg, max_fetch=None, session=None,
                         max_age_days=None, deadline=None) -> dict:
    """deadline: time.time() value after which fetching stops (long radar runs)."""
    dcfg = cfg["data"]
    session = session or make_session()
    todo = stale_symbols(universe, cache, max_age_days or dcfg["cache_max_age_days"])
    cap = max_fetch if max_fetch is not None else dcfg["max_fetch_per_run"]
    if cap >= 0:
        todo = todo[:cap]
    log.info("Fetching %d stale/missing stocks from Screener.in", len(todo))
    ok = fail = 0
    for i, sym in enumerate(todo, 1):
        if deadline and time.time() > deadline:
            log.info("Fetch time budget used up after %d stocks", i - 1)
            break
        rec = fetch_screener(sym, session, dcfg["prefer_consolidated"])
        if rec:
            cache[sym] = rec
            ok += 1
        else:
            fail += 1
        if i % 50 == 0:
            log.info("  progress %d/%d (ok=%d fail=%d)", i, len(todo), ok, fail)
            save_cache(cache)
        time.sleep(dcfg["throttle_seconds"])
    log.info("Screener fetch done: ok=%d fail=%d", ok, fail)
    return cache


def load_csv_export(path) -> dict:
    """Optional provider: Screener.in screen export (point-in-time, no history).
    Expected columns (rename yours to match): Name, NSE Code, Market Capitalization,
    Price to Earning, Price to book value, Return on equity, Return on capital employed,
    Debt to equity, Promoter holding, Pledged percentage, Sales growth 3Years,
    Profit growth 3Years, Average return on equity 10Years, OPM, Altman Z Score."""
    df = pd.read_csv(path)
    out = {}
    for _, r in df.iterrows():
        sym = str(r.get("NSE Code") or r.get("BSE Code") or r["Name"]).strip()
        out[sym] = {"symbol": sym, "name": r.get("Name", sym), "flat": r.to_dict(),
                    "fetched_at": datetime.now(IST).isoformat(timespec="seconds"),
                    "source": "csv"}
    return out


# ---------------------------------------------------------------- prices
def fetch_nse_prices(session=None, max_back=7) -> tuple[dict, str | None]:
    """Latest NSE bhavcopy {symbol: (close, previous close, series)}; SM/ST = SME board."""
    session = session or make_session()
    now = datetime.now(IST)
    for back in range(0, max_back + 1):
        d = now - timedelta(days=back)
        url = ("https://nsearchives.nseindia.com/content/cm/"
               f"BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip")
        r = _get(session, url, retries=1)
        if r is None or not r.ok or not r.content.startswith(b"PK"):
            continue
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            df = pd.read_csv(z.open(z.namelist()[0]))
        df = df[df["SctySrs"].isin(["EQ", "BE", "BZ", "SM", "ST"])]
        log.info("NSE bhavcopy %s: %d prices", d.date(), len(df))
        prev = df["PrvsClsgPric"] if "PrvsClsgPric" in df else [None] * len(df)
        return ({s: (c, p, sr) for s, c, p, sr in
                 zip(df["TckrSymb"], df["ClsPric"], prev, df["SctySrs"])},
                str(d.date()))
    log.warning("NSE bhavcopy unavailable; using cached prices")
    return {}, None


def _nse_session():
    s = make_session()
    s.headers.update({"Referer": "https://www.nseindia.com/", "Accept": "application/json"})
    _get(s, "https://www.nseindia.com/", retries=1)   # sets cookies
    return s


def _collect_symbols(obj, out: set):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.lower() == "symbol" and isinstance(v, str):
                out.add(v.strip())
            else:
                _collect_symbols(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _collect_symbols(v, out)


def fetch_asm_gsm(urls: list[str]) -> set[str]:
    s = _nse_session()
    found: set[str] = set()
    for url in urls:
        r = _get(s, url, retries=1)
        try:
            _collect_symbols(r.json(), found)
        except Exception:  # noqa: BLE001 - endpoint may change / block cloud IPs
            log.warning("ASM/GSM list unavailable from %s", url)
    log.info("ASM/GSM symbols: %d", len(found))
    return found


# ---------------------------------------------------------------- overrides
def load_override_csv(path) -> pd.DataFrame:
    p = resolve(path)
    if not p or not p.exists():
        return pd.DataFrame(columns=["ticker"])
    df = pd.read_csv(p, dtype={"ticker": str})
    df["ticker"] = df["ticker"].str.strip()
    return df[~df["ticker"].str.startswith("EXAMPLE")]
