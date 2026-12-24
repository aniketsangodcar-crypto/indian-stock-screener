> **Moved.** This tool now lives in [wave-screener](https://github.com/aniketsangodcar-crypto/wave-screener/tree/main/tools/value) and at https://aniketsangodcar-crypto.github.io/wave-screener/value/. This repo is kept for its history.

# Indian Stock Screener (NSE + BSE)

Screens ~5,000 NSE/BSE stocks every morning with a 7-test quality-and-value framework, writes the results to a Google Sheet, and posts the **Top 10 Value Picks** to Telegram with a one-line AI note per stock.

> **Educational content only. Not SEBI-registered investment advice. Do your own research before investing.**

| When (IST) | What |
|---|---|
| 09:00 | GitHub Actions runs `scripts/daily_screen.py` → Google Sheet tab + `output/` + `logs/` |
| 09:30 | GitHub Actions runs `scripts/telegram_bot.py` → Top 10 to your channel |

## Repo layout

```
app/streamlit_app.py          Manual UI: move threshold sliders, re-screen instantly
rules/screening_rules.yaml    All thresholds (edit here, no code changes)
rules/manual_flags.csv        Your pledge %, auditor resignation, RPT %, ASM/GSM overrides
rules/bank_metrics.csv        GNPA / CAR / NIM for banks and NBFCs
scripts/daily_screen.py       Main run (fetch → metrics → 7 tests → flags → rank → outputs)
scripts/data_sources.py       Universe, Screener.in scraper + cache, NSE prices, ASM/GSM
scripts/screening.py          The 7 tests, bank logic, red flags, ranking
scripts/gsheet_writer.py      Google Sheets writer (gspread)
scripts/telegram_bot.py       Telegram message
scripts/llm.py                Gemini / Groq one-liners (rule-based fallback)
scripts/demo_data.py          Synthetic data for offline testing
tests/test_screening.py       pytest
.github/workflows/daily_screen.yml
```

## Quick start (local)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/daily_screen.py --demo --no-sheet        # offline test, fake data
python scripts/telegram_bot.py --dry-run                # prints the Telegram message
python scripts/daily_screen.py --limit 50               # real data, first 50 stocks
python scripts/daily_screen.py                          # full run
streamlit run app/streamlit_app.py                      # UI
pytest -q                                               # tests
```

For local Sheets/Telegram, put `google-service-account.json` in the repo root (git-ignored) and export `GSHEET_ID`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `GEMINI_API_KEY`.

## Setup

### 1. Google Sheet (service account)
1. [Google Cloud Console](https://console.cloud.google.com/) → create a project → **APIs & Services → Enable APIs** → enable **Google Sheets API**.
2. **IAM & Admin → Service Accounts → Create** → open it → **Keys → Add key → JSON**. A `.json` file downloads.
3. Create a blank Google Sheet. Share it (Editor) with the service account's `client_email` from the JSON.
4. Copy the sheet ID from its URL: `docs.google.com/spreadsheets/d/<THIS_PART>/edit`.

Each run adds a tab named **`Indian Stock Screener - YYYY-MM-DD`** (Green = 7/7, Yellow = 5–6, Red = rest) and deletes tabs older than `keep_last_n_tabs` (Sheets caps a file at 10M cells). A tab inside one sheet is used because service accounts can't create files in your Drive.

### 2. Telegram bot
1. In Telegram, message **@BotFather** → `/newbot` → copy the **bot token**.
2. Create a channel, add the bot as an **admin** (permission: post messages).
3. Chat ID: `@yourchannelname` for a public channel, or for a private one post a message, open `https://api.telegram.org/bot<TOKEN>/getUpdates` and copy the `-100…` id.

### 3. Free LLM key (for the one-liners)
- **Gemini:** [Google AI Studio](https://aistudio.google.com/apikey) → *Create API key* (starts `AIza…`). Tries `gemini-flash-latest` first, then older names listed in the YAML.
- **Groq:** [console.groq.com/keys](https://console.groq.com/keys) (starts `gsk_…`). Default model `llama-3.3-70b-versatile`.

The provider is auto-detected from the key prefix. Without a key, rule-based reasons are used.

### 4. GitHub Secrets
Repo → **Settings → Secrets and variables → Actions → New repository secret**:

| Secret | Value |
|---|---|
| `GOOGLE_CREDENTIALS` | Entire contents of the service-account JSON file |
| `GSHEET_ID` | Sheet ID from step 1 |
| `TELEGRAM_BOT_TOKEN` | From @BotFather |
| `TELEGRAM_CHAT_ID` | `@channel` or `-100…` |
| `GEMINI_API_KEY` | Gemini key (a Groq `gsk_` key also works here) |

Then **Settings → Actions → General → Workflow permissions → Read and write** (lets the job commit `output/` and `logs/`).

### 5. First run
**Actions → Daily Indian Stock Screen → Run workflow.** Try `demo: true` first to check Sheets + Telegram end to end, then a real run.

## How data works

- **Universe:** NSE `EQUITY_L.csv` (EQ/BE/BZ) + BSE active equities not on NSE, deduped by ISIN → `data/universe.csv`.
- **Fundamentals:** public Screener.in company pages (consolidated, falling back to standalone): 10–12 years of P&L, balance sheet, cash flow, ROCE, shareholding. Cached in `data/cache/` (GitHub Actions cache). Fundamentals change quarterly, so each run refreshes up to `max_fetch_per_run` (900) stale pages at a polite 1.5 s each; **the first full build of ~5,000 stocks takes about 6 daily runs** (or trigger manual runs with a larger `max_fetch`).
- **Model target price:** `scripts/target.py` — 2-year EPS × capped P/E, blended with a justified P/B check; bear/base/bull and a "path to target" for every stock. A mechanical estimate, not a recommendation.
- **Daily prices:** NSE bhavcopy refreshes price, P/E (price ÷ TTM EPS), P/B and market cap for NSE stocks every day.
- **Alternative:** set `data.provider: csv` and drop a Screener.in screen export at `data/screener_export.csv` (column names listed in `load_csv_export`). Exports have no year-by-year history, so Test 1's every-year floor and Test 6 are approximated.
- Tapetide MCP isn't used: MCP servers aren't callable from a GitHub Actions job.

All network sources fail soft: errors are logged and the run continues on cached data.

## The 7 tests

| # | Test | Non-financials | Banks / NBFCs |
|---|---|---|---|
| 1 | Profitability | 10y avg ROE > 15% and no year < 15% (≥5 years of data) | same |
| 2 | Valuation | P/E < 25 and P/B < 3 | same |
| 3 | Competitive advantage | ROCE > 18% and OPM stable/rising (latest ≥ 5y avg − 2pp, trend ≥ −0.5pp/yr) | ROA > 1.2% and NIM > 3% |
| 4 | Growth | 3y Sales CAGR > 15% and 3y PAT CAGR > 15% | same |
| 5 | Balance sheet | Debt/Equity < 0.5 | GNPA < 3% and CAR > 15% |
| 6 | Cash flow | FCF > 0 for 5+ consecutive years (FCF ≈ CFO + CFI) | N/A (counts as pass) |
| 7 | Financial safety | Altman Z > 3.0 and pledge < 20% | pledge < 20% |

Lenders are detected from Screener's bank-style P&L ("Financing Profit"), plus `force_financial` / `force_non_financial` lists. **GNPA and CAR aren't on free public pages** — fill `rules/bank_metrics.csv` (NIM is estimated from interest earned − expended over average assets if you leave it blank). Without them, lenders get `NA` on Test 5.

Missing data shows as `NA` and counts as a fail by default (`missing_data_counts_as_fail`).

Note: Tests 1 and 2 together are strict, since P/B ≈ P/E × ROE. At ROE 20%, P/B < 3 means P/E below ~15. Expect few Greens; loosen in the YAML if you like.

## Red flags (excluded from the Top 10)

| Flag | Source |
|---|---|
| Promoter pledge > 20% | `rules/manual_flags.csv` (no reliable free bulk feed) |
| Auditor resignation | `rules/manual_flags.csv` |
| Related-party transactions > 5% of revenue | `rules/manual_flags.csv` |
| ASM / GSM | NSE's unofficial JSON endpoints (often block cloud IPs) + manual file |

## Approximations to know about

- Altman Z uses the original manufacturing formula with Screener line items: working capital ≈ Other Assets − Other Liabilities, retained earnings ≈ Reserves, EBIT = PBT + Interest.
- FCF ≈ Cash from Operations + Cash from Investing (conservative; Screener doesn't split capex).
- ROE is computed per year on average equity (Equity Capital + Reserves).
- Scraping Screener.in is subject to its terms of use. Keep the throttle and run it for personal use.

## Notes on the schedule

- Cron is UTC: `30 3 * * *` = 09:00 IST, `0 4 * * *` = 09:30 IST. GitHub can start scheduled runs 5–30 minutes late at busy times.
- If the 09:00 run hasn't finished by 09:30, the Telegram job sends the latest available screen and labels its date.
- The daily commit keeps the repo active, so GitHub won't auto-disable the schedule after 60 days.

---

**Disclaimer:** Educational content only. Not SEBI-registered investment advice. Do your own research before investing.
