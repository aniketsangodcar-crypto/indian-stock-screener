"""Write screening results to a Google Sheet tab named
"Indian Stock Screener - {YYYY-MM-DD}" with Green / Yellow / Red row colours.

Credentials: GOOGLE_CREDENTIALS env var (the service-account JSON as text) or a
local google-service-account.json file. Target spreadsheet: GSHEET_ID env var.
(Service accounts can't own new Drive files, so we add a tab to a sheet you share.)
"""
from __future__ import annotations

import json
import logging
import math
import os
import re

import pandas as pd

from common import ROOT

log = logging.getLogger("screener")

COLUMNS = ["Stock Name", "Ticker", "Mkt Cap", "P/E", "ROE", "ROCE", "D/E",
           "Promoter Holding", "Tests Passed", "Final Status", "Red Flags", "Industry"]
COLORS = {"Green": (0.72, 0.88, 0.73), "Yellow": (1.0, 0.95, 0.70), "Red": (0.96, 0.78, 0.78)}
SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]


def _client():
    import gspread
    from google.oauth2.service_account import Credentials

    raw = os.getenv("GOOGLE_CREDENTIALS", "").strip()
    if raw:
        info = json.loads(raw)
    else:
        path = ROOT / "google-service-account.json"
        if not path.exists():
            return None
        info = json.loads(path.read_text())
    return gspread.authorize(Credentials.from_service_account_info(info, scopes=SCOPES))


def _clean(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    if isinstance(v, float):
        return round(v, 2)
    return v


def write_results(df: pd.DataFrame, date: str, cfg: dict) -> str | None:
    gc = _client()
    sheet_id = os.getenv("GSHEET_ID", "").strip()
    if gc is None or not sheet_id:
        log.warning("Google Sheets skipped (set GOOGLE_CREDENTIALS and GSHEET_ID)")
        return None

    sh = gc.open_by_key(sheet_id)
    prefix = cfg["output"]["sheet_title_prefix"]
    title = f"{prefix} - {date}"
    for ws in sh.worksheets():
        if ws.title == title:
            sh.del_worksheet(ws)

    order = {"Green": 0, "Yellow": 1, "Red": 2}
    data = df.assign(_o=df["Final Status"].map(order)).sort_values(
        ["_o", "Tests Passed"], ascending=[True, False])[COLUMNS]
    rows = [COLUMNS] + [[_clean(v) for v in r] for r in data.itertuples(index=False)]
    ws = sh.add_worksheet(title=title, rows=len(rows) + 5, cols=len(COLUMNS), index=0)
    ws.update(rows, "A1", value_input_option="RAW")

    # colour contiguous status blocks + bold frozen header, in one batch request
    reqs = [{"repeatCell": {
        "range": {"sheetId": ws.id, "startRowIndex": 0, "endRowIndex": 1},
        "cell": {"userEnteredFormat": {"textFormat": {"bold": True}}},
        "fields": "userEnteredFormat.textFormat.bold"}},
        {"updateSheetProperties": {"properties": {"sheetId": ws.id,
         "gridProperties": {"frozenRowCount": 1}}, "fields": "gridProperties.frozenRowCount"}}]
    statuses = list(data["Final Status"])
    start = 0
    for i in range(1, len(statuses) + 1):
        if i == len(statuses) or statuses[i] != statuses[start]:
            r, g, b = COLORS[statuses[start]]
            reqs.append({"repeatCell": {
                "range": {"sheetId": ws.id, "startRowIndex": start + 1, "endRowIndex": i + 1,
                          "startColumnIndex": 0, "endColumnIndex": len(COLUMNS)},
                "cell": {"userEnteredFormat": {"backgroundColor": {"red": r, "green": g, "blue": b}}},
                "fields": "userEnteredFormat.backgroundColor"}})
            start = i
    sh.batch_update({"requests": reqs})

    # prune old daily tabs
    keep = cfg["output"]["keep_last_n_tabs"]
    pat = re.compile(rf"^{re.escape(prefix)} - \d{{4}}-\d{{2}}-\d{{2}}$")
    daily = sorted([w for w in sh.worksheets() if pat.match(w.title)],
                   key=lambda w: w.title, reverse=True)
    for w in daily[keep:]:
        sh.del_worksheet(w)

    log.info("Google Sheet updated: tab '%s' (%d rows)", title, len(rows) - 1)
    return f"https://docs.google.com/spreadsheets/d/{sheet_id}/edit#gid={ws.id}"
