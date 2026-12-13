"""Manual UI: tweak thresholds and re-screen the latest results instantly.

  streamlit run app/streamlit_app.py
"""
import copy
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from common import DISCLAIMER, OUTPUT_DIR, load_rules  # noqa: E402
from screening import TEST_COLS, rank, screen  # noqa: E402

st.set_page_config(page_title="Indian Stock Screener", layout="wide")
st.title("🇮🇳 Indian Stock Screener — 7-Test Framework")
st.caption(DISCLAIMER)

files = sorted(OUTPUT_DIR.glob("*_results.csv"), reverse=True)
if not files:
    st.warning("No results yet. Run `python scripts/daily_screen.py --demo` (offline) "
               "or `python scripts/daily_screen.py` first.")
    if st.button("Run demo screen now"):
        import daily_screen
        daily_screen.main(["--demo", "--no-sheet"])
        st.rerun()
    st.stop()

choice = st.sidebar.selectbox("Results file", [f.name for f in files])
raw = pd.read_csv(OUTPUT_DIR / choice, keep_default_na=False, na_values=[""])
raw["Red Flags"] = raw["Red Flags"].fillna("")
raw["Is Financial"] = raw["Is Financial"].astype(str).str.lower() == "true"

base = load_rules()
cfg = copy.deepcopy(base)
t = cfg["tests"]
sb = st.sidebar
sb.header("Thresholds")
t["profitability"]["roe_avg_min"] = sb.slider("T1 · 10y avg ROE >", 5.0, 40.0, float(t["profitability"]["roe_avg_min"]))
t["profitability"]["roe_each_year_min"] = sb.slider("T1 · every-year ROE ≥", 0.0, 40.0, float(t["profitability"]["roe_each_year_min"]))
t["valuation"]["pe_max"] = sb.slider("T2 · P/E <", 5.0, 100.0, float(t["valuation"]["pe_max"]))
t["valuation"]["pb_max"] = sb.slider("T2 · P/B <", 0.5, 20.0, float(t["valuation"]["pb_max"]))
t["competitive_advantage"]["roce_min"] = sb.slider("T3 · ROCE >", 5.0, 50.0, float(t["competitive_advantage"]["roce_min"]))
t["growth"]["sales_cagr_min"] = sb.slider("T4 · 3y Sales CAGR >", 0.0, 50.0, float(t["growth"]["sales_cagr_min"]))
t["growth"]["pat_cagr_min"] = sb.slider("T4 · 3y PAT CAGR >", 0.0, 50.0, float(t["growth"]["pat_cagr_min"]))
t["balance_sheet"]["de_max"] = sb.slider("T5 · D/E <", 0.0, 3.0, float(t["balance_sheet"]["de_max"]))
t["cash_flow"]["consecutive_years"] = sb.slider("T6 · FCF+ years ≥", 1, 10, int(t["cash_flow"]["consecutive_years"]))
t["financial_safety"]["altman_z_min"] = sb.slider("T7 · Altman Z >", 0.0, 6.0, float(t["financial_safety"]["altman_z_min"]))
cfg["missing_data_counts_as_fail"] = sb.checkbox("Missing data counts as fail", cfg["missing_data_counts_as_fail"])
sb.caption("Period lengths (10y, 3y, 5y) change only on the next full run — edit the YAML.")

df = rank(screen(raw.drop(columns=TEST_COLS + ["Tests Passed", "Final Status", "Score"],
                          errors="ignore"), cfg), cfg)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Screened", len(df))
c2.metric("🟢 Green (7/7)", int((df["Final Status"] == "Green").sum()))
c3.metric("🟡 Yellow (5–6)", int((df["Final Status"] == "Yellow").sum()))
c4.metric("🚩 Red-flagged", int((df["Red Flags"] != "").sum()))

f1, f2, f3 = st.columns([1, 1, 2])
status = f1.multiselect("Status", ["Green", "Yellow", "Red"], ["Green", "Yellow"])
hide_flagged = f2.checkbox("Hide red-flagged", True)
query = f3.text_input("Search name / ticker")
view = df[df["Final Status"].isin(status)]
if hide_flagged:
    view = view[view["Red Flags"] == ""]
if query:
    q = query.lower()
    view = view[view["Stock Name"].str.lower().str.contains(q) | view["Ticker"].str.lower().str.contains(q)]

cols = ["Stock Name", "Ticker", "Mkt Cap", "P/E", "P/B", "ROE", "ROE Avg", "ROCE", "D/E",
        "Promoter Holding", "Sales CAGR", "PAT CAGR", "Altman Z", "Tests Passed",
        "Final Status", "Red Flags"] + TEST_COLS
colour = {"Green": "background-color:#b8e0ba", "Yellow": "background-color:#fff2b3",
          "Red": "background-color:#f5c7c7"}
styled = view[cols].style.apply(
    lambda r: [colour.get(r["Final Status"], "")] * len(r), axis=1).format(
    precision=1, na_rep="–")
st.dataframe(styled, width="stretch", height=560)
st.download_button("Download CSV", view[cols].to_csv(index=False), file_name=f"screen_{choice}")
