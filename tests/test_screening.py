import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from common import load_rules  # noqa: E402
from data_sources import parse_screener_html  # noqa: E402
from demo_data import demo_universe, make_record  # noqa: E402
from screening import (apply_red_flags, cagr, compute_metrics, screen,  # noqa: E402
                       top_picks)

CFG = load_rules()


def _run(recs, manual=None):
    df = pd.DataFrame([compute_metrics(r, CFG) for r in recs])
    df = apply_red_flags(df, CFG, set(), manual if manual is not None else pd.DataFrame())
    return screen(df, CFG).set_index("Ticker")


def test_cagr():
    assert round(cagr([100, 110, 121, 133.1], 3), 1) == 10.0
    assert cagr([-5, 10, 20, 30], 3) is None


def test_star_passes_all_seven():
    r = _run([make_record("STAR", "Star", pe=12)]).loc["STAR"]
    assert r["Tests Passed"] == 7 and r["Final Status"] == "Green"


def test_individual_failures():
    df = _run([make_record("PRICEY", "P", pe=60), make_record("DEBT", "D", de=1.4, pe=12),
               make_record("SLOW", "S", g=0.05, pe=12),
               make_record("BURN", "B", fcf_pos=False, pe=12)])
    assert df.loc["PRICEY", "T2_Valuation"] == "FAIL"
    assert df.loc["DEBT", "T5_BalanceSheet"] == "FAIL"
    assert df.loc["SLOW", "T4_Growth"] == "FAIL"
    assert df.loc["BURN", "T6_CashFlow"] == "FAIL"


def test_bank_logic_uses_lender_metrics():
    rec = make_record("BANK", "Bank", financial=True, roe=0.16, de=8, pe=12)
    df = pd.DataFrame([compute_metrics(rec, CFG)])
    assert bool(df.loc[0, "Is Financial"])
    df.loc[0, ["GNPA", "CAR"]] = [1.5, 17.0]
    r = screen(apply_red_flags(df, CFG, set(), pd.DataFrame()), CFG).iloc[0]
    assert r["T5_BalanceSheet"] == "PASS"     # GNPA/CAR, not D/E (which is 8x)
    assert r["T6_CashFlow"] == "N/A"


def test_red_flags_exclude_from_top10():
    manual = pd.DataFrame([{"ticker": "PLDG", "pledge_pct": 40, "auditor_resigned": "true",
                            "rpt_pct_revenue": 9, "asm_gsm": "false"}])
    recs = [make_record("PLDG", "Pledged", pe=12), make_record("CLEAN", "Clean", pe=12)]
    df = pd.DataFrame([compute_metrics(r, CFG) for r in recs])
    df = screen(apply_red_flags(df, CFG, {"CLEAN2"}, manual), CFG)
    flags = df.set_index("Ticker").loc["PLDG", "Red Flags"]
    assert "Pledge 40%" in flags and "Auditor resigned" in flags and "RPT" in flags
    assert list(top_picks(df, CFG)["Ticker"]) == ["CLEAN"]


def test_demo_universe_runs():
    df = _run(list(demo_universe().values()))
    assert len(df) > 40 and (df["Final Status"] == "Green").any()


SCREENER_HTML = """<html><h1>Test Co Ltd</h1>
<ul id="top-ratios">
 <li><span class="name">Market Cap</span><span class="number">5,000</span></li>
 <li><span class="name">Current Price</span><span class="number">500</span></li>
 <li><span class="name">Stock P/E</span><span class="number">20.0</span></li>
 <li><span class="name">Book Value</span><span class="number">200</span></li>
</ul>
<section id="profit-loss"><table><thead><tr><th></th><th>Mar 2024</th><th>Mar 2025</th><th>TTM</th></tr></thead>
<tbody><tr><td>Sales&nbsp;+</td><td>1,000</td><td>1,200</td><td>1,300</td></tr>
<tr><td>OPM %</td><td>20%</td><td>21%</td><td>21%</td></tr>
<tr><td>Net Profit&nbsp;+</td><td>150</td><td>180</td><td>190</td></tr>
<tr><td>EPS in Rs</td><td>15</td><td>18</td><td>19</td></tr></tbody></table></section>
<section id="balance-sheet"><table><thead><tr><th></th><th>Mar 2024</th><th>Mar 2025</th></tr></thead>
<tbody><tr><td>Equity Capital</td><td>10</td><td>10</td></tr>
<tr><td>Reserves</td><td>790</td><td>990</td></tr>
<tr><td>Borrowings&nbsp;+</td><td>50</td><td>40</td></tr></tbody></table></section>
<section id="shareholding"><table><thead><tr><th></th><th>Jun 2025</th><th>Sep 2025</th></tr></thead>
<tbody><tr><td>Promoters&nbsp;+</td><td>55.10%</td><td>55.20%</td></tr></tbody></table></section>
</html>"""


def test_parse_screener_html():
    rec = parse_screener_html(SCREENER_HTML, "TEST")
    assert rec["name"] == "Test Co Ltd" and rec["mcap"] == 5000 and rec["pe"] == 20
    assert rec["pl"]["labels"] == ["Mar 2024", "Mar 2025"]
    assert rec["pl"]["sales"] == [1000, 1200] and rec["ttm"]["eps"] == 19
    assert rec["bs"]["borrowings"] == [50, 40] and rec["promoter_pct"] == 55.2
    assert rec["fin_layout"] is False
    m = compute_metrics(rec, CFG)
    assert round(m["D/E"], 3) == 0.04 and round(m["P/B"], 1) == 2.5


def test_target_price_math():
    from target import compute
    r = pd.Series({"Price": 100.0, "P/E": 20.0, "P/B": 2.0, "Sales CAGR": 12.0, "PAT CAGR": 10.0,
                   "ROE Avg": 13.0, "ROE": 13.0, "Is Financial": False, "Red Flags": ""})
    t = compute(r, CFG)
    # EPS 5 -> 5*1.1^2 = 6.05. Growth-justified P/E = max(1.5*10, 12) = 15; P/E 20 is above it,
    # so exit P/E moves half-way: 17.5. Non-financial -> earnings only: 6.05*17.5
    assert round(t["Fwd EPS"], 2) == 6.05 and t["Growth Used"] == 10.0
    assert t["Exit PE"] == 17.5 and round(t["Target Price"], 2) == round(6.05 * 17.5, 2)
    cheap = compute(pd.Series({**r.to_dict(), "P/E": 10.0, "Price": 100.0}), CFG)
    assert cheap["Exit PE"] == 10.0 and cheap["Upside %"] > 0   # cheap + growing -> positive
    assert t["Target Bear"] < t["Target Price"] < t["Target Bull"]
    loss = compute(pd.Series({"Price": 50.0, "P/E": None, "P/B": 1.0}), CFG)
    assert loss["Target Price"] is None and "No model target" in loss["Path"]



# ---------------------------------------------------------------- gates & flags
def test_cash_gate_and_young_list():
    from screening import young_picks
    recs = [make_record("GOOD", "Good", pe=12),
            make_record("NOCASH", "No Cash", pe=12, cfo_ratio=0.3),       # profits not turning to cash
            make_record("YOUNG", "Young IPO", pe=12, listed_years=2)]
    df = pd.DataFrame([compute_metrics(r, CFG) for r in recs])
    df = screen(apply_red_flags(df, CFG, set(), pd.DataFrame()), CFG)
    m = df.set_index("Ticker")
    assert round(m.loc["NOCASH", "CFO/PAT"], 1) == 0.3 and bool(m.loc["YOUNG", "Young/SME"])
    assert list(top_picks(df, CFG)["Ticker"]) == ["GOOD"]
    assert list(young_picks(df, CFG)["Ticker"]) == ["YOUNG"]


def test_sme_series_is_young():
    rec = make_record("SMEX", "Sme", pe=12)
    rec["nse_series"] = "SM"
    assert compute_metrics(rec, CFG)["Young/SME"] is True


def test_roe_uses_median_not_mean():
    rec = make_record("SPIKE", "Spike", pe=12)
    m = compute_metrics(rec, CFG)
    assert m["ROE Median"] is not None and abs(m["ROE Median"] - 22) < 2


def test_receivable_days_flag():
    df = pd.DataFrame([compute_metrics(make_record("SLOWPAY", "Slow", pe=12, debtor_days=200), CFG)])
    flags = apply_red_flags(df, CFG, set(), pd.DataFrame()).iloc[0]["Red Flags"]
    assert "Receivables 200 days" in flags


def test_growth_cap_is_flagged():
    from target import compute
    r = pd.Series({"Price": 100.0, "P/E": 8.0, "P/B": 2.0, "Sales CAGR": 80.0, "PAT CAGR": 60.0,
                   "ROE Median": 30.0, "ROE": 30.0, "Is Financial": False, "Red Flags": ""})
    t = compute(r, CFG)
    assert t["Growth Capped"] and t["Growth Used"] == 25 and "ceiling" in t["Path"]
    assert not compute(pd.Series({**r.to_dict(), "Sales CAGR": 10.0}), CFG)["Growth Capped"]


def test_pledge_parsed_from_cons():
    html_ = SCREENER_HTML.replace("</html>", '<section id="analysis"><div class="cons"><ul>'
                                  "<li>Promoters have pledged 34.5% of their holding.</li>"
                                  "</ul></div></section></html>")
    assert parse_screener_html(html_, "T")["pledge_pct"] == 34.5
