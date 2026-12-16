"""Model target price (default 2-year horizon) and a 'path to target' breakdown.

Two transparent methods, blended:
  1. Earnings method  : EPS_ttm x (1+g)^n x exit P/E
       g        = min(3y Sales CAGR, 3y PAT CAGR), clamped to [growth_floor, growth_cap]
       exit P/E = today's P/E; if above the growth-justified P/E (peg_multiple x g),
                  it moves only part-way back. No upward re-rating in the base case.
     Financials only: blended with a justified-P/B check (book value matters for lenders).
  2. Justified P/B    : BVPS x (ROE - g_lt) / (cost_of_equity - g_lt), multiple clamped,
                        kept within a band of the earnings value. Loss-makers get no target.
Bull / bear move growth and exit P/E by fixed steps. Upside is split into the part
that comes from earnings growth and the part that needs the P/E to change.

These are mechanical estimates from public numbers - not a recommendation.
"""
from __future__ import annotations

import math

import pandas as pd


def _ok(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


def _earnings_value(eps, g, pe, years):
    if not (_ok(eps) and _ok(pe)) or eps <= 0 or pe <= 0:
        return None, None
    fwd_eps = eps * (1 + g / 100) ** years
    return fwd_eps * pe, fwd_eps


def _pb_value(bvps, roe, cfg):
    t = cfg["target"]
    if not (_ok(bvps) and _ok(roe)) or bvps <= 0:
        return None
    ke, glt = t["cost_of_equity"], t["long_term_growth"]
    mult = _clamp((roe - glt) / (ke - glt), t["pb_mult_min"], t["pb_mult_max"])
    return bvps * mult


def compute(r: pd.Series, cfg: dict) -> dict:
    t = cfg["target"]
    n = t["horizon_years"]
    price, pe, pb = r.get("Price"), r.get("P/E"), r.get("P/B")
    out = {k: None for k in ("Target Price", "Upside %", "Target Bull", "Target Bear",
                              "Growth Used", "Exit PE", "Fwd EPS", "From Earnings %",
                              "From Rerating %", "Growth Capped", "Path")}
    if not _ok(price) or price <= 0:
        return out

    eps = price / pe if _ok(pe) and pe > 0 else None
    bvps = price / pb if _ok(pb) and pb > 0 else None
    growths = [x for x in (r.get("Sales CAGR"), r.get("PAT CAGR")) if _ok(x)]
    raw_g = min(growths) if growths else None
    g = _clamp(raw_g, t["growth_floor"], t["growth_cap"]) if growths else 0.0
    capped = raw_g is not None and raw_g > t["growth_cap"]
    # Exit P/E: keep today's P/E unless it is above what the growth rate justifies
    # (PEG-style: peg_multiple x growth, within [justified_pe_min, justified_pe_max]);
    # then assume it moves only part of the way back (pe_revert_share).
    just_pe = _clamp(t["peg_multiple"] * max(g, 0), t["justified_pe_min"], t["justified_pe_max"])
    exit_pe = None
    if _ok(pe) and pe > 0:
        exit_pe = pe - t["pe_revert_share"] * (pe - just_pe) if pe > just_pe else pe
    roe = next((r.get(k) for k in ("ROE Median", "ROE Avg", "ROE") if _ok(r.get(k))), None)

    def blend(g_, pe_):
        ev, fwd = _earnings_value(eps, g_, pe_, n)
        pv = _pb_value(bvps, roe, cfg)
        w_pb = t["pb_weight_financials"] if r.get("Is Financial") else t["pb_weight"]
        if ev and pv and w_pb > 0:
            lo, hi = t["pb_band"]
            pv = _clamp(pv, lo * ev, hi * ev)   # book value checks earnings, never drives alone
            return (1 - w_pb) * ev + w_pb * pv, fwd
        return ev, fwd   # no positive earnings -> no model target

    base, fwd = blend(g, exit_pe)
    if not base:
        out["Path"] = "No model target: no positive earnings to project."
        return out
    bull, _ = blend(min(g + t["scenario_growth_step"], t["growth_cap"] + 5),
                    exit_pe * (1 + t["scenario_pe_step"]) if exit_pe else None)
    bear, _ = blend(g - t["scenario_growth_step"],
                    exit_pe * (1 - t["scenario_pe_step"]) if exit_pe else None)

    upside = (base / price - 1) * 100
    earn_part = ((1 + g / 100) ** n - 1) * 100 if eps else None
    rerate = (((base / price) / (1 + g / 100) ** n) - 1) * 100 if eps else None

    yr = "year" if n == 1 else f"{n} years"
    bits = []
    if capped:
        bits.append(f"Growth capped at {t['growth_cap']:.0f}%/yr (history shows ~{raw_g:.0f}%), "
                    "so this target is the model's ceiling, not a forecast")
    if eps:
        bits.append(f"Needs profit growth of ~{g:.0f}%/yr for {yr} (EPS ₹{eps:.1f} → ₹{fwd:.1f})")
        if exit_pe and _ok(pe) and exit_pe < pe - 0.5:
            bits.append(f"assumes P/E eases from {pe:.1f} to {exit_pe:.1f} "
                        f"(part-way to the ~{just_pe:.0f} its growth justifies)")
        else:
            bits.append(f"at today's P/E of {exit_pe:.1f}")
        if r.get("Is Financial") and rerate is not None and abs(rerate) >= 3:
            bits.append(f"book-value check {'adds' if rerate > 0 else 'trims'} {abs(rerate):.0f}%")
        if upside < 0:
            bits.append(f"price already sits {abs(upside):.0f}% above this model value, "
                        "so the case rests on growth beating "
                        f"{g:.0f}%/yr or the P/E holding up")
    failed = [c.split("_")[1] for c in ("T1_Profitability", "T2_Valuation", "T3_Moat", "T4_Growth",
                                        "T5_BalanceSheet", "T6_CashFlow", "T7_Safety")
              if r.get(c) in ("FAIL", "NA")]
    watch = ", ".join(failed[:3])
    if r.get("Red Flags"):
        watch = (watch + "; " if watch else "") + r["Red Flags"]
    path = "; ".join(bits) + "." + (f" Watch: {watch}." if watch else "")

    out.update({"Target Price": base, "Upside %": upside, "Target Bull": bull, "Target Bear": bear,
                "Growth Used": g, "Exit PE": exit_pe, "Fwd EPS": fwd,
                "From Earnings %": earn_part, "From Rerating %": rerate,
                "Growth Capped": capped, "Path": path})
    return out


def add_targets(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    extra = pd.DataFrame([compute(r, cfg) for _, r in df.iterrows()], index=df.index)
    return pd.concat([df.drop(columns=[c for c in extra.columns if c in df.columns]), extra], axis=1)
