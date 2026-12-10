"""Momentum research: Strategy 1 vs evidence-based variants.

Protocol (protects the used 2024-2026 window):
  1. Compare variants on the ORIGINAL 10 coins, 2019-2023 only.
  2. Confirm on 10 HOLDOUT coins never used before, full 2019-Nov 2026.
A variant replaces Strategy 1 only if it beats it in both steps.
Writes results/momentum_research.json.
"""
import json, os
import numpy as np
import pandas as pd
from backtest_s1 import ASSETS, DEFAULTS, fetch, stats, portfolio

HOLDOUT = ["TRX", "DOT", "ATOM", "ETC", "XLM", "BCH", "FIL", "UNI", "NEAR", "ALGO"]
HERE = os.path.dirname(os.path.abspath(__file__))

VARIANTS = {
    "S1 baseline": {},
    "V1 relative strength (top half by 4-week return)": dict(rs_top=0.5),
    "V2 ATR trailing stop, hold up to 14 days": dict(trail="chandelier", chand_mult=3.0, max_days=14),
    "V3 hold up to 14 days (10-day-low trail kept)": dict(max_days=14),
    "V4 volatility contraction before breakout": dict(vcp=True),
    "V5 relative strength + ATR trailing stop": dict(rs_top=0.5, trail="chandelier", chand_mult=3.0, max_days=14),
}


def prep(df, btc_ok, rs_rank, p):
    d = df.copy()
    d["sma"] = d.close.rolling(p["sma"]).mean()
    d["hh"] = d.high.rolling(p["breakout"]).max().shift(1)
    d["ll"] = d.low.rolling(p["trail_low"]).min().shift(1)
    d["vavg"] = d.volume.rolling(p["vol_len"]).mean().shift(1)
    tr = pd.concat([d.high - d.low, (d.high - d.close.shift()).abs(), (d.low - d.close.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(p["atr_len"]).mean()
    d["atr50"] = tr.rolling(50).mean()
    d["btc_ok"] = btc_ok.reindex(d.index).fillna(False).astype(bool)
    d["vratio"] = d.volume / d.vavg
    sig = (d.close > d.sma) & (d.sma > d.sma.shift(p["sma_slope"])) & d.btc_ok & (d.close > d.hh) & d.atr.notna()
    if p["vol_mult"] > 0:
        sig &= d.vratio >= p["vol_mult"]
    if p.get("rs_top"):
        sig &= rs_rank.reindex(d.index).fillna(0) >= 1 - p["rs_top"]
    if p.get("vcp"):
        sig &= d.atr.shift(1) < d.atr50.shift(1)  # volatility was contracting going into the breakout
    d["signal"] = sig
    return d


def run_trade(d, s, p):
    i = s + 1
    if i >= len(d):
        return None
    O, H, L, C, LL, A = (d[c].values for c in ("open", "high", "low", "close", "ll", "atr"))
    entry = O[i] * (1 + p["slip"])
    stop = entry - p["atr_mult"] * A[s]
    risk = entry - stop
    if risk <= 0:
        return None
    t1 = entry + p["t1_r"] * risk
    rem, took, cash, fund, mtm, hi_close = 1.0, False, -entry * p["fee"], p["funding_yr"] / 365, [], entry
    end = min(i + p["max_days"], len(d))
    for j in range(i, end):
        done = False
        if L[j] <= stop:
            px = min(O[j], stop) * (1 - p["slip"])
            cash += rem * (px - entry) - rem * px * p["fee"]; rem = 0; done = True
        else:
            if not took and H[j] >= t1:
                px = max(O[j], t1) * (1 - p["slip"])
                cash += 0.5 * (px - entry) - 0.5 * px * p["fee"]; rem = 0.5; took = True; stop = max(stop, entry)
            cash -= rem * C[j] * fund
            if p.get("trail") == "chandelier":
                hi_close = max(hi_close, C[j])
                stop = max(stop, hi_close - p["chand_mult"] * A[j])  # applies from the next bar
                exit_now = j == end - 1
            else:
                exit_now = C[j] < LL[j] or j == end - 1
            if exit_now:
                px = C[j] * (1 - p["slip"])
                cash += rem * (px - entry) - rem * px * p["fee"]; rem = 0; done = True
        mtm.append((d.index[j], cash + rem * (C[j] - entry)))
        if done:
            break
    return dict(entry_date=d.index[i], exit_date=mtm[-1][0], entry=entry, risk=risk, pnl=cash, R=cash / risk, mtm=mtm, days=len(mtm))


def evaluate(data, btc_ok, p, start, end):
    closes = pd.DataFrame({s: df.close for s, df in data.items()})
    rs_rank = closes.pct_change(28).rank(axis=1, pct=True)
    cands = []
    for sym, df in data.items():
        d = prep(df, btc_ok, rs_rank[sym], p)
        for s in np.flatnonzero(d.signal.values):
            t = run_trade(d, s, p)
            if t:
                t.update(asset=sym, vratio=float(d.vratio.values[s])); cands.append(t)
    sel = [c for c in cands if start <= str(c["entry_date"].date()) <= end]
    taken, port, _ = portfolio(cands, start, end, p)
    st = stats([t["R"] for t in taken])
    return dict(**st, avg_days=round(np.mean([t["days"] for t in taken]), 1) if taken else 0,
                all_signals_expectancy_R=stats([c["R"] for c in sel]).get("expectancy_R"), **port)


def main():
    btc = fetch("BTC")
    btc_ok = btc.close > btc.close.rolling(DEFAULTS["btc_sma"]).mean()
    orig = {s: fetch(s) for s in ASSETS}
    hold = {"BTC": btc}
    for s in HOLDOUT:
        try:
            hold[s] = fetch(s)
        except SystemExit as e:
            print("skip", s, e)
    hold.pop("BTC")
    last = str(btc.index[-1].date())
    out = {"protocol": __doc__, "holdout_coins": list(hold), "results": {}}
    for name, over in VARIANTS.items():
        p = dict(DEFAULTS, **over)
        out["results"][name] = {
            "step1_original_coins_2019_2023": evaluate(orig, btc_ok, p, "2019-01-01", "2023-12-31"),
            "step2_holdout_coins_2019_2026": evaluate(hold, btc_ok, p, "2019-01-01", last),
        }
        print(name, json.dumps(out["results"][name]))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "momentum_research.json"), "w") as f:
        json.dump(out, f, indent=2, default=str)


if __name__ == "__main__":
    main()
