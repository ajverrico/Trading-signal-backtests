"""Strategy 2 backtest: long-only gap-and-hold on large-cap stocks (Hyperliquid HIP-3 stock perps).
Rules fixed before any data was seen (10 Dec 2026):
  Market filter : SPY close above its 100-day average.
  Signal (day 0): open gaps up >= 4% over the prior close, closes at or above the open, closes in the
                  top half of the day's range, volume >= 2x its prior 20-day average.
                  (Big large-cap gaps on heavy volume are mostly earnings or major news.)
  Entry         : next day's open.
  Stop          : gap-day low minus 0.1x ATR(14). R = entry - stop. Skip if R > 3x ATR.
  Exits         : half at +1.5R then stop to entry; rest on a close below the prior 10-day low or day 10.
  Size          : 0.5% risk, 2x leverage cap, max 3 positions.
  Costs         : 0.045% fee + 0.05% slippage each side; funding 5.5%/yr on longs.
Tests: step 1 = main universe 2016-2023; step 2 = main universe 2024-Nov 2026 (untouched);
       step 3 = 10 holdout stocks 2016-Nov 2026. Writes results/s2_report.json.
"""
import json, os, time, urllib.request
import numpy as np
import pandas as pd
from backtest_s1 import stats, portfolio

MAIN = ["NVDA", "TSLA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "AMD", "NFLX", "PLTR", "COIN", "AVGO", "ORCL", "MU", "CRM"]
HOLDOUT = ["ADBE", "QCOM", "UBER", "SHOP", "CRWD", "PANW", "LLY", "JPM", "COST", "BA"]
P = dict(gap=0.04, vol_mult=2.0, vol_len=20, atr_len=14, stop_buf=0.1, max_r_atr=3.0, t1_r=1.5, trail_low=10,
         max_days=10, spy_sma=100, risk=0.005, max_lev=2.0, max_pos=3, fee=0.00045, slip=0.0005, funding_yr=0.055)
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def fetch(t):
    path = os.path.join(DATA, f"stk_{t}.csv")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 86400:
        return pd.read_csv(path, parse_dates=["date"], index_col="date")
    p1, p2 = int(pd.Timestamp("2015-01-01").timestamp()), int(time.time())
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{t}?period1={p1}&period2={p2}&interval=1d&events=split"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    js = json.load(urllib.request.urlopen(req, timeout=30))["chart"]["result"][0]
    q = js["indicators"]["quote"][0]
    df = pd.DataFrame(dict(open=q["open"], high=q["high"], low=q["low"], close=q["close"], volume=q["volume"]),
                      index=pd.to_datetime(js["timestamp"], unit="s").normalize())
    df.index.name = "date"
    df = df.dropna()
    df = df[df.index < pd.Timestamp.now("UTC").tz_localize(None).normalize()]
    os.makedirs(DATA, exist_ok=True)
    df.to_csv(path)
    return df


def prep(df, spy_ok):
    d = df.copy()
    tr = pd.concat([d.high - d.low, (d.high - d.close.shift()).abs(), (d.low - d.close.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(P["atr_len"]).mean()
    d["ll"] = d.low.rolling(P["trail_low"]).min().shift(1)
    d["vratio"] = d.volume / d.volume.rolling(P["vol_len"]).mean().shift(1)
    rng = (d.high - d.low).replace(0, np.nan)
    d["signal"] = ((d.open >= d.close.shift() * (1 + P["gap"])) & (d.close >= d.open) & ((d.close - d.low) / rng >= 0.5)
                   & (d.vratio >= P["vol_mult"]) & spy_ok.reindex(d.index).fillna(False).astype(bool) & d.atr.notna())
    return d


def run_trade(d, s):
    i = s + 1
    if i >= len(d):
        return None
    O, H, L, C, LL, A = (d[c].values for c in ("open", "high", "low", "close", "ll", "atr"))
    entry = O[i] * (1 + P["slip"])
    stop = L[s] - P["stop_buf"] * A[s]
    risk = entry - stop
    if risk <= 0 or risk > P["max_r_atr"] * A[s]:
        return None
    t1 = entry + P["t1_r"] * risk
    rem, took, cash, fund, mtm = 1.0, False, -entry * P["fee"], P["funding_yr"] / 365, []
    end = min(i + P["max_days"], len(d))
    for j in range(i, end):
        done = False
        if L[j] <= stop:
            px = min(O[j], stop) * (1 - P["slip"])
            cash += rem * (px - entry) - rem * px * P["fee"]; rem = 0; done = True
        else:
            if not took and H[j] >= t1:
                px = max(O[j], t1) * (1 - P["slip"])
                cash += 0.5 * (px - entry) - 0.5 * px * P["fee"]; rem = 0.5; took = True; stop = max(stop, entry)
            gap_days = (d.index[j + 1] - d.index[j]).days if j + 1 < len(d) else 1
            cash -= rem * C[j] * fund * gap_days
            if C[j] < LL[j] or j == end - 1:
                px = C[j] * (1 - P["slip"])
                cash += rem * (px - entry) - rem * px * P["fee"]; rem = 0; done = True
        mtm.append((d.index[j], cash + rem * (C[j] - entry)))
        if done:
            break
    return dict(entry_date=d.index[i], exit_date=mtm[-1][0], entry=entry, risk=risk, pnl=cash, R=cash / risk, mtm=mtm, days=len(mtm))


def evaluate(data, spy_ok, start, end, label):
    cands = []
    for t, df in data.items():
        d = prep(df, spy_ok)
        for s in np.flatnonzero(d.signal.values):
            tr = run_trade(d, s)
            if tr:
                tr.update(asset=t, vratio=float(d.vratio.values[s])); cands.append(tr)
    taken, port, _ = portfolio(cands, start, end, P)
    sel = [c for c in cands if start <= str(c["entry_date"].date()) <= end]
    yrs = pd.Series([t["entry_date"].year for t in taken]).value_counts().sort_index().to_dict() if taken else {}
    out = dict(label=label, all_signals=stats([c["R"] for c in sel]), portfolio_trades=stats([t["R"] for t in taken]),
               portfolio=port, trades_per_year=yrs)
    pd.DataFrame([{k: t[k] for k in ("asset", "entry_date", "exit_date", "entry", "risk", "R", "days", "units")} for t in taken]).to_csv(
        os.path.join(HERE, "results", f"s2_trades_{label}.csv"), index=False)
    return out


def main():
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    spy = fetch("SPY")
    spy_ok = spy.close > spy.close.rolling(P["spy_sma"]).mean()
    main_d, hold_d = {}, {}
    for t in MAIN + HOLDOUT:
        try:
            (main_d if t in MAIN else hold_d)[t] = fetch(t)
        except Exception as e:
            print("skip", t, e)
    last = str(spy.index[-1].date())
    rep = dict(rules=P, data="Yahoo Finance daily, split-adjusted", main=list(main_d), holdout=list(hold_d))
    rep["step1_main_2016_2023"] = evaluate(main_d, spy_ok, "2016-01-01", "2023-12-31", "step1")
    rep["step2_main_2024_2026"] = evaluate(main_d, spy_ok, "2024-01-01", last, "step2")
    rep["step3_holdout_2016_2026"] = evaluate(hold_d, spy_ok, "2016-01-01", last, "step3")
    s1, s2, s3 = (rep[k]["portfolio_trades"] for k in ("step1_main_2016_2023", "step2_main_2024_2026", "step3_holdout_2016_2026"))
    rep["gate1"] = {k: bool(v) for k, v in {
        "step1 >= 100 trades": s1["trades"] >= 100,
        "step1 profit factor >= 1.3": s1.get("profit_factor", 0) >= 1.3,
        "step1 average trade >= +0.15R": s1.get("expectancy_R", -9) >= 0.15,
        "step2 profit factor >= 1.15": s2.get("profit_factor", 0) >= 1.15,
        "step2 max drawdown under 20%": rep["step2_main_2024_2026"]["portfolio"]["max_drawdown"] > -0.20,
        "step3 holdout profit factor >= 1.15": s3.get("profit_factor", 0) >= 1.15,
    }.items()}
    with open(os.path.join(HERE, "results", "s2_report.json"), "w") as f:
        json.dump(rep, f, indent=2, default=str)
    print(json.dumps(rep, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
