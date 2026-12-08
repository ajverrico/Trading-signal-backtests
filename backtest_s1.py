"""Strategy 1 backtest: daily trend breakout on crypto majors (long only, 1-10 day holds).

Run:  python3 backtest_s1.py            (downloads Binance daily candles into ./data, writes ./results)
      python3 backtest_s1.py --synthetic (random-walk data, to check the code runs)
Needs: python3 with pandas and numpy.
Rules: see "Strategy 1 rule sheet" in the plan doc. Every number lives in DEFAULTS below.
"""
import json, os, sys, time, urllib.request
import numpy as np
import pandas as pd

ASSETS = ["BTC", "ETH", "SOL", "XRP", "BNB", "DOGE", "ADA", "AVAX", "LINK", "LTC"]
DEFAULTS = dict(breakout=20, sma=50, sma_slope=10, btc_sma=100, vol_mult=1.5, vol_len=20,
                atr_len=14, atr_mult=2.0, t1_r=1.5, trail_low=10, max_days=10,
                risk=0.005, max_lev=3.0, max_pos=3,
                fee=0.00045, slip=0.0005, funding_yr=0.11)
PERIODS = {"in_sample": ("2019-01-01", "2023-12-31"), "untouched": ("2024-01-01", "2026-11-30")}
HERE = os.path.dirname(os.path.abspath(__file__))
DATA, OUT = os.path.join(HERE, "data"), os.path.join(HERE, "results")


def fetch(sym):
    path = os.path.join(DATA, f"{sym}.csv")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 86400:
        return pd.read_csv(path, parse_dates=["date"], index_col="date")
    rows, start = [], int(pd.Timestamp("2018-01-01").timestamp() * 1000)
    while True:
        url = None
        for host in ("https://data-api.binance.vision", "https://api.binance.com"):
            try:
                url = f"{host}/api/v3/klines?symbol={sym}USDT&interval=1d&startTime={start}&limit=1000"
                batch = json.load(urllib.request.urlopen(url, timeout=30))
                break
            except Exception as e:
                batch, err = None, e
        if batch is None:
            print(f"Binance unavailable for {sym} ({err}); using CryptoCompare")
            return fetch_cc(sym, path)
        if not batch:
            break
        rows += batch
        start = batch[-1][0] + 86400000
        if len(batch) < 1000:
            break
    df = pd.DataFrame([r[:6] for r in rows], columns=["t", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["t"], unit="ms")
    df = df.set_index("date")[["open", "high", "low", "close", "volume"]].astype(float)
    df = df[df.index < pd.Timestamp.utcnow().tz_localize(None).normalize()]  # drop today's unfinished candle
    os.makedirs(DATA, exist_ok=True)
    df.to_csv(path)
    return df


def fetch_cc(sym, path):
    """Fallback: CryptoCompare daily candles (aggregate USD prices), used when Binance blocks the runner's region."""
    rows, to = [], None
    while True:
        url = f"https://min-api.cryptocompare.com/data/v2/histoday?fsym={sym}&tsym=USD&limit=2000" + (f"&toTs={to}" if to else "")
        js = json.load(urllib.request.urlopen(url, timeout=30))
        data = [r for r in js["Data"]["Data"] if r["close"] > 0]
        rows = data + rows
        if len(data) < 2000 or data[0]["time"] < pd.Timestamp("2018-01-01").timestamp():
            break
        to = data[0]["time"] - 86400
    df = pd.DataFrame(rows).drop_duplicates("time")
    df["date"] = pd.to_datetime(df["time"], unit="s")
    df = df.set_index("date").rename(columns={"volumeto": "volume"})[["open", "high", "low", "close", "volume"]].astype(float)
    df = df[(df.index >= "2018-01-01") & (df.index < pd.Timestamp.utcnow().tz_localize(None).normalize())]
    os.makedirs(DATA, exist_ok=True)
    df.to_csv(path)
    return df


def synthetic(sym, seed):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2018-01-01", "2026-11-30", freq="D")
    r = rng.normal(0.0008, 0.04, len(idx))
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[c[0], c[:-1]] * np.exp(rng.normal(0, 0.005, len(idx)))
    h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.02, len(idx))))
    l = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.02, len(idx))))
    v = np.exp(rng.normal(10, 0.5, len(idx)))
    return pd.DataFrame(dict(open=o, high=h, low=l, close=c, volume=v), index=idx)


def prep(df, btc_ok, p):
    d = df.copy()
    d["sma"] = d.close.rolling(p["sma"]).mean()
    d["hh"] = d.high.rolling(p["breakout"]).max().shift(1)
    d["ll"] = d.low.rolling(p["trail_low"]).min().shift(1)
    d["vavg"] = d.volume.rolling(p["vol_len"]).mean().shift(1)
    tr = pd.concat([d.high - d.low, (d.high - d.close.shift()).abs(), (d.low - d.close.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(p["atr_len"]).mean()
    d["btc_ok"] = btc_ok.reindex(d.index).fillna(False).astype(bool)
    d["vratio"] = d.volume / d.vavg
    vol_ok = d.vratio >= p["vol_mult"] if p["vol_mult"] > 0 else True
    d["signal"] = (d.close > d.sma) & (d.sma > d.sma.shift(p["sma_slope"])) & d.btc_ok & (d.close > d.hh) & vol_ok & d.atr.notna()
    return d


def run_trade(d, s, p):
    """Simulate one trade signalled at row s (close); entry next open. Returns per-unit results."""
    i = s + 1
    if i >= len(d):
        return None
    O, H, L, C, LL = (d[c].values for c in ("open", "high", "low", "close", "ll"))
    entry = O[i] * (1 + p["slip"])
    stop = entry - p["atr_mult"] * d.atr.values[s]
    risk = entry - stop
    if risk <= 0:
        return None
    t1 = entry + p["t1_r"] * risk
    rem, took, cash = 1.0, False, -entry * p["fee"]
    fund = p["funding_yr"] / 365
    mtm = []
    for j in range(i, min(i + p["max_days"], len(d))):
        done = False
        if L[j] <= stop:
            px = min(O[j], stop) * (1 - p["slip"])
            cash += rem * (px - entry) - rem * px * p["fee"]; rem = 0; done = True
        else:
            if not took and H[j] >= t1:
                px = max(O[j], t1) * (1 - p["slip"])
                cash += 0.5 * (px - entry) - 0.5 * px * p["fee"]; rem = 0.5; took = True; stop = max(stop, entry)
            cash -= rem * C[j] * fund
            last = j == min(i + p["max_days"], len(d)) - 1
            if C[j] < LL[j] or last:
                px = C[j] * (1 - p["slip"])
                cash += rem * (px - entry) - rem * px * p["fee"]; rem = 0; done = True
        mtm.append((d.index[j], cash + rem * (C[j] - entry)))
        if done:
            break
    return dict(entry_date=d.index[i], exit_date=mtm[-1][0], entry=entry, risk=risk,
                pnl=cash, R=cash / risk, notional_unit=entry, mtm=mtm, days=len(mtm))


def stats(Rs):
    Rs = np.asarray(Rs, float)
    if len(Rs) == 0:
        return dict(trades=0)
    w, l = Rs[Rs > 0], Rs[Rs <= 0]
    pf = w.sum() / -l.sum() if l.sum() < 0 else float("inf")
    return dict(trades=int(len(Rs)), win_rate=round(len(w) / len(Rs), 3), avg_win_R=round(w.mean(), 2) if len(w) else 0,
                avg_loss_R=round(l.mean(), 2) if len(l) else 0, profit_factor=round(pf, 2), expectancy_R=round(Rs.mean(), 3))


def portfolio(cands, start, end, p, equity0=10000.0):
    dates = pd.date_range(start, end, freq="D")
    delta = pd.Series(0.0, index=dates)
    taken, open_ = [], []
    by_day = {}
    for c in cands:
        if start <= str(c["entry_date"].date()) <= end:
            by_day.setdefault(c["entry_date"], []).append(c)
    for day in sorted(by_day):
        open_ = [t for t in open_ if t["exit_date"] >= day]
        eq = equity0 + delta[:day - pd.Timedelta(days=1)].sum()
        notional = sum(t["units"] * t["entry"] for t in open_)
        for c in sorted(by_day[day], key=lambda c: -c["vratio"]):
            if len(open_) >= p["max_pos"]:
                break
            units = p["risk"] * eq / c["risk"]
            room = p["max_lev"] * eq - notional
            units = min(units, max(room, 0) / c["entry"])
            if units <= 0:
                break
            t = dict(c, units=units, R_sized=c["pnl"] * units / (p["risk"] * eq))
            prev = 0.0
            for dt, v in t["mtm"]:
                if dt in delta.index:
                    delta[dt] += (v - prev) * units
                prev = v
            notional += units * c["entry"]
            open_.append(t); taken.append(t)
    eqc = equity0 + delta.cumsum()
    dd = (eqc / eqc.cummax() - 1).min()
    yrs = (pd.Timestamp(end) - pd.Timestamp(start)).days / 365.25
    return taken, dict(start_equity=equity0, end_equity=round(eqc.iloc[-1], 2), total_return=round(eqc.iloc[-1] / equity0 - 1, 3),
                       cagr=round((eqc.iloc[-1] / equity0) ** (1 / yrs) - 1, 3), max_drawdown=round(dd, 3)), eqc


def signals(data, btc_ok, p):
    cands = []
    for sym, df in data.items():
        d = prep(df, btc_ok, p)
        for s in np.flatnonzero(d.signal.values):
            t = run_trade(d, s, p)
            if t:
                t.update(asset=sym, vratio=float(d.vratio.values[s]))
                cands.append(t)
    return cands


def random_benchmark(data, btc_ok, p, n, start, end, sets=1000, seed=7):
    rng = np.random.default_rng(seed)
    pool = []
    for sym, df in data.items():
        d = prep(df, btc_ok, p)
        ok = np.flatnonzero(d.atr.notna().values & (d.index >= start) & (d.index <= end))
        pool.append((d, ok))
    cache, means = {}, []
    for _ in range(sets):
        Rs = []
        for _ in range(n):
            k = rng.integers(len(pool)); d, ok = pool[k]
            if len(ok) == 0:
                continue
            s = int(ok[rng.integers(len(ok))])
            if (k, s) not in cache:
                t = run_trade(d, s, p); cache[(k, s)] = t["R"] if t else None
            if cache[(k, s)] is not None:
                Rs.append(cache[(k, s)])
        means.append(np.mean(Rs))
    return np.array(means)


def buy_hold(df, start, end):
    c = df.close[start:end]
    return dict(total_return=round(c.iloc[-1] / c.iloc[0] - 1, 3), max_drawdown=round((c / c.cummax() - 1).min(), 3))


def main():
    synth = "--synthetic" in sys.argv
    data = {s: (synthetic(s, i) if synth else fetch(s)) for i, s in enumerate(ASSETS)}
    p = DEFAULTS
    btc = data["BTC"]
    btc_ok = btc.close > btc.close.rolling(p["btc_sma"]).mean()
    os.makedirs(OUT, exist_ok=True)
    report = dict(rules=p, data_source="synthetic" if synth else "Binance spot daily (USDT pairs), CryptoCompare fallback", periods={})
    cands = signals(data, btc_ok, p)
    for name, (a, b) in PERIODS.items():
        a, b = a, min(b, str(btc.index[-1].date()))
        taken, port, eqc = portfolio(cands, a, b, p)
        per = dict(all_signals=stats([c["R"] for c in cands if a <= str(c["entry_date"].date()) <= b]),
                   portfolio_trades=stats([t["R"] for t in taken]), portfolio=port, btc_buy_hold=buy_hold(btc, a, b))
        n = per["all_signals"]["trades"]
        if n:
            rb = random_benchmark(data, btc_ok, p, n, a, b, sets=300 if synth else 1000)
            per["random_entries"] = dict(mean_expectancy_R=round(rb.mean(), 3), p95_expectancy_R=round(np.percentile(rb, 95), 3),
                                         strategy_percentile=round((rb < per["all_signals"]["expectancy_R"]).mean() * 100, 1))
        report["periods"][name] = per
        pd.DataFrame([{k: t[k] for k in ("asset", "entry_date", "exit_date", "entry", "risk", "R", "days", "units")} for t in taken]).to_csv(os.path.join(OUT, f"trades_{name}.csv"), index=False)
        eqc.to_csv(os.path.join(OUT, f"equity_{name}.csv"), header=["equity"])
    # Robustness grid, in-sample only
    a, b = PERIODS["in_sample"]
    grid = []
    for bo in (15, 20, 30):
        for am in (1.5, 2.0, 2.5):
            for vm in (1.25, 1.5, 0):
                q = dict(p, breakout=bo, atr_mult=am, vol_mult=vm)
                cs = [c for c in signals(data, btc_ok, q) if a <= str(c["entry_date"].date()) <= b]
                st = stats([c["R"] for c in cs])
                grid.append(dict(breakout=bo, atr_mult=am, vol_mult=vm or "off", **st))
    report["robustness_in_sample"] = grid
    prof = sum(1 for g in grid if g.get("profit_factor", 0) > 1)
    IS, OS = report["periods"]["in_sample"], report["periods"]["untouched"]
    report["gate1"] = {k: bool(v) for k, v in {
        "in_sample >= 100 portfolio trades": IS["portfolio_trades"]["trades"] >= 100,
        "in_sample profit factor >= 1.3": IS["portfolio_trades"].get("profit_factor", 0) >= 1.3,
        "in_sample expectancy >= +0.15R": IS["portfolio_trades"].get("expectancy_R", -9) >= 0.15,
        "untouched profit factor >= 1.15": OS["portfolio_trades"].get("profit_factor", 0) >= 1.15,
        "untouched max drawdown under 20%": OS["portfolio"]["max_drawdown"] > -0.20,
        "robustness: at least 2/3 of 27 settings profitable": prof >= 18,
        "beats 95% of random entry sets (in_sample)": IS.get("random_entries", {}).get("strategy_percentile", 0) >= 95,
    }.items()}
    report["robustness_profitable_count"] = f"{prof} of {len(grid)}"
    with open(os.path.join(OUT, "report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(json.dumps({k: report[k] for k in ("gate1", "robustness_profitable_count")}, indent=2, default=str))
    for name, per in report["periods"].items():
        print(name, json.dumps(per, default=str))


if __name__ == "__main__":
    main()
