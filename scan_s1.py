"""Strategy 1 daily scan: lists signals from the last completed daily candle (UTC close).
Writes paper/signals.csv (appends one row per signal, or one 'none' row per day)."""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backtest_s1 import ASSETS, DEFAULTS, fetch, prep

p = DEFAULTS
data = {s: fetch(s) for s in ASSETS}
btc = data["BTC"]
btc_ok = btc.close > btc.close.rolling(p["btc_sma"]).mean()
day = btc.index[-1]
rows = []
for sym, df in data.items():
    d = prep(df, btc_ok, p)
    r = d.iloc[-1]
    if bool(r.signal):
        entry_ref = r.close
        stop = entry_ref - p["atr_mult"] * r.atr
        rows.append(dict(signal_date=day.date(), asset=sym, close=round(r.close, 6), stop_ref=round(stop, 6),
                         t1_ref=round(entry_ref + p["t1_r"] * (entry_ref - stop), 6), vratio=round(r.vratio, 2), note="enter next open"))
status = dict(signal_date=day.date(), btc_above_100d=bool(btc_ok.iloc[-1]),
              btc_close=round(btc.close.iloc[-1], 2), btc_100d=round(btc.close.rolling(p["btc_sma"]).mean().iloc[-1], 2))
print(status)
if not rows:
    rows = [dict(signal_date=day.date(), asset="none", note=f"no signal; BTC above 100-day: {status['btc_above_100d']}")]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper", "signals.csv")
new = pd.DataFrame(rows)
if os.path.exists(out):
    old = pd.read_csv(out)
    old = old[old.signal_date != str(day.date())]
    new = pd.concat([old, new], ignore_index=True)
new.to_csv(out, index=False)
print(pd.DataFrame(rows).to_string(index=False))
