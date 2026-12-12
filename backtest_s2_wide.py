"""Strategy 2, unchanged rules, on every US stock perp Hyperliquid lists (all HIP-3 deployers).
The list is pulled live from the Hyperliquid API; each name is kept only if Yahoo Finance reports it as an EQUITY.
Tests: step 1 = all names 2016-2023; step 2 = all names 2024-Nov 2026; step 3 = only names NOT in the
first Strategy 2 test (fresh sample), 2016-Nov 2026. Writes results/s2_wide_report.json.
"""
import json, os, urllib.request
import pandas as pd
import backtest_s2 as s2

FALLBACK = ["NVDA", "TSLA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "AMD", "NFLX", "PLTR", "COIN", "AVGO", "ORCL", "MU",
            "CRM", "HOOD", "MSTR", "INTC", "SNDK", "BABA", "TSM", "IBM", "DIS", "UBER", "ADBE", "QCOM", "SHOP", "CRWD",
            "PANW", "LLY", "JPM", "COST", "BA", "WMT", "V", "MA", "XOM", "CVX", "GS", "NKE"]


def hl_post(body):
    req = urllib.request.Request("https://api.hyperliquid.xyz/info", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=30))


def hyperliquid_stock_names():
    names = set()
    dexes = [d for d in hl_post({"type": "perpDexs"}) if d]
    for d in dexes:
        meta = hl_post({"type": "meta", "dex": d["name"]})
        for a in meta.get("universe", []):
            if a.get("isDelisted"):
                continue
            n = a["name"].split(":")[-1].upper()
            names.add(n)
    return sorted(names), [d["name"] for d in dexes]


def yahoo_equity(t):
    df = s2.fetch(t)
    path = os.path.join(s2.DATA, f"stk_{t}.csv")
    req = urllib.request.Request(f"https://query1.finance.yahoo.com/v8/finance/chart/{t}?range=5d&interval=1d",
                                 headers={"User-Agent": "Mozilla/5.0"})
    kind = json.load(urllib.request.urlopen(req, timeout=30))["chart"]["result"][0]["meta"].get("instrumentType")
    return df if kind == "EQUITY" else None


def main():
    os.makedirs(os.path.join(s2.HERE, "results"), exist_ok=True)
    try:
        names, dexes = hyperliquid_stock_names()
        source = f"Hyperliquid API, HIP-3 deployers: {', '.join(dexes)}"
    except Exception as e:
        names, source = FALLBACK, f"fallback list (Hyperliquid API failed: {e})"
    data, skipped = {}, []
    for n in names:
        t = n.replace(".", "-")
        try:
            df = yahoo_equity(t)
            if df is not None and len(df) > 150:
                data[t] = df
            else:
                skipped.append(n)
        except Exception:
            skipped.append(n)
    spy = s2.fetch("SPY")
    spy_ok = spy.close > spy.close.rolling(s2.P["spy_sma"]).mean()
    last = str(spy.index[-1].date())
    fresh = {t: df for t, df in data.items() if t not in s2.MAIN + s2.HOLDOUT}
    rep = dict(rules=s2.P, universe_source=source, stocks_tested=sorted(data), skipped_not_equity_or_no_data=skipped,
               fresh_names=sorted(fresh))
    rep["step1_all_2016_2023"] = s2.evaluate(data, spy_ok, "2016-01-01", "2023-12-31", "wide_step1")
    rep["step2_all_2024_2026"] = s2.evaluate(data, spy_ok, "2024-01-01", last, "wide_step2")
    rep["step3_fresh_2016_2026"] = s2.evaluate(fresh, spy_ok, "2016-01-01", last, "wide_step3") if fresh else {}
    a, b = rep["step1_all_2016_2023"]["portfolio_trades"], rep["step2_all_2024_2026"]["portfolio_trades"]
    c = rep["step3_fresh_2016_2026"].get("portfolio_trades", {})
    rep["gate1"] = {k: bool(v) for k, v in {
        "step1 >= 100 trades": a["trades"] >= 100,
        "step1 profit factor >= 1.3": a.get("profit_factor", 0) >= 1.3,
        "step1 average trade >= +0.15R": a.get("expectancy_R", -9) >= 0.15,
        "step2 profit factor >= 1.15": b.get("profit_factor", 0) >= 1.15,
        "step2 max drawdown under 20%": rep["step2_all_2024_2026"]["portfolio"]["max_drawdown"] > -0.20,
        "step3 fresh names profit factor >= 1.15": c.get("profit_factor", 0) >= 1.15,
    }.items()}
    with open(os.path.join(s2.HERE, "results", "s2_wide_report.json"), "w") as f:
        json.dump(rep, f, indent=2, default=str)
    print(json.dumps({k: rep[k] for k in ("universe_source", "stocks_tested", "skipped_not_equity_or_no_data", "gate1")}, indent=1))


if __name__ == "__main__":
    main()
