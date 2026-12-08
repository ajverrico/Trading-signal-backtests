# Trading signal backtests

Backtests for the trading signal agent. Each strategy has one script (`backtest_s1.py`, ...) whose rules match its rule sheet in the plan doc.

- Push a change to a script, or run the **backtest** workflow from the Actions tab, to run it.
- Results land in `results/`: `report.json` (Gate 1 checks, stats, robustness grid), trade lists and equity curves per period.
