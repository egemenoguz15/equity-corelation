"""Markdown and JSON output."""

import json
from pathlib import Path

import pandas as pd

from .backtest import BacktestResult
from .config import StrategyConfig
from .metrics import Performance, measure, sharpe_ratio

ROWS = [
    ("Total return", "total_return", "{:+.2%}"),
    ("Annualised return", "annual_return", "{:+.2%}"),
    ("Annualised volatility", "annual_volatility", "{:.2%}"),
    ("Sharpe ratio", "sharpe", "{:.2f}"),
    ("Sortino ratio", "sortino", "{:.2f}"),
    ("Maximum drawdown", "max_drawdown", "{:.2%}"),
    ("Trades", "trades", "{:d}"),
    ("Winning days, of active days", "win_rate", "{:.1%}"),
]


def summary_table(strategy: Performance, benchmark: Performance) -> str:
    lines = ["| | Pairs portfolio | Buy and hold |", "|---|---:|---:|"]
    for label, key, fmt in ROWS:
        other = "–" if key == "trades" else fmt.format(getattr(benchmark, key))
        lines.append(f"| {label} | {fmt.format(getattr(strategy, key))} | {other} |")
    return "\n".join(lines)


def write_report(
    result: BacktestResult, benchmark: pd.Series, cfg: StrategyConfig, folder: Path
) -> str:
    """Write ``report.md`` and ``summary.json``; return the headline table."""
    rate = cfg.risk_free_rate
    strategy, market = measure(result.returns, rate), measure(benchmark, rate)
    headline = summary_table(strategy, market)
    pairs = {name: measure(returns, rate) for name, returns in result.pair_returns.items()}

    lines = ["# Backtest report", "", f"Out of sample, {strategy.start} to {strategy.end}.", "",
             headline, "",
             f"Sharpe ratios subtract a {rate:.0%} annual risk-free rate.", "",
             "## Pairs", "",
             "| Pair | Total return | Max drawdown | Trades | |", "|---|---:|---:|---:|---|"]
    for name, perf in sorted(pairs.items(), key=lambda item: -item[1].total_return):
        flag = "few trades" if perf.trades < cfg.reliable_trades else ""
        lines.append(f"| {name} | {perf.total_return:+.2%} | {perf.max_drawdown:.2%} "
                     f"| {perf.trades} | {flag} |")
    lines += ["", "## Folds", "", "| Fold | Test window | Sharpe | Pairs traded |",
              "|---:|---|---:|---|"]
    for fold in result.folds:
        sharpe, traded = sharpe_ratio(fold.returns, rate), ", ".join(fold.traded) or "none"
        lines.append(f"| {fold.number} | {fold.test_start} to {fold.test_end} "
                     f"| {sharpe:.2f} | {traded} |")

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / "summary.json").write_text(json.dumps({
        "strategy": strategy.as_dict(),
        "benchmark": market.as_dict(),
        "pairs": {name: perf.as_dict() for name, perf in pairs.items()},
    }, indent=2), encoding="utf-8")
    return headline
