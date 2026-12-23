"""Command line entry point: ``statarb backtest`` and ``statarb screen``."""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from .backtest import buy_and_hold, walk_forward
from .config import StrategyConfig, universe_tickers
from .data import load_prices
from .screener import filter_funnel, screen


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="statarb", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("backtest", "run the walk-forward backtest and write a report"),
                       ("screen", "list the best pairs in one date range")):
        command = commands.add_parser(name, help=text)
        command.add_argument("--tickers", nargs="+", metavar="T",
                             help="replace the default universe")
        command.add_argument("--start", default=StrategyConfig.start)
        command.add_argument("--end", default=StrategyConfig.end if name == "backtest"
                             else "2022-01-01")
        command.add_argument("--no-cache", action="store_true", help="always download prices")
        if name == "backtest":
            command.add_argument("--out", type=Path, default=Path("results"))
            command.add_argument("--jobs", type=int, help="number of processes")
            command.add_argument("--corrected", action="store_true",
                                 help="apply both method corrections described in the README")
        else:
            command.add_argument("--funnel", action="store_true",
                                 help="also count how many pairs survive each filter")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        prices = load_prices(args.tickers or universe_tickers(), args.start, args.end,
                             cache_dir=None if args.no_cache else Path(".cache"))
        print(f"{prices.shape[1]} tickers, {len(prices):,} trading days")
        return _screen(prices, args) if args.command == "screen" else _backtest(prices, args)
    except (RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


def _screen(prices, args) -> int:
    table = screen(prices)
    print(table.round(4).to_string(index=False) if len(table) else "No pair passed every filter.")
    if args.funnel:
        print()
        for label, count in filter_funnel(prices).items():
            print(f"{label:<24}{count:>6,}")
    return 0


def _backtest(prices, args) -> int:
    from .charts import plot_overview, plot_pairs
    from .report import write_report

    cfg = replace(StrategyConfig(), start=args.start, end=args.end,
                  warm_filters=args.corrected, fund_idle_pairs=args.corrected)
    result = walk_forward(prices, cfg, args.jobs)
    benchmark = buy_and_hold(prices, result.returns.index[0], result.returns.index[-1])
    print("\n" + write_report(result, benchmark, cfg, args.out))
    plot_overview(result.returns, benchmark, args.out / "overview.png")
    traded = {name: r for name, r in result.pair_returns.items() if (r != 0).any()}
    if traded:
        plot_pairs(traded, cfg.reliable_trades, args.out / "pairs.png")
    print(f"\nReport and charts are in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
