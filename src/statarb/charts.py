"""Static charts for the README and the results folder."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter

from .metrics import count_trades, drawdown, equity_curve

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, RED = "#257de0", "#f47230", "#ec4647"

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "ytick.left": False,
    "lines.linewidth": 2,
    "lines.solid_capstyle": "round",
    "savefig.dpi": 160,
}


def _title(ax, text: str, note: str) -> None:
    ax.set_title(text, loc="left", fontsize=12, fontweight="semibold", pad=24)
    ax.annotate(note, (0, 1), xycoords="axes fraction", xytext=(0, 9),
                textcoords="offset points", color=MUTED, fontsize=9.5)


def _end_label(ax, series: pd.Series, text: str, color: str) -> None:
    ax.plot(series.index[-1], series.iloc[-1], "o", ms=8, color=color, mec="white", mew=2)
    ax.annotate(text, (series.index[-1], series.iloc[-1]), xytext=(10, 0),
                textcoords="offset points", va="center", fontsize=9.5)


def plot_overview(returns: pd.Series, benchmark: pd.Series, path: Path) -> None:
    """Growth of 1 unit against buy and hold, with both drawdowns underneath."""
    with plt.rc_context(STYLE):
        fig, (top, bottom) = plt.subplots(
            2, 1, figsize=(10, 7.2), height_ratios=[3, 2], sharex=True, layout="constrained")
        fig.get_layout_engine().set(hspace=0.09)
        for name, series, color in (("Buy and hold", benchmark, ORANGE),
                                    ("Pairs portfolio", returns, BLUE)):
            equity, fall = equity_curve(series), drawdown(series)
            top.plot(equity.index, equity, color=color, label=name)
            _end_label(top, equity, f"{name}\n{equity.iloc[-1]:.2f}", color)
            bottom.plot(fall.index, fall, color=color, linewidth=1.5)
            bottom.fill_between(fall.index, fall, 0, color=color, alpha=0.1, linewidth=0)
        _title(top, "Growth of 1 unit, out of sample",
               "Pairs portfolio is market-neutral; buy and hold is fully invested")
        _title(bottom, "Drawdown", "Loss from the previous peak")
        bottom.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        top.legend(loc="upper left", frameon=False, labelcolor=MUTED)
        top.margins(x=0.01)
        fig.savefig(path)
        plt.close(fig)


def plot_pairs(pair_returns: dict[str, pd.Series], reliable_trades: int, path: Path) -> None:
    """Total out-of-sample return of every pair that traded."""
    table = pd.DataFrame({
        "total": {name: equity_curve(r).iloc[-1] - 1 for name, r in pair_returns.items()},
        "trades": {name: count_trades(r) for name, r in pair_returns.items()},
    }).sort_values("total")
    with plt.rc_context({**STYLE, "axes.grid.axis": "x", "axes.spines.bottom": False}):
        fig, ax = plt.subplots(figsize=(10, 1.6 + 0.27 * len(table)), layout="constrained")
        colors = [BLUE if value >= 0 else RED for value in table["total"]]
        ax.barh(range(len(table)), table["total"], height=0.62, color=colors)
        ax.axvline(0, color=AXIS, linewidth=1)
        names = [f"{name}  ({n} trade{'s' if n != 1 else ''})"
                 for name, n in zip(table.index, table["trades"], strict=True)]
        ax.set_yticks(range(len(table)), names, color=INK, fontsize=9)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0%}" if v else "0%"))
        ax.margins(y=0.01, x=0.09)
        for row, value in enumerate(table["total"]):
            text = "0.0%" if abs(value) < 0.0005 else f"{value:+.1%}"
            ax.annotate(text, (value, row), xytext=(4 if value >= 0 else -4, 0),
                        textcoords="offset points", va="center",
                        ha="left" if value >= 0 else "right", fontsize=8.5, color=MUTED)
        thin = int((table["trades"] < reliable_trades).sum())
        _title(ax, "Total return per pair, out of sample",
               f"{thin} of {len(table)} pairs made fewer than {reliable_trades} trades, "
               "too few to judge on their own")
        fig.savefig(path)
        plt.close(fig)
