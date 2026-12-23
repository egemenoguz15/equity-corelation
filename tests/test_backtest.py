from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from statarb.backtest import position_returns, trade_pair, walk_forward
from statarb.config import StrategyConfig
from statarb.metrics import count_trades, measure
from statarb.screener import filter_funnel, screen

CFG = StrategyConfig()


def split(prices, legs=("AAA", "BBB")):
    pair = prices[list(legs)]
    return pair.iloc[:504], pair.iloc[504:630]


def test_screen_finds_only_the_cointegrated_pair(prices):
    found = screen(prices.iloc[:504])
    assert [(row.y, row.x) for row in found.itertuples()] == [("AAA", "BBB")]


def test_screen_of_unrelated_stocks_is_empty(prices):
    assert screen(prices[["AAA", "CCC"]]).empty


def test_funnel_never_grows(prices):
    counts = list(filter_funnel(prices.iloc[:504]).values())
    assert counts[0] == 3 and counts == sorted(counts, reverse=True) and counts[-1] == 1


def test_position_earns_next_day_move_minus_cost():
    y, x = pd.Series([100.0, 100, 110, 110]), pd.Series([100.0, 100, 100, 100])
    ones = pd.Series(1.0, index=y.index)
    out = position_returns(y, x, ones, pd.Series([0.0, 1, 0, 0]), ones, cost=0.001)
    assert out.tolist() == pytest.approx([-0.001, 0.10 / 2 - 0.001, 0.0])


def test_tomorrow_cannot_change_today(prices):
    """Look-ahead check: rewriting later prices must leave earlier returns untouched."""
    train, test = split(prices)
    changed = test.copy()
    changed.iloc[90:] *= np.linspace(1, 3, 36)[:, None] * [1, 0.5]
    for cfg in (CFG, replace(CFG, warm_filters=True)):
        before, after = trade_pair(train, test, cfg), trade_pair(train, changed, cfg)
        pd.testing.assert_series_equal(before.iloc[:89], after.iloc[:89])


def test_warm_filters_allow_trades_in_the_first_60_days(prices):
    train, test = split(prices)
    test = test.copy()
    test.iloc[10:30, 0] *= 1.15  # an early dislocation worth trading
    cold = trade_pair(train, test, CFG)
    warm = trade_pair(train, test, replace(CFG, warm_filters=True))
    assert (cold.iloc[:59] == 0).all()
    assert (warm.iloc[:59] != 0).any()


def test_walk_forward_covers_consecutive_test_windows(prices):
    result = walk_forward(prices, jobs=1)
    assert [fold.number for fold in result.folds] == [1, 2]
    assert result.folds[1].test_start > result.folds[0].test_end
    assert result.returns.index.is_monotonic_increasing and result.returns.index.is_unique


def test_idle_pairs_dilute_returns_only_when_asked(prices, monkeypatch):
    idx = prices.index[504:630]
    busy, idle = pd.Series(0.01, index=idx), pd.Series(0.0, index=idx)
    monkeypatch.setattr("statarb.backtest.screen",
                        lambda *_: pd.DataFrame({"y": ["AAA", "AAA"], "x": ["BBB", "CCC"]}))
    monkeypatch.setattr("statarb.backtest.trade_pair",
                        lambda train, *_: busy if train.columns[1] == "BBB" else idle)
    window = prices.iloc[:630]
    assert walk_forward(window, CFG, 1).returns.iloc[0] == pytest.approx(0.01)
    funded = walk_forward(window, replace(CFG, fund_idle_pairs=True), 1)
    assert funded.returns.iloc[0] == pytest.approx(0.005)


def test_too_little_data_is_a_clear_error(prices):
    with pytest.raises(ValueError, match="Need at least 630 days"):
        walk_forward(prices.iloc[:500])


def test_metrics_on_a_hand_checked_series():
    days = pd.bdate_range("2024-01-01", periods=5)
    returns = pd.Series([0.0, 0.10, -0.50, 0.0, 0.20], index=days)
    perf = measure(returns, risk_free=0)
    assert perf.total_return == pytest.approx(1.1 * 0.5 * 1.2 - 1)
    assert perf.max_drawdown == pytest.approx(-0.5)
    assert perf.trades == count_trades(returns) == 2
    assert perf.win_rate == pytest.approx(2 / 3)
