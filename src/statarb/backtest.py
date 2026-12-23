"""Walk-forward backtest: fit on a training window, trade the window right after it."""

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import StrategyConfig
from .metrics import sharpe_ratio
from .screener import screen
from .signals import (
    apply_gate,
    correlation_gate,
    generate_signals,
    rolling_zscore,
    volatility_scale,
)
from .stats import half_life, kalman_hedge_ratio, ols_beta


def position_returns(
    y: pd.Series, x: pd.Series, beta: pd.Series, signals: pd.Series, size: pd.Series, cost: float
) -> pd.Series:
    """Daily net return per unit of gross capital, trading one day after each signal."""
    spread_return = (y.pct_change() - beta * x.pct_change()) / (1 + beta.abs())
    gross = signals.shift(1) * size * spread_return
    return (gross - signals.diff().abs() * cost).dropna().rename("return")


def trade_pair(train: pd.DataFrame, test: pd.DataFrame, cfg: StrategyConfig) -> pd.Series:
    """Fit one pair on ``train`` and return its out-of-sample daily returns on ``test``.

    Both frames hold the prices of the dependent leg first and the hedge leg second.
    """
    train_y, train_x = train.iloc[:, 0], train.iloc[:, 1]
    test_y, test_x = test.iloc[:, 0], test.iloc[:, 1]
    log_y, log_x = np.log(train_y), np.log(train_x)
    kalman = dict(delta=cfg.kalman_delta, obs_noise=cfg.kalman_obs_noise)

    beta, spread, state_var = kalman_hedge_ratio(
        log_y, log_x, init_beta=ols_beta(log_y, log_x), init_var=cfg.kalman_init_var, **kalman)

    life = half_life(spread)
    lookback = 60 if np.isnan(life) else int(np.clip(life * 2, 20, 120))
    max_hold = 60 if np.isnan(life) else int(life * cfg.max_hold_half_lives)

    # Choose the entry threshold on training data only.
    zscore = rolling_zscore(spread, lookback)
    gate = correlation_gate(train_y, train_x, cfg.corr_window, cfg.corr_min)
    size = volatility_scale(spread, cfg.vol_window, cfg.vol_mult)
    best_sharpe, best_entry = -np.inf, cfg.entry_grid[1]
    for entry in cfg.entry_grid:
        signals = apply_gate(
            generate_signals(zscore, entry, cfg.exit_z, max_hold, cfg.stop_z), gate)
        if signals.diff().abs().sum() < 2:  # not even one round trip
            continue
        returns = position_returns(train_y, train_x, beta, signals, size, cfg.transaction_cost)
        sharpe = sharpe_ratio(returns, cfg.risk_free_rate)
        if sharpe > best_sharpe:
            best_sharpe, best_entry = sharpe, entry

    # Trade the test window, continuing the Kalman state and using training mean and std.
    test_beta, test_spread, _ = kalman_hedge_ratio(
        np.log(test_y), np.log(test_x), init_beta=float(beta.iloc[-1]), init_var=state_var,
        **kalman)
    test_z = (test_spread - spread.mean()) / spread.std()

    if cfg.warm_filters:
        both = pd.concat([train, test])
        gate = correlation_gate(both.iloc[:, 0], both.iloc[:, 1], cfg.corr_window, cfg.corr_min)
        size = volatility_scale(
            pd.concat([spread, test_spread]), cfg.vol_window, cfg.vol_mult)
        gate, size = gate.loc[test.index], size.loc[test.index]
    else:
        gate = correlation_gate(test_y, test_x, cfg.corr_window, cfg.corr_min)
        size = volatility_scale(test_spread, cfg.vol_window, cfg.vol_mult)

    signals = apply_gate(
        generate_signals(test_z, best_entry, cfg.exit_z, max_hold, cfg.stop_z), gate)
    return position_returns(test_y, test_x, test_beta, signals, size, cfg.transaction_cost)


@dataclass
class Fold:
    number: int
    train_start: str
    test_start: str
    test_end: str
    returns: pd.Series
    pairs: dict[str, pd.Series] = field(default_factory=dict)

    @property
    def traded(self) -> list[str]:
        return [name for name, returns in self.pairs.items() if (returns != 0).any()]


def run_fold(number: int, train: pd.DataFrame, test: pd.DataFrame, cfg: StrategyConfig) -> Fold:
    selected = screen(train, cfg.screen)
    pairs = {}
    for y, x in zip(selected["y"], selected["x"], strict=True):
        legs = [y, x]
        if train[legs].isna().any(axis=None) or test[legs].isna().any(axis=None):
            continue
        returns = trade_pair(train[legs], test[legs], cfg)
        if cfg.fund_idle_pairs or (returns != 0).any():
            pairs[f"{y}/{x}"] = returns

    if pairs:
        combined = pd.DataFrame(pairs).mean(axis=1)
    else:
        combined = pd.Series(0.0, index=test.index)
    return Fold(number, str(train.index[0].date()), str(test.index[0].date()),
                str(test.index[-1].date()), combined, pairs)


@dataclass
class BacktestResult:
    returns: pd.Series
    pair_returns: dict[str, pd.Series]
    folds: list[Fold]


def walk_forward(
    prices: pd.DataFrame, cfg: StrategyConfig | None = None, jobs: int | None = None
) -> BacktestResult:
    """Run every fold, in parallel by default, and stitch the test windows together."""
    cfg = cfg or StrategyConfig()
    starts = range(0, len(prices) - cfg.train_days - cfg.test_days + 1, cfg.test_days)
    if not len(starts):
        raise ValueError(
            f"Need at least {cfg.train_days + cfg.test_days} days of prices, got {len(prices)}.")

    tasks = []
    for number, start in enumerate(starts, 1):
        split = start + cfg.train_days
        tasks.append((number, prices.iloc[start:split],
                      prices.iloc[split:split + cfg.test_days], cfg))

    jobs = jobs or max(1, min(len(tasks), (os.cpu_count() or 2) // 2))
    if jobs == 1:
        folds = [run_fold(*task) for task in tasks]
    else:
        with ProcessPoolExecutor(jobs) as pool:
            folds = list(pool.map(run_fold, *zip(*tasks, strict=True)))

    chunks: dict[str, list[pd.Series]] = {}
    for fold in folds:
        for name, returns in fold.pairs.items():
            chunks.setdefault(name, []).append(returns)
    return BacktestResult(
        returns=pd.concat([fold.returns for fold in folds]).rename("portfolio"),
        pair_returns={name: pd.concat(parts) for name, parts in chunks.items()},
        folds=folds,
    )


def buy_and_hold(prices: pd.DataFrame, start, end) -> pd.Series:
    """Equal-weight average of every stock in the universe, rebalanced daily."""
    window = prices.loc[start:end]
    return window.pct_change(fill_method=None).dropna(how="all").mean(axis=1).rename("benchmark")
