"""Statistical building blocks: hedge ratios, half-life, Hurst exponent."""

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant


def ols_beta(y: pd.Series, x: pd.Series) -> float:
    return float(OLS(y, add_constant(x)).fit().params.iloc[1])


def half_life(spread: pd.Series) -> float:
    """Ornstein-Uhlenbeck half-life in days, or NaN when the spread does not revert."""
    lagged = spread.shift(1).dropna()
    change = spread.diff().dropna()
    speed = -OLS(change, add_constant(lagged)).fit().params.iloc[1]
    return float(np.log(2) / speed) if speed > 0 else float("nan")


def hurst_exponent(series: pd.Series, min_lag: int = 10, max_lag: int = 100) -> float:
    """Slope of log(std of lagged differences) on log(lag). Below 0.5 is mean-reverting."""
    values = series.dropna().to_numpy()
    lags = np.arange(min_lag, min(max_lag, len(values) // 4))
    if len(lags) < 5:
        return float("nan")
    spread = [np.std(values[lag:] - values[:-lag]) for lag in lags]
    return float(np.polyfit(np.log(lags), np.log(spread), 1)[0])


def kalman_hedge_ratio(
    y: pd.Series,
    x: pd.Series,
    *,
    delta: float,
    obs_noise: float,
    init_beta: float,
    init_var: float,
) -> tuple[pd.Series, pd.Series, float]:
    """Track a time-varying hedge ratio.

    Returns the ratio, the spread ``y - beta * x`` and the final state variance, which lets
    the test window continue from where training stopped.
    """
    ys, xs = y.to_numpy(), x.to_numpy()
    beta = np.empty(len(ys))
    beta[0], var = init_beta, init_var
    drift = delta / (1 - delta)

    for t in range(1, len(ys)):
        prior_var = var + drift
        gain = prior_var * xs[t] / (xs[t] ** 2 * prior_var + obs_noise)
        beta[t] = beta[t - 1] + gain * (ys[t] - xs[t] * beta[t - 1])
        var = (1 - gain * xs[t]) * prior_var

    return (
        pd.Series(beta, index=y.index, name="hedge_ratio"),
        pd.Series(ys - beta * xs, index=y.index, name="spread"),
        float(var),
    )
