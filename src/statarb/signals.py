"""Turning a spread into positions."""

import numpy as np
import pandas as pd


def rolling_zscore(spread: pd.Series, window: int) -> pd.Series:
    rolling = spread.rolling(window)
    return (spread - rolling.mean()) / rolling.std()


def generate_signals(
    zscore: pd.Series,
    entry: float,
    exit_: float,
    max_hold: int | None = None,
    stop: float | None = None,
) -> pd.Series:
    """Mean-reversion positions: +1 long the spread, -1 short the spread, 0 flat.

    A position closes when the z-score is back inside ``exit_``, moves past ``stop``, or has
    been open for ``max_hold`` days.
    """
    positions = np.zeros(len(zscore))
    position, days_held = 0, 0

    for i, z in enumerate(zscore.to_numpy()):
        if not np.isnan(z):
            if position == 0:
                if abs(z) > entry:
                    position, days_held = (-1 if z > 0 else 1), 0
            else:
                days_held += 1
                distance = -position * z  # how far the spread still is from its mean
                stopped = stop is not None and distance > stop
                expired = max_hold is not None and days_held >= max_hold
                if stopped or expired or distance <= exit_:
                    position = 0
        positions[i] = position

    return pd.Series(positions, index=zscore.index, name="signal")


def correlation_gate(y: pd.Series, x: pd.Series, window: int, minimum: float) -> pd.Series:
    """True on days when the pair is correlated enough to open a new position."""
    return y.pct_change().rolling(window).corr(x.pct_change()) >= minimum


def volatility_scale(spread: pd.Series, window: int, multiple: float) -> pd.Series:
    """Position size in [0, 1]; shrinks when spread volatility is well above its average."""
    vol = spread.rolling(20).std()
    ratio = vol / vol.rolling(window).mean().replace(0, np.nan)
    return (multiple / ratio.clip(lower=1e-6)).clip(0.0, 1.0).fillna(1.0)


def apply_gate(signals: pd.Series, gate: pd.Series) -> pd.Series:
    """Block new entries while the gate is closed. Open positions are left alone."""
    out = signals.to_numpy().copy()
    allowed = gate.to_numpy()
    previous = 0.0
    for i in range(len(out)):
        if previous == 0 and out[i] != 0 and not allowed[i]:
            out[i] = 0.0
        previous = out[i]
    return pd.Series(out, index=signals.index, name="signal")
