import numpy as np
import pandas as pd
import pytest

from statarb.signals import apply_gate, generate_signals, volatility_scale
from statarb.stats import half_life, hurst_exponent, kalman_hedge_ratio


def ar1(phi: float, n: int = 4000, seed: int = 1) -> pd.Series:
    noise = np.random.default_rng(seed).normal(size=n)
    out = np.zeros(n)
    for t in range(1, n):
        out[t] = phi * out[t - 1] + noise[t]
    return pd.Series(out)


def test_half_life_recovers_known_speed():
    assert half_life(ar1(0.95)) == pytest.approx(np.log(2) / 0.05, rel=0.2)


def test_half_life_is_nan_when_spread_trends_away():
    assert np.isnan(half_life(pd.Series(np.exp(np.linspace(0, 5, 300)))))


def test_hurst_separates_mean_reversion_from_random_walk():
    assert hurst_exponent(ar1(0.5)) < 0.1
    assert hurst_exponent(ar1(1.0)) == pytest.approx(0.5, abs=0.1)


def test_kalman_converges_to_true_ratio():
    x = pd.Series(np.random.default_rng(3).normal(4, 0.5, 2000))
    beta, spread, _ = kalman_hedge_ratio(
        1.7 * x, x, delta=1e-5, obs_noise=1e-3, init_beta=0.0, init_var=1e-3)
    assert beta.iloc[-1] == pytest.approx(1.7, abs=1e-3)
    assert abs(spread.iloc[-1]) < 0.01


@pytest.mark.parametrize(("z", "expected"), [
    ([0, -2.1, -1.0, -0.4, 0], [0, 1, 1, 0, 0]),      # long, then back inside the exit band
    ([0, 2.1, 1.0, 0.4, 0], [0, -1, -1, 0, 0]),       # the mirror image
    ([0, 2.1, 11.0, 0, 0], [0, -1, 0, 0, 0]),         # stop loss
    ([2.1, 2.1, 2.1, 0.9, 0.9], [-1, -1, 0, 0, 0]),   # holding limit of two days
    ([np.nan, 2.1, np.nan, 0.1], [0, -1, -1, 0]),     # gaps keep the position
])
def test_signal_rules(z, expected):
    out = generate_signals(pd.Series(z, dtype=float), entry=2, exit_=0.5, max_hold=2, stop=10)
    assert out.tolist() == expected


def test_gate_blocks_entries_but_not_open_positions():
    signals = pd.Series([1.0, 1, 1, 0, 1])
    gate = pd.Series([False, True, False, False, False])
    assert apply_gate(signals, gate).tolist() == [0, 1, 1, 0, 0]


def test_position_shrinks_when_spread_gets_wild():
    rng = np.random.default_rng(5)
    calm, wild = rng.normal(0, 1, 300), rng.normal(0, 8, 40)
    size = volatility_scale(pd.Series(np.r_[calm, wild]), window=126, multiple=2)
    assert size.iloc[:290].min() > 0.9
    assert size.iloc[-1] < 0.8
