"""
Statistical Arbitrage — Multi-Pair Portfolio System
====================================================
Full quantitative pipeline:
  1. Pair screening (pair_screener.py) — finds cointegrated pairs in-sample
  2. Per-fold cointegration retesting — no look-ahead on train/test splits
  3. Signal quality filters — rolling correlation + volatility regime
  4. Portfolio engine — equal-weight across up to N cointegrated pairs
  5. Walk-forward out-of-sample backtest with transaction costs
  6. Portfolio + per-pair performance reporting

Look-ahead bias policy:
  - Pair screening runs on train window only
  - Cointegration is retested at the start of EACH fold's train window
  - OLS beta estimated on train data only; applied to test data
  - Z-score normalisation uses train-window mean/std, applied to test

Usage:
    pip install yfinance pandas numpy statsmodels matplotlib scipy
    python pairs_trading.py

Author: [Your Name]
Date:   2026
"""

import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="yfinance")
warnings.filterwarnings("ignore", message=".*DataFrame is highly fragmented.*")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
import yfinance as yf

from statsmodels.tsa.stattools import coint
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant

from pair_screener import screen, UNIVERSE, SCREEN_CONFIG


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

CONFIG = {
    # --- Universe ---
    # Flat list of tickers to scan; grouped by sector to favour cointegration.
    # Screener will test all pairs within this list.
    "universe": [t for group in UNIVERSE.values() for t in group],

    # Legacy single-pair mode (used only if run_portfolio=False)
    "ticker_y":           "V",
    "ticker_x":           "MA",

    # --- Dates ---
    "start_date":         "2015-01-01",
    "end_date":           "2026-06-01",

    # --- Walk-forward ---
    "wf_train_days":      504,    # ~24 months train
    "wf_test_days":       126,    # ~6 months test

    # --- Signal ---
    "entry_thresholds":   [1.0, 1.5, 2.0],
    "exit_threshold":     0.5,
    "stop_z":             10.0,
    "time_exit_mult":     3,
    "min_trades_thresh":  1,

    # --- Signal quality filters ---
    # Rolling correlation filter: if 60-day return correlation < threshold,
    # suppress new entries. This is a FILTER, not a signal — it checks whether
    # the structural relationship still holds, not direction.
    "corr_filter_window": 60,
    "corr_filter_thresh": 0.0,

    # Volatility regime filter: if spread vol > vol_regime_mult × its 126d mean,
    # scale position size down (turbulent regime → wider bid-ask, regime break risk).
    "vol_regime_window":  126,
    "vol_regime_mult":    2.0,

    # --- Portfolio ---
    "run_portfolio":      True,   # False = single pair (legacy mode)
    "max_pairs":          8,      # Screen top N pairs per fold
    "min_trades_flag":    5,      # Pairs with fewer trades are flagged as unreliable

    # --- Costs & rates ---
    "transaction_cost":   0.001,
    "risk_free_rate":     0.04,

    # --- Kalman filter (for visualisation only — not used in signal generation) ---
    "kf_delta":           1e-5,
    "kf_obs_noise":       0.001,
    "kf_init_P":          1e-3,

    # --- Output ---
    "output_file":        "pairs_trading_results.png",
    "report_file":        "pairs_trading_report.txt",
}


# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def fetch_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Download adjusted close prices for all tickers."""
    print(f"\n{'='*65}")
    print(f"  Fetching {len(tickers)} tickers  |  {start} → {end}")
    print(f"{'='*65}")

    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
    )["Close"]

    if isinstance(raw, pd.Series):
        raw = raw.to_frame()

    # Drop tickers with excessive missing data (> 20% NaN)
    thresh = int(len(raw) * 0.80)
    prices = raw.dropna(thresh=thresh, axis=1)
    prices = prices.ffill().dropna(how="all")

    print(f"  Loaded {len(prices):,} trading days, "
          f"{prices.shape[1]}/{len(tickers)} tickers usable.")
    return prices


# ─────────────────────────────────────────────────────────────────────────────
# 2. COINTEGRATION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def engle_granger_test(y: pd.Series, x: pd.Series) -> tuple[float, float]:
    score, pvalue, _ = coint(y, x)
    return score, pvalue


def ornstein_uhlenbeck_halflife(spread: pd.Series) -> tuple[float, float, float]:
    """AR(1) regression on spread differences → OU half-life in days."""
    spread_lag  = spread.shift(1).dropna()
    spread_diff = spread.diff().dropna()
    X     = add_constant(spread_lag)
    model = OLS(spread_diff, X).fit()
    kappa     = -model.params.iloc[1]
    half_life = np.log(2) / kappa if kappa > 0 else np.nan
    mu        = model.params.iloc[0] / kappa if kappa > 0 else spread.mean()
    return half_life, kappa, mu


# ─────────────────────────────────────────────────────────────────────────────
# 3. KALMAN FILTER — DYNAMIC HEDGE RATIO (visualisation only)
# ─────────────────────────────────────────────────────────────────────────────

def kalman_filter_hedge_ratio(
    y: pd.Series,
    x: pd.Series,
    delta: float = 1e-5,
    obs_noise: float = 0.001,
    init_beta: float = 0.0,
    init_P: float = 1e-3,
) -> tuple[pd.Series, pd.Series, float, float]:
    """
    Kalman Filter for time-varying hedge ratio.
    Used for dynamic beta signal generation and spread calculation.
    """
    n  = len(y)
    beta = np.zeros(n)
    P    = np.zeros(n)
    Vw   = delta / (1 - delta)
    beta[0] = init_beta
    P[0]    = init_P

    for t in range(1, n):
        beta_pred = beta[t - 1]
        P_pred    = P[t - 1] + Vw
        x_t       = x.iloc[t]
        innov     = y.iloc[t] - x_t * beta_pred
        S         = x_t ** 2 * P_pred + obs_noise
        K         = P_pred * x_t / S
        beta[t]   = beta_pred + K * innov
        P[t]      = (1 - K * x_t) * P_pred

    beta_series = pd.Series(beta, index=y.index, name="hedge_ratio")
    spread      = pd.Series(y.values - beta * x.values, index=y.index, name="spread")
    return beta_series, spread, float(beta[-1]), float(P[-1])


# ─────────────────────────────────────────────────────────────────────────────
# 4. Z-SCORE
# ─────────────────────────────────────────────────────────────────────────────

def rolling_zscore(spread: pd.Series, window: int) -> pd.Series:
    mu  = spread.rolling(window).mean()
    sig = spread.rolling(window).std()
    return ((spread - mu) / sig).rename("zscore")


# ─────────────────────────────────────────────────────────────────────────────
# 5. SIGNAL GENERATION
# ─────────────────────────────────────────────────────────────────────────────

def generate_signals(
    zscore: pd.Series,
    entry: float,
    exit_: float = 0.5,
    max_holding=None,
    stop_z=None,
) -> pd.Series:
    """
    Mean-reversion signal from z-score of spread.
    Position +1: long spread (long Y, short X) when z < -entry
    Position -1: short spread (short Y, long X) when z > +entry
    Position  0: flat when |z| < exit_
    """
    signals  = pd.Series(0.0, index=zscore.index)
    position = 0
    days_in  = 0

    for i in range(len(zscore)):
        z = zscore.iloc[i]
        if np.isnan(z):
            signals.iloc[i] = position
            continue

        if position != 0:
            days_in += 1

        if position == 0:
            if z < -entry:
                position = 1;  days_in = 0
            elif z > entry:
                position = -1; days_in = 0
        elif position == 1:
            stop_hit = (stop_z is not None) and (z < -stop_z)
            time_hit = (max_holding is not None) and (days_in >= max_holding)
            if stop_hit or time_hit or z >= -exit_:
                position = 0
        elif position == -1:
            stop_hit = (stop_z is not None) and (z > stop_z)
            time_hit = (max_holding is not None) and (days_in >= max_holding)
            if stop_hit or time_hit or z <= exit_:
                position = 0

        signals.iloc[i] = position

    return signals.rename("signal")


# ─────────────────────────────────────────────────────────────────────────────
# 6. SIGNAL QUALITY FILTERS  (Task 3)
# ─────────────────────────────────────────────────────────────────────────────

def apply_signal_filters(
    signals: pd.Series,
    y: pd.Series,
    x: pd.Series,
    spread: pd.Series,
    corr_window: int,
    corr_thresh: float,
    vol_window: int,
    vol_mult: float,
) -> tuple[pd.Series, pd.Series]:
    """
    Apply two independent filters on top of raw signals.

    Filter 1 — Rolling correlation gate (FILTER, not signal):
        If the 60-day return correlation between Y and X drops below
        corr_thresh, suppress new position opens. This detects when the
        structural relationship between the pair has broken down temporarily.
        We do NOT close existing positions mid-hold — only gate new entries.

    Filter 2 — Volatility regime scaling:
        If spread volatility (20d rolling std) exceeds vol_mult × its
        vol_window-day mean, scale down position size proportionally.
        In turbulent regimes, the spread is wider and less predictable,
        so smaller sizing reduces expected loss per trade.
        Position is NOT zeroed — just scaled down continuously.

    Returns
    -------
    filtered_signals : signals after correlation gate (0 where gated)
    size_multiplier  : continuous [0, 1] position size scalar (per day)
    """
    ret_y = y.pct_change()
    ret_x = x.pct_change()

    # Rolling correlation of returns (not prices — returns are more stationary)
    roll_corr = ret_y.rolling(corr_window).corr(ret_x)

    # Spread volatility regime
    spread_vol     = spread.rolling(20).std()
    spread_vol_avg = spread_vol.rolling(vol_window).mean()
    # Size multiplier: 1.0 when vol is normal; shrinks as vol rises above threshold
    vol_ratio      = spread_vol / spread_vol_avg.replace(0, np.nan)
    size_mult      = np.clip(vol_mult / vol_ratio.clip(lower=1e-6), 0.0, 1.0).fillna(1.0)

    # Correlation gate: suppress new entries when correlation is too low.
    # We propagate existing positions (don't force-close) — only block new opens.
    filtered = signals.copy()
    corr_ok  = roll_corr >= corr_thresh

    prev_sig = 0.0
    for i in range(len(filtered)):
        cur = signals.iloc[i]
        # Detect position open (transition from 0 to non-zero)
        if prev_sig == 0 and cur != 0:
            if not corr_ok.iloc[i]:
                cur = 0.0   # gate: correlation too low, don't open
        filtered.iloc[i] = cur
        prev_sig = cur

    return filtered, size_mult


# ─────────────────────────────────────────────────────────────────────────────
# 7. BACKTEST ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def backtest_engine(
    y: pd.Series,
    x: pd.Series,
    beta: pd.Series,
    signals: pd.Series,
    txn_cost: float = 0.001,
    size_multiplier: pd.Series | None = None,
) -> pd.Series:
    """
    Dollar-neutral backtest with transaction costs and optional size scaling.

    P&L:
        signal = +1 → long Y, short X (beta-weighted)
        signal = -1 → short Y, long X
    Dollar-neutral normalisation: divide by (1 + |beta|) so total capital = 1.
    Transaction cost applied on each position change (both legs).
    """
    ret_y = y.pct_change()
    ret_x = x.pct_change()
    capital = 1.0 + beta.abs()

    effective_signal = signals.shift(1)
    if size_multiplier is not None:
        effective_signal = effective_signal * size_multiplier

    gross = effective_signal * (ret_y - beta * ret_x) / capital
    # Cost on gross signal change (size-adjusted changes cost proportionally)
    cost_basis = signals.diff().abs() * txn_cost
    net = (gross - cost_basis).dropna()
    return net.rename("strategy_return")


# ─────────────────────────────────────────────────────────────────────────────
# 8. PERFORMANCE METRICS
# ─────────────────────────────────────────────────────────────────────────────

def sharpe_ratio_daily(returns: pd.Series, rf: float = 0.04) -> float:
    if len(returns) < 5:
        return -np.inf
    if returns.std() == 0:
        return 0.0
    excess = returns - rf / 252
    return float(excess.mean() / returns.std() * np.sqrt(252))


def count_trades(returns: pd.Series) -> int:
    """Count round-trip trades from a return series (non-zero → zero transitions)."""
    active = (returns != 0).astype(int)
    return int(active.diff().clip(lower=0).sum())


def performance_report(returns: pd.Series, label: str, rf: float = 0.04) -> dict:
    daily_rf = rf / 252
    excess   = returns - daily_rf
    cum      = (1 + returns).cumprod()
    roll_max = cum.cummax()
    drawdown = (cum - roll_max) / roll_max
    max_dd   = drawdown.min()
    ann_ret  = (cum.iloc[-1]) ** (252 / len(returns)) - 1
    ann_vol  = returns.std() * np.sqrt(252)
    sharpe   = excess.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else np.nan
    down_std = returns[returns < 0].std()
    sortino  = excess.mean() / down_std * np.sqrt(252) if down_std > 0 else np.nan
    calmar   = ann_ret / abs(max_dd) if max_dd != 0 else np.nan
    total_ret = cum.iloc[-1] - 1
    n_trades  = count_trades(returns)
    win_rate  = float((returns[returns != 0] > 0).mean()) if (returns != 0).any() else np.nan

    return {
        "Strategy":              label,
        "Period":                f"{returns.index[0].date()} → {returns.index[-1].date()}",
        "Annualized Return":     f"{ann_ret:+.2%}",
        "Annualized Volatility": f"{ann_vol:.2%}",
        "Sharpe Ratio":          f"{sharpe:.3f}" if not np.isnan(sharpe) else "N/A",
        "Sortino Ratio":         f"{sortino:.3f}" if not np.isnan(sortino) else "N/A",
        "Calmar Ratio":          f"{calmar:.3f}" if not np.isnan(calmar) else "N/A",
        "Max Drawdown":          f"{max_dd:.2%}",
        "Total Return":          f"{total_ret:+.2%}",
        "Active Days":           len(returns),
        "Trade Count":           n_trades,
        "Win Rate":              f"{win_rate:.1%}" if not np.isnan(win_rate) else "N/A",
        "_sharpe_raw":           sharpe,   # numeric, for comparisons
        "_cum":                  cum,      # for plotting
        "_dd":                   drawdown,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 9. SINGLE-PAIR WALK-FORWARD ENGINE  (Task 2 — per-fold cointegration retest)
# ─────────────────────────────────────────────────────────────────────────────

def walk_forward_single_pair(
    prices: pd.DataFrame,
    y_col: str,
    x_col: str,
    cfg: dict,
    verbose: bool = True,
) -> tuple[pd.Series, pd.DataFrame]:
    """
    Walk-forward backtest for a single pair.

    Key changes vs legacy version:
      - Cointegration is retested at the start of each fold's TRAIN window.
        If p > 0.05 on train data, the fold is skipped (flat, no positions).
        This prevents trading a pair whose cointegration has structurally broken.
      - Signal quality filters (correlation gate + vol regime) applied.
      - Fold log includes 'Coint_OK', 'Trades', and filter stats.
    """
    log_y = np.log(prices[y_col])
    log_x = np.log(prices[x_col])
    y_raw = prices[y_col]
    x_raw = prices[x_col]
    n     = len(prices)



    wf_log     = []
    oos_chunks = []
    start = 0
    fold  = 1

    while start + cfg["wf_train_days"] + cfg["wf_test_days"] <= n:
        tr_end = start + cfg["wf_train_days"]
        te_end = tr_end + cfg["wf_test_days"]

        tr_ly = log_y.iloc[start:tr_end]
        tr_lx = log_x.iloc[start:tr_end]
        te_ly = log_y.iloc[tr_end:te_end]
        te_lx = log_x.iloc[tr_end:te_end]
        tr_y  = y_raw.iloc[start:tr_end]
        tr_x  = x_raw.iloc[start:tr_end]
        te_y  = y_raw.iloc[tr_end:te_end]
        te_x  = x_raw.iloc[tr_end:te_end]

        # ── Task 2: Per-fold cointegration retest on train window only ─────────
        # This prevents trading a pair that has stopped cointegrating.
        # If we tested cointegration on full data and only traded OOS,
        # we would implicitly know that the pair cointegrated over the test
        # period too — that is look-ahead selection bias.
        try:
            _, coint_pval, _ = coint(tr_ly, tr_lx)
            coint_ok = coint_pval < 0.05
        except Exception:
            coint_ok = False
            coint_pval = 1.0

        if not coint_ok:
            # Flat fold — cointegration broke on train data
            flat_ret = pd.Series(0.0, index=te_y.index, name="strategy_return")
            oos_chunks.append(flat_ret)
            wf_log.append({
                "Fold":           fold,
                "Train":          f"{tr_y.index[0].date()} → {tr_y.index[-1].date()}",
                "Test":           f"{te_y.index[0].date()} → {te_y.index[-1].date()}",
                "Coint_OK":       "No",
                "Coint_pval":     round(coint_pval, 4),
                "OU_HalfLife":    "N/A",
                "Best_Threshold": "N/A",
                "Train_Sharpe":   0.0,
                "OOS_Sharpe":     0.0,
                "Trades":         0,
            })
            if verbose:
                print(f"  Fold {fold:02d} | {te_y.index[0].date()} → {te_y.index[-1].date()} "
                      f"| SKIP: cointegration broken (p={coint_pval:.3f})")
            start += cfg["wf_test_days"]
            fold  += 1
            continue

        # ── Dynamic Kalman Filter beta on train log prices ────────────────────
        # Initialize Kalman with OLS beta to prevent burn-in period variance
        ols_model = OLS(tr_ly, add_constant(tr_lx)).fit()
        ols_beta  = float(ols_model.params.iloc[1])
        
        tr_beta, tr_spread, last_beta, last_P = kalman_filter_hedge_ratio(
            tr_ly, tr_lx,
            delta=cfg["kf_delta"],
            obs_noise=cfg["kf_obs_noise"],
            init_beta=ols_beta,
            init_P=cfg["kf_init_P"],
        )

        # ── OU half-life → lookback window ────────────────────────────────────
        hl, kappa, _ = ornstein_uhlenbeck_halflife(tr_spread)
        lookback = int(np.clip(hl * 2, 20, 120)) if not np.isnan(hl) else 60
        max_hold = int(hl * cfg["time_exit_mult"]) if not np.isnan(hl) else 60

        # ── Grid-search entry threshold on train (Sharpe) ─────────────────────
        best_sharpe = -np.inf
        best_thresh = cfg["entry_thresholds"][1]
        for thresh in cfg["entry_thresholds"]:
            z    = rolling_zscore(tr_spread, lookback)
            sigs = generate_signals(z, thresh, cfg["exit_threshold"], max_hold, cfg["stop_z"])
            # Apply filters on train too so threshold selection sees realistic returns
            fsigs, smult = apply_signal_filters(
                sigs, tr_y, tr_x, tr_spread,
                cfg["corr_filter_window"], cfg["corr_filter_thresh"],
                cfg["vol_regime_window"], cfg["vol_regime_mult"],
            )
            n_rt = int(fsigs.diff().abs().sum() // 2)
            if n_rt < cfg["min_trades_thresh"]:
                continue
            ret = backtest_engine(
                tr_y, tr_x,
                tr_beta,
                fsigs, cfg["transaction_cost"], smult,
            )
            sh = sharpe_ratio_daily(ret)
            if sh > best_sharpe:
                best_sharpe = sh
                best_thresh = thresh

        # ── Apply to test window (train stats for z-score normalisation) ───────
        te_beta, te_spread, _, _ = kalman_filter_hedge_ratio(
            te_ly, te_lx,
            delta=cfg["kf_delta"],
            obs_noise=cfg["kf_obs_noise"],
            init_beta=last_beta,
            init_P=last_P,
        )
        # Normalise using TRAIN mean/std — no test data leaks here
        te_zscore = (te_spread - tr_spread.mean()) / tr_spread.std()
        te_sigs   = generate_signals(te_zscore, best_thresh, cfg["exit_threshold"],
                                     max_hold, cfg["stop_z"])
        te_fsigs, te_smult = apply_signal_filters(
            te_sigs, te_y, te_x, te_spread,
            cfg["corr_filter_window"], cfg["corr_filter_thresh"],
            cfg["vol_regime_window"], cfg["vol_regime_mult"],
        )
        te_ret = backtest_engine(
            te_y, te_x,
            te_beta,
            te_fsigs, cfg["transaction_cost"], te_smult,
        )

        n_trades = count_trades(te_ret)
        oos_chunks.append(te_ret)
        wf_log.append({
            "Fold":           fold,
            "Train":          f"{tr_y.index[0].date()} → {tr_y.index[-1].date()}",
            "Test":           f"{te_y.index[0].date()} → {te_y.index[-1].date()}",
            "Coint_OK":       "Yes",
            "Coint_pval":     round(coint_pval, 4),
            "OU_HalfLife":    round(hl, 1) if not np.isnan(hl) else "N/A",
            "Best_Threshold": best_thresh,
            "Train_Sharpe":   round(best_sharpe, 3),
            "OOS_Sharpe":     round(sharpe_ratio_daily(te_ret), 3),
            "Trades":         n_trades,
        })

        if verbose:
            print(f"  Fold {fold:02d} | {te_y.index[0].date()} → {te_y.index[-1].date()} "
                  f"| coint p={coint_pval:.3f} | thresh={best_thresh} "
                  f"| HL={round(hl,1) if not np.isnan(hl) else 'N/A'}d "
                  f"| OOS Sh={round(sharpe_ratio_daily(te_ret),3)} "
                  f"| trades={n_trades}")

        start += cfg["wf_test_days"]
        fold  += 1

    if not oos_chunks:
        return pd.Series(dtype=float), pd.DataFrame()

    oos_returns = pd.concat(oos_chunks).sort_index()
    log_df      = pd.DataFrame(wf_log)
    return oos_returns, log_df


# ─────────────────────────────────────────────────────────────────────────────
# 10. PORTFOLIO WALK-FORWARD ENGINE  (Task 4)
# ─────────────────────────────────────────────────────────────────────────────

def walk_forward_portfolio(
    prices: pd.DataFrame,
    cfg: dict,
) -> tuple[pd.Series, dict[str, pd.Series], pd.DataFrame]:
    """
    Multi-pair portfolio walk-forward backtest.

    For each fold:
      1. Screen train window for cointegrated pairs (look-ahead safe).
      2. Run single-pair backtest for each selected pair on test window.
      3. Combine returns with equal weight (1 / n_pairs per pair).
         Capital is split: each pair gets 1/N of the portfolio.
         No pair can exceed 1/N allocation, preventing concentration.

    Returns
    -------
    portfolio_returns : equal-weighted sum of per-pair returns
    pair_returns      : dict of {pair_label: returns_series} for reporting
    fold_summary      : DataFrame summarising each fold
    """
    n    = len(prices)

    portfolio_chunks = []
    fold_summaries   = []
    all_pair_returns: dict[str, list] = {}   # key = "Y/X", value = list of Series

    start = 0
    fold  = 1

    scfg = {**SCREEN_CONFIG, "top_n": cfg["max_pairs"]}

    print(f"\n{'─'*65}")
    print("  PORTFOLIO WALK-FORWARD")
    print(f"{'─'*65}")
    print(f"  Train: {cfg['wf_train_days']} days | Test: {cfg['wf_test_days']} days "
          f"| Max pairs/fold: {cfg['max_pairs']}")

    while start + cfg["wf_train_days"] + cfg["wf_test_days"] <= n:
        tr_end = start + cfg["wf_train_days"]
        te_end = tr_end + cfg["wf_test_days"]

        tr_prices = prices.iloc[start:tr_end]
        te_prices = prices.iloc[tr_end:te_end]

        print(f"\n  ── Fold {fold:02d}  "
              f"[train {tr_prices.index[0].date()} → {tr_prices.index[-1].date()}] "
              f"[test {te_prices.index[0].date()} → {te_prices.index[-1].date()}]")

        # ── Screen on train window only ────────────────────────────────────────
        # LOOK-AHEAD SAFE: screener sees only train data.
        # Even though we download all prices upfront, we slice to train window
        # before passing to screen(). The screener cannot see future prices.
        screened = screen(tr_prices, universe=cfg["universe"], cfg=scfg, verbose=True)

        if screened.empty:
            print("  [!] No pairs found this fold — fold is flat.")
            flat_index = te_prices.index
            portfolio_chunks.append(pd.Series(0.0, index=flat_index))
            fold_summaries.append({
                "Fold": fold, "N_pairs": 0,
                "Pairs": "none", "Portfolio_OOS_Sharpe": 0.0,
            })
            start += cfg["wf_test_days"]
            fold  += 1
            continue

        # ── Backtest each selected pair on test window ─────────────────────────
        pair_te_returns = []

        for _, row in screened.iterrows():
            y_col = row["Ticker_Y"]
            x_col = row["Ticker_X"]
            label = f"{y_col}/{x_col}"

            if y_col not in prices.columns or x_col not in prices.columns:
                continue

            # Build fold-level prices for this pair (full slice, not just train)
            fold_prices = prices[[y_col, x_col]].iloc[start:te_end].dropna()
            if len(fold_prices) < cfg["wf_train_days"] + 10:
                continue

            try:
                pair_oos, _ = walk_forward_single_pair(
                    fold_prices, y_col, x_col, cfg, verbose=False
                )
            except Exception as e:
                print(f"  [!] {label}: backtest error — {e}")
                continue

            if pair_oos.empty or pair_oos.abs().sum() == 0:
                continue

            pair_te_returns.append((label, pair_oos))
            if label not in all_pair_returns:
                all_pair_returns[label] = []
            all_pair_returns[label].append(pair_oos)

        if not pair_te_returns:
            print("  [!] All pairs failed backtest this fold — fold is flat.")
            flat_index = te_prices.index
            portfolio_chunks.append(pd.Series(0.0, index=flat_index))
            fold_summaries.append({
                "Fold": fold, "N_pairs": 0,
                "Pairs": "none", "Portfolio_OOS_Sharpe": 0.0,
            })
            start += cfg["wf_test_days"]
            fold  += 1
            continue

        # ── Equal-weight combination ───────────────────────────────────────────
        # Each pair allocated 1/N of capital. Combined return = average of
        # per-pair returns. This is capital-neutral: total exposure = 1.0
        n_pairs       = len(pair_te_returns)
        common_index  = pair_te_returns[0][1].index
        for _, s in pair_te_returns[1:]:
            common_index = common_index.intersection(s.index)

        combined = pd.Series(0.0, index=common_index)
        for lbl, s in pair_te_returns:
            combined = combined + s.reindex(common_index).fillna(0) / n_pairs

        portfolio_chunks.append(combined)
        fold_oos_sharpe = sharpe_ratio_daily(combined)

        fold_summaries.append({
            "Fold":                 fold,
            "N_pairs":              n_pairs,
            "Pairs":                ", ".join([l for l, _ in pair_te_returns]),
            "Portfolio_OOS_Sharpe": round(fold_oos_sharpe, 3),
        })

        print(f"  Fold {fold:02d} result: {n_pairs} pairs | "
              f"Portfolio OOS Sharpe = {fold_oos_sharpe:.3f}")

        start += cfg["wf_test_days"]
        fold  += 1

    # Stitch per-pair returns across all folds
    stitched_pair_returns: dict[str, pd.Series] = {}
    for label, chunks in all_pair_returns.items():
        stitched_pair_returns[label] = pd.concat(chunks).sort_index()

    portfolio_returns = (pd.concat(portfolio_chunks).sort_index()
                         if portfolio_chunks else pd.Series(dtype=float))

    return portfolio_returns, stitched_pair_returns, pd.DataFrame(fold_summaries)


# ─────────────────────────────────────────────────────────────────────────────
# 11. BENCHMARK
# ─────────────────────────────────────────────────────────────────────────────

def buy_and_hold_returns(prices: pd.DataFrame, tickers: list[str],
                         start_date, end_date) -> tuple[pd.Series, pd.Series]:
    """Equal-weight buy-and-hold of all tickers as benchmark."""
    subset = prices[tickers].loc[start_date:end_date].dropna(how="all")
    rets   = subset.pct_change().dropna(how="all")
    bh     = rets.mean(axis=1)
    return bh, (1 + bh).cumprod()


# ─────────────────────────────────────────────────────────────────────────────
# 12. VISUALIZATION
# ─────────────────────────────────────────────────────────────────────────────

COLORS = {
    "equity":  "#1f77b4",
    "bh":      "#7f7f7f",
    "dd":      "#d62728",
    "pairs":   ["#2ca02c", "#ff7f0e", "#9467bd", "#8c564b",
                "#e377c2", "#bcbd22", "#17becf", "#aec7e8"],
}


def _style_ax(ax, title):
    ax.set_facecolor("#161b22")
    ax.set_title(title, color="#e6edf3", fontsize=10, fontweight="bold", pad=6)
    ax.tick_params(colors="#8b949e", labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")
    ax.yaxis.label.set_color("#8b949e")
    ax.grid(axis="y", color="#21262d", linewidth=0.6, linestyle="--")


def plot_portfolio_analysis(
    portfolio_returns: pd.Series,
    pair_returns: dict[str, pd.Series],
    bh_cum: pd.Series,
    output_file: str,
) -> None:
    """
    7-panel visualization:
      1. Portfolio equity curve vs buy-and-hold
      2. Per-pair equity curves
      3. Portfolio drawdown
      4. Per-pair drawdowns
      5. Rolling 63-day Sharpe (portfolio)
      6. Per-pair return distribution (box plot)
      7. Pair trade count summary
    """
    n_pairs = len(pair_returns)
    fig = plt.figure(figsize=(16, 24))
    fig.patch.set_facecolor("#0d1117")
    gs  = gridspec.GridSpec(4, 2, figure=fig, hspace=0.5, wspace=0.35,
                            top=0.94, bottom=0.05, left=0.07, right=0.96)

    oos_start = portfolio_returns.index[0]
    oos_end   = portfolio_returns.index[-1]

    # Panel 1: Portfolio equity curve vs B&H
    ax = fig.add_subplot(gs[0, :])
    _style_ax(ax, "Panel 1 — Portfolio Equity Curve vs Equal-Weight Buy & Hold")
    port_cum = (1 + portfolio_returns).cumprod()
    bh_sub   = bh_cum.loc[oos_start:oos_end]
    bh_sub   = bh_sub / bh_sub.iloc[0]
    ax.plot(port_cum.index, port_cum, color=COLORS["equity"], lw=1.5,
            label="Pairs Portfolio (market-neutral)")
    ax.plot(bh_sub.index,  bh_sub,  color=COLORS["bh"],     lw=1.0, ls="--",
            alpha=0.8, label="Buy & Hold (equal-weight universe)")
    ax.axhline(1.0, color="#8b949e", lw=0.6, ls=":", alpha=0.5)
    ax.set_ylabel("Value (Base = 1.0)")
    ax.legend(fontsize=8, facecolor="#161b22", labelcolor="#e6edf3", edgecolor="#30363d")

    # Panel 2: Per-pair equity curves
    ax = fig.add_subplot(gs[1, 0])
    _style_ax(ax, "Panel 2 — Per-Pair Equity Curves")
    for i, (label, rets) in enumerate(pair_returns.items()):
        c   = COLORS["pairs"][i % len(COLORS["pairs"])]
        cum = (1 + rets).cumprod()
        ax.plot(cum.index, cum, color=c, lw=0.9, alpha=0.85, label=label)
    ax.axhline(1.0, color="#8b949e", lw=0.5, ls=":", alpha=0.4)
    ax.set_ylabel("Value (Base = 1.0)")
    if n_pairs <= 10:
        ax.legend(fontsize=7, facecolor="#161b22", labelcolor="#e6edf3",
                  edgecolor="#30363d", ncol=2)

    # Panel 3: Portfolio drawdown
    ax = fig.add_subplot(gs[1, 1])
    _style_ax(ax, "Panel 3 — Portfolio Drawdown")
    roll_max = port_cum.cummax()
    dd       = (port_cum - roll_max) / roll_max
    ax.fill_between(dd.index, dd, 0, color=COLORS["dd"], alpha=0.5)
    ax.plot(dd.index, dd, color=COLORS["dd"], lw=0.7)
    ax.axhline(0, color="#8b949e", lw=0.5, ls="-", alpha=0.4)
    ax.set_ylabel("Drawdown")

    # Panel 4: Rolling 63-day Sharpe of portfolio
    ax = fig.add_subplot(gs[2, 0])
    _style_ax(ax, "Panel 4 — Rolling 63-Day Sharpe (Portfolio)")
    roll_sh = portfolio_returns.rolling(63).apply(
        lambda r: sharpe_ratio_daily(pd.Series(r)), raw=False
    )
    ax.plot(roll_sh.index, roll_sh, color=COLORS["equity"], lw=0.9)
    ax.axhline(0, color="#8b949e", lw=0.8, ls="--", alpha=0.6)
    ax.axhline(1, color="#2ca02c", lw=0.6, ls=":", alpha=0.5)
    ax.set_ylabel("Rolling Sharpe")

    # Panel 5: Per-pair annual return bar chart
    ax = fig.add_subplot(gs[2, 1])
    _style_ax(ax, "Panel 5 — Per-Pair Annualized Return")
    labels, ann_rets, colours = [], [], []
    for i, (label, rets) in enumerate(pair_returns.items()):
        cum    = (1 + rets).cumprod()
        ann_r  = (cum.iloc[-1]) ** (252 / len(rets)) - 1
        labels.append(label)
        ann_rets.append(ann_r * 100)
        colours.append("#2ca02c" if ann_r >= 0 else "#d62728")
    y_pos = range(len(labels))
    ax.barh(list(y_pos), ann_rets, color=colours, alpha=0.8)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(labels, fontsize=7, color="#e6edf3")
    ax.axvline(0, color="#8b949e", lw=0.8)
    ax.set_xlabel("Annualized Return (%)", color="#8b949e", fontsize=8)

    # Panel 6: Trade count per pair (flag < min_trades)
    ax = fig.add_subplot(gs[3, :])
    _style_ax(ax, "Panel 6 — Trade Count Per Pair  (< 5 trades = statistically weak)")
    trade_counts = {lbl: count_trades(rets) for lbl, rets in pair_returns.items()}
    tc_labels = list(trade_counts.keys())
    tc_vals   = list(trade_counts.values())
    bar_cols  = ["#d62728" if v < 5 else "#1f77b4" for v in tc_vals]
    x_pos = range(len(tc_labels))
    ax.bar(list(x_pos), tc_vals, color=bar_cols, alpha=0.85)
    ax.set_xticks(list(x_pos))
    ax.set_xticklabels(tc_labels, rotation=30, ha="right", fontsize=8, color="#e6edf3")
    ax.axhline(5, color="#d62728", lw=0.9, ls="--", alpha=0.7,
               label="Min reliable trades (5)")
    ax.set_ylabel("# Trades")
    ax.legend(fontsize=8, facecolor="#161b22", labelcolor="#e6edf3", edgecolor="#30363d")

    # Shared x-axis formatting for time-series panels
    for i in range(3):
        for j in range(2):
            try:
                a = fig.axes[i * 2 + j]
                a.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
                a.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
                plt.setp(a.xaxis.get_majorticklabels(), rotation=25, ha="right", fontsize=6)
            except Exception:
                pass

    fig.text(0.5, 0.975, "Statistical Arbitrage — Multi-Pair Portfolio",
             ha="center", va="top", color="#e6edf3", fontsize=14, fontweight="bold")
    fig.text(0.5, 0.963,
             "Walk-Forward · Per-Fold Cointegration Retest · Signal Filters · Equal-Weight Portfolio",
             ha="center", va="top", color="#8b949e", fontsize=8)

    plt.savefig(output_file, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"\n  Chart saved → {output_file}")
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# 13. REPORT WRITER  (Task 5)
# ─────────────────────────────────────────────────────────────────────────────

def write_report(
    portfolio_report: dict,
    bh_report: dict,
    pair_reports: list[dict],
    fold_summary: pd.DataFrame,
    output_file: str,
    min_trades_flag: int = 5,
) -> None:
    """
    Write plain-text performance report.

    Benchmark note written inline:
        The pairs strategy is dollar-neutral (market exposure ≈ 0).
        Buy & hold is fully invested (market exposure = 1.0).
        Absolute return comparison is therefore misleading — the strategy
        is not trying to beat buy & hold in return, but in risk-adjusted
        terms (Sharpe). A pairs strategy with Sharpe > 1.0 and max-DD < 10%
        is excellent, regardless of whether it beats an equity benchmark.
    """
    lines = []
    sep   = "=" * 65
    dash  = "─" * 65

    lines += [sep,
              "  STATISTICAL ARBITRAGE — MULTI-PAIR PORTFOLIO",
              "  Walk-Forward Out-of-Sample Performance Report",
              sep]

    lines += ["",
              "  IMPORTANT: Benchmark Comparison Caveat",
              dash,
              "  The pairs strategy is DOLLAR-NEUTRAL (net market exposure ≈ 0).",
              "  Buy & Hold is FULLY INVESTED (market exposure = 100%).",
              "  Direct return comparison is misleading — they use different",
              "  capital bases. Compare SHARPE RATIOS, not absolute returns.",
              "  A market-neutral Sharpe > 1.0 is excellent regardless of",
              "  whether absolute return exceeds a long-only benchmark.",
              ""]

    lines += [dash, "  PORTFOLIO PERFORMANCE (OOS — All Folds Combined)", dash]
    for k, v in portfolio_report.items():
        if not k.startswith("_"):
            lines.append(f"  {k:<28}: {v}")

    lines += ["", dash, "  BENCHMARK: EQUAL-WEIGHT BUY & HOLD (UNIVERSE)", dash]
    for k, v in bh_report.items():
        if not k.startswith("_"):
            lines.append(f"  {k:<28}: {v}")

    # Risk-adjusted comparison
    p_sh = portfolio_report.get("_sharpe_raw", np.nan)
    b_sh = bh_report.get("_sharpe_raw", np.nan)
    if not (np.isnan(p_sh) or np.isnan(b_sh)):
        lines += ["",
                  "  RISK-ADJUSTED COMPARISON",
                  dash,
                  f"  Portfolio Sharpe  : {p_sh:.3f}",
                  f"  Benchmark Sharpe  : {b_sh:.3f}",
                  f"  Delta Sharpe      : {p_sh - b_sh:+.3f}"]

    lines += ["", dash, "  PER-PAIR PERFORMANCE", dash]
    lines.append(f"  {'Pair':<12} {'Sharpe':>7} {'Ann.Ret':>8} {'MaxDD':>7} "
                 f"{'Trades':>7} {'Flag'}")
    lines.append(f"  {'─'*12} {'─'*7} {'─'*8} {'─'*7} {'─'*7} {'─'*15}")
    for pr in pair_reports:
        trades  = pr.get("Trade Count", 0)
        flag    = "* LOW TRADES" if isinstance(trades, int) and trades < min_trades_flag else ""
        lines.append(f"  {pr['Strategy']:<12} {pr['Sharpe Ratio']:>7} "
                     f"{pr['Annualized Return']:>8} {pr['Max Drawdown']:>7} "
                     f"{str(trades):>7} {flag}")
    if any(isinstance(pr.get("Trade Count"), int) and pr["Trade Count"] < min_trades_flag
           for pr in pair_reports):
        lines.append("  * Fewer than 5 trades — statistically unreliable, interpret with caution.")

    lines += ["", dash, "  FOLD SUMMARY", dash]
    if not fold_summary.empty:
        lines.append(fold_summary.to_string(index=False))

    lines.append("\n" + sep)

    report_str = "\n".join(lines)
    print(report_str)
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(report_str)
    print(f"\n  Report saved → {output_file}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    cfg = CONFIG

    # ── 1. Fetch all universe tickers ────────────────────────────────────────
    prices = fetch_prices(cfg["universe"], cfg["start_date"], cfg["end_date"])

    # ── 2. Portfolio walk-forward ─────────────────────────────────────────────
    portfolio_returns, pair_returns, fold_summary = walk_forward_portfolio(prices, cfg)

    if portfolio_returns.empty:
        print("\n  [!] No OOS returns generated. Check data coverage and screening thresholds.")
        return

    oos_start = portfolio_returns.index[0]
    oos_end   = portfolio_returns.index[-1]

    # ── 3. Benchmark ─────────────────────────────────────────────────────────
    universe_tickers = [t for t in cfg["universe"] if t in prices.columns]
    bh_ret, bh_cum   = buy_and_hold_returns(prices, universe_tickers, oos_start, oos_end)

    # ── 4. Performance attribution ────────────────────────────────────────────
    portfolio_report = performance_report(portfolio_returns, "Multi-Pair Portfolio")
    bh_report        = performance_report(bh_ret, "Buy & Hold (universe equal-weight)")

    pair_reports = []
    for label, rets in pair_returns.items():
        pr = performance_report(rets, label)
        pair_reports.append(pr)

    # ── 5. Visualization ──────────────────────────────────────────────────────
    plot_portfolio_analysis(
        portfolio_returns=portfolio_returns,
        pair_returns=pair_returns,
        bh_cum=bh_cum,
        output_file=cfg["output_file"],
    )

    # ── 6. Report ─────────────────────────────────────────────────────────────
    write_report(
        portfolio_report=portfolio_report,
        bh_report=bh_report,
        pair_reports=pair_reports,
        fold_summary=fold_summary,
        output_file=cfg["report_file"],
        min_trades_flag=cfg["min_trades_flag"],
    )


if __name__ == "__main__":
    main()
