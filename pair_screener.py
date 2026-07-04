"""
Pair Screener — Statistical Arbitrage Universe Scanner
=======================================================
Scans a configurable universe of equities for cointegrated pairs
suitable for mean-reversion trading.

Screening criteria:
  1. Engle-Granger p-value < 0.05 (cointegration confirmed)
  2. OU half-life in [5, 30] days (fast enough to trade; not white noise)
  3. Hurst exponent < 0.5 (independent confirmation of mean-reversion)
  4. Minimum overlapping trading days

CRITICAL — Look-Ahead Bias:
  This module must only be called on IN-SAMPLE / TRAIN data.
  Passing full-sample prices to screen() will create selection bias:
  you would be choosing pairs that cointegrated over the test period too,
  making OOS results look better than they actually are.
  The caller (walk_forward_portfolio) passes only train-window prices.

Usage (standalone):
    python pair_screener.py
"""

import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="yfinance")
warnings.filterwarnings("ignore", message=".*DataFrame is highly fragmented.*")

import numpy as np
import pandas as pd
import yfinance as yf
from itertools import combinations

from statsmodels.tsa.stattools import coint, adfuller
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant


# ─────────────────────────────────────────────────────────────────────────────
# UNIVERSE CONFIG  (parametric — pass your own to screen())
# ─────────────────────────────────────────────────────────────────────────────

UNIVERSE = {
    "Tech": ["AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "ADBE", "CRM", "AMD", "QCOM", "TXN", "IBM", "INTC", "CSCO"],
    "Comm": ["GOOGL", "META", "NFLX", "DIS", "CMCSA", "VZ", "T", "CHTR"],
    "Consumer_Disc": ["AMZN", "TSLA", "HD", "MCD", "SBUX", "NKE", "LOW", "BKNG", "TJX"],
    "Consumer_Staples": ["WMT", "PG", "COST", "KO", "PEP", "PM", "MO", "TGT", "CL", "KHC"],
    "Financials": ["JPM", "V", "MA", "BAC", "WFC", "GS", "MS", "AXP", "C", "BLK", "SPGI", "CB"],
    "Health": ["LLY", "UNH", "JNJ", "MRK", "ABBV", "TMO", "DHR", "PFE", "ABT", "AMGN", "ISRG", "SYK", "MDT", "BMY", "CVS"],
    "Energy": ["XOM", "CVX", "COP", "EOG", "SLB", "OXY", "MPC", "PSX", "VLO"],
    "Industrials": ["GE", "CAT", "UNP", "BA", "HON", "UPS", "RTX", "LMT", "DE", "MMM"],
    "Materials": ["LIN", "SHW", "FCX", "ECL", "NEM"],
    "Real_Estate": ["PLD", "AMT", "EQIX", "SPG", "O", "WELL", "PSA", "DLR"],
    "Utilities": ["NEE", "DUK", "SO", "AEP", "EXC", "XEL", "SRE", "PEG"],
}

SCREEN_CONFIG = {
    "eg_pvalue_thresh":   0.05,   # Engle-Granger max p-value
    "min_halflife":       5,      # OU half-life min (days); below = white noise
    "max_halflife":       60,     # OU half-life max (days); above = too slow
    "hurst_thresh":       0.5,    # Hurst exponent max (< 0.5 = mean-reverting)
    "min_overlap_days":   252,    # Minimum common trading days required
    "top_n":              10,     # Return top N pairs by score
    "corr_min":           0.60,   # Minimum return correlation (weak pairs filtered)
}


# ─────────────────────────────────────────────────────────────────────────────
# HURST EXPONENT
# ─────────────────────────────────────────────────────────────────────────────

def hurst_exponent(series: pd.Series, min_lags: int = 10, max_lags: int = 100) -> float:
    """
    Estimate Hurst exponent via variance of lagged differences.

    H < 0.5 → mean-reverting (we want this)
    H = 0.5 → random walk
    H > 0.5 → trending

    Method: regress log(Var(lag)) ~ log(lag). Slope = 2H.
    Uses log-price series for stationarity of differences.
    """
    s = series.dropna().values
    lags  = range(min_lags, min(max_lags, len(s) // 4))
    if len(list(lags)) < 5:
        return np.nan

    tau = []
    for lag in lags:
        diff = s[lag:] - s[:-lag]
        tau.append(np.std(diff))

    # log(std) ~ H * log(lag)
    log_lags = np.log(list(lags))
    log_tau  = np.log(tau)
    slope, _ = np.polyfit(log_lags, log_tau, 1)
    return float(slope)   # H = slope (since Var ~ lag^(2H), std ~ lag^H)


# ─────────────────────────────────────────────────────────────────────────────
# OU HALF-LIFE  (duplicated here to keep screener self-contained)
# ─────────────────────────────────────────────────────────────────────────────

def _ou_halflife(spread: pd.Series) -> float:
    """AR(1) regression on spread differences → OU half-life in days."""
    lag  = spread.shift(1).dropna()
    diff = spread.diff().dropna()
    X    = add_constant(lag)
    try:
        model = OLS(diff, X).fit()
        kappa = -model.params.iloc[1]
        return float(np.log(2) / kappa) if kappa > 0 else np.nan
    except Exception:
        return np.nan


# ─────────────────────────────────────────────────────────────────────────────
# SINGLE PAIR EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_pair(
    ticker_y: str,
    ticker_x: str,
    prices: pd.DataFrame,
    cfg: dict,
) -> dict | None:
    """
    Evaluate a single pair against all screening criteria.

    Parameters
    ----------
    prices : DataFrame with tickers as columns — MUST be in-sample only.
             Caller is responsible for slicing to train window before calling.

    Returns None if pair fails any hard criterion, else a scored dict.
    """
    if ticker_y not in prices.columns or ticker_x not in prices.columns:
        return None

    sub = prices[[ticker_y, ticker_x]].dropna()
    if len(sub) < cfg["min_overlap_days"]:
        return None

    y = sub[ticker_y]
    x = sub[ticker_x]

    # Return correlation filter — pairs with low correlation unlikely to cointegrate
    ret_corr = y.pct_change().corr(x.pct_change())
    if ret_corr < cfg["corr_min"]:
        return None

    # Engle-Granger cointegration test
    try:
        _, eg_pval, _ = coint(np.log(y), np.log(x))
    except Exception:
        return None

    if eg_pval >= cfg["eg_pvalue_thresh"]:
        return None

    # OLS spread on log prices → OU half-life
    log_y, log_x = np.log(y), np.log(x)
    try:
        model    = OLS(log_y, add_constant(log_x)).fit()
        ols_beta = float(model.params.iloc[1])
        spread   = log_y - ols_beta * log_x
    except Exception:
        return None

    hl = _ou_halflife(spread)
    if np.isnan(hl) or not (cfg["min_halflife"] <= hl <= cfg["max_halflife"]):
        return None

    # Hurst exponent on spread
    hurst = hurst_exponent(spread)
    if np.isnan(hurst) or hurst >= cfg["hurst_thresh"]:
        return None

    # Composite score: lower p-value + lower half-life + lower Hurst = better
    # Normalised so each component contributes comparably.
    # A pair scoring near 0 is ideal; near 1 is marginal.
    norm_pval = eg_pval / cfg["eg_pvalue_thresh"]              # [0, 1]
    norm_hl   = (hl - cfg["min_halflife"]) / (
                 cfg["max_halflife"] - cfg["min_halflife"])     # [0, 1]
    norm_h    = hurst / cfg["hurst_thresh"]                    # [0, 1]
    score     = (norm_pval + norm_hl + norm_h) / 3            # lower = better

    return {
        "Pair":        f"{ticker_y}/{ticker_x}",
        "Ticker_Y":    ticker_y,
        "Ticker_X":    ticker_x,
        "EG_pvalue":   round(eg_pval, 4),
        "OLS_beta":    round(ols_beta, 4),
        "HalfLife":    round(hl, 1),
        "Hurst":       round(hurst, 3),
        "RetCorr":     round(ret_corr, 3),
        "Score":       round(score, 4),   # lower = better
        "Obs":         len(sub),
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN SCREENER
# ─────────────────────────────────────────────────────────────────────────────

def screen(
    prices: pd.DataFrame,
    universe: list[str] | None = None,
    cfg: dict | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Screen a universe of tickers for tradeable cointegrated pairs.

    Parameters
    ----------
    prices   : DataFrame of price levels, tickers as columns.
               *** MUST contain only in-sample / train-window data. ***
               Passing full-sample prices introduces look-ahead selection bias.
    universe : list of tickers to scan. If None, uses all columns in prices.
    cfg      : screening config dict (see SCREEN_CONFIG). If None, uses defaults.
    verbose  : print progress.

    Returns
    -------
    DataFrame of qualifying pairs, sorted by Score ascending (best first).
    Empty DataFrame if no pairs pass all criteria.
    """
    if cfg is None:
        cfg = SCREEN_CONFIG
    if universe is None:
        universe = list(prices.columns)

    # Only keep tickers that exist in the prices DataFrame
    universe = [t for t in universe if t in prices.columns]

    candidates = list(combinations(universe, 2))
    if verbose:
        print(f"\n  [Screener] Evaluating {len(candidates)} pairs "
              f"from {len(universe)} tickers | "
              f"obs window: {len(prices)} days")

    results = []
    for y, x in candidates:
        res = evaluate_pair(y, x, prices, cfg)
        if res is not None:
            results.append(res)

    if not results:
        if verbose:
            print("  [Screener] No pairs passed all criteria.")
        return pd.DataFrame()

    df = (pd.DataFrame(results)
            .sort_values("Score")
            .reset_index(drop=True)
            .head(cfg["top_n"]))

    if verbose:
        print(f"\n  [Screener] {len(df)} pair(s) passed (showing top {cfg['top_n']}):")
        print(df[["Pair", "EG_pvalue", "HalfLife", "Hurst", "RetCorr", "Score"]].to_string(index=False))

    return df


# ─────────────────────────────────────────────────────────────────────────────
# STANDALONE RUN  (full-universe scan over a fixed in-sample window)
# ─────────────────────────────────────────────────────────────────────────────

def _fetch_universe(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    raw = yf.download(tickers, start=start, end=end,
                      auto_adjust=True, progress=False)["Close"]
    if isinstance(raw, pd.Series):
        raw = raw.to_frame()
    return raw.dropna(how="all")


def diagnose_screening(prices: pd.DataFrame, max_hl_list: list = [30, 45, 60, 90]) -> None:
    """
    Her filtre aşamasında kaç çift kaldığını göster.
    max_hl_list: farklı half-life eşiklerini aynı anda test et.
    """
    from itertools import combinations

    tickers = list(prices.columns)
    log_p   = np.log(prices)

    n_total   = 0
    n_coint   = 0
    hl_values = []   # (ticker_y, ticker_x, half_life)

    print("\n" + "="*60)
    print("  SCREENER TANISI")
    print("="*60)

    for y_col, x_col in combinations(tickers, 2):
        n_total += 1
        y, x = log_p[y_col], log_p[x_col]

        # ── Filtre 1: Kointegrasyon ──────────────────────────────
        try:
            _, pval, _ = coint(y, x)
        except Exception:
            continue
        if pval >= 0.05:
            continue
        n_coint += 1

        # ── Half-life hesapla ────────────────────────────────────
        try:
            ols_beta  = OLS(y, add_constant(x)).fit().params.iloc[1]
            spread    = y - ols_beta * x
            sp_lag    = spread.shift(1).dropna()
            sp_diff   = spread.diff().dropna()
            b         = OLS(sp_diff, add_constant(sp_lag)).fit().params.iloc[1]
            kappa     = -b
            hl        = np.log(2) / kappa if kappa > 0 else np.nan
        except Exception:
            hl = np.nan

        hl_values.append((y_col, x_col, round(hl, 1) if not np.isnan(hl) else None))

    # ── Özet ────────────────────────────────────────────────────
    print(f"\n  Toplam çift değerlendirildi : {n_total}")
    print(f"  Kointegre (p < 0.05)        : {n_coint}")

    valid_hl = [(a, b, h) for a, b, h in hl_values if h is not None and h > 0]
    print(f"  Geçerli half-life hesaplanan: {len(valid_hl)}")

    print(f"\n  Half-life eşiğine göre geçen çift sayısı:")
    for max_hl in max_hl_list:
        n = sum(1 for _, _, h in valid_hl if h <= max_hl)
        print(f"    HL <= {max_hl:3d} gün  →  {n} çift")

    print(f"\n  En düşük half-life'a sahip ilk 20 kointegre çift:")
    print(f"  {'Çift':<14}  {'Half-Life (gün)':>16}")
    print(f"  {'-'*14}  {'-'*16}")
    for y_col, x_col, h in sorted(valid_hl, key=lambda r: r[2])[:20]:
        flag = "  ← mevcut filtre geçer" if h <= 30 else ""
        print(f"  {y_col}/{x_col:<10}  {h:>14.1f}{flag}")

    # ── Öneri ───────────────────────────────────────────────────
    if valid_hl:
        median_hl = sorted(valid_hl, key=lambda r: r[2])[len(valid_hl)//2][2]
        print(f"\n  Medyan half-life: {median_hl:.1f} gün")
        if median_hl > 30:
            print(f"  → ÖNERİ: max_hl filtresini {int(median_hl * 1.2)}-{int(median_hl * 1.5)} "
                  f"güne çıkarmayı dene.")
        else:
            print(f"  → HL filtresi makul görünüyor, başka bir filtre eliyor olabilir.")
    else:
        print("\n  → Kointegre çift bulunamadı. Evren değiştirilmeli.")

    print("="*60)


if __name__ == "__main__":
    # Use 2015-2022 as in-sample window (matches pairs_trading.py train split)
    IN_SAMPLE_START = "2015-01-01"
    IN_SAMPLE_END   = "2022-01-01"   # must be before OOS period

    all_tickers = [t for group in UNIVERSE.values() for t in group]
    print(f"\nFetching {len(all_tickers)} tickers for in-sample screening "
          f"({IN_SAMPLE_START} → {IN_SAMPLE_END}) ...")

    prices = _fetch_universe(all_tickers, IN_SAMPLE_START, IN_SAMPLE_END)
    print(f"  Loaded {len(prices)} trading days, {prices.shape[1]} tickers available.\n")

    results = screen(prices, universe=all_tickers, verbose=True)

    if not results.empty:
        print("\n  Full results table:")
        print(results.to_string(index=False))

    # ── Tanı: hangi filtre kaç çifti eliyor? ──────────────────
    print("\n[Tanı modu — filtre kademelerini görmek için]")
    # adapted to use prices instead of undefined SCREEN_CONFIG and fetch_universe
    diagnose_screening(prices, max_hl_list=[20, 30, 45, 60, 90, 120])
