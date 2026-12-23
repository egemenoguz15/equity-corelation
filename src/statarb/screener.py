"""Search a universe for cointegrated pairs.

Only ever pass training-window prices here. Screening on the full sample would pick pairs
that are already known to stay cointegrated in the test period.
"""

from itertools import combinations

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

from .config import ScreenConfig
from .stats import half_life, hurst_exponent, ols_beta

COLUMNS = ["y", "x", "pvalue", "beta", "half_life", "hurst", "correlation", "score"]


def evaluate_pair(prices: pd.DataFrame, y: str, x: str, cfg: ScreenConfig) -> dict | None:
    """Score one pair, or return None when it fails a filter. Lower scores are better."""
    pair = prices[[y, x]].dropna()
    if len(pair) < cfg.min_days:
        return None

    returns = pair.pct_change()
    correlation = returns[y].corr(returns[x])
    if not correlation >= cfg.min_correlation:
        return None

    log_y, log_x = np.log(pair[y]), np.log(pair[x])
    pvalue = coint(log_y, log_x)[1]
    if not pvalue < cfg.max_pvalue:
        return None

    beta = ols_beta(log_y, log_x)
    spread = log_y - beta * log_x
    life = half_life(spread)
    if not cfg.min_half_life <= life <= cfg.max_half_life:
        return None

    hurst = hurst_exponent(spread)
    if not hurst < cfg.max_hurst:
        return None

    life_rank = (life - cfg.min_half_life) / (cfg.max_half_life - cfg.min_half_life)
    score = (pvalue / cfg.max_pvalue + life_rank + hurst / cfg.max_hurst) / 3
    return dict(y=y, x=x, pvalue=pvalue, beta=beta, half_life=life, hurst=hurst,
                correlation=correlation, score=round(score, 4))


def screen(prices: pd.DataFrame, cfg: ScreenConfig | None = None) -> pd.DataFrame:
    """Return the best ``cfg.top_n`` pairs, best first."""
    cfg = cfg or ScreenConfig()
    # One vectorised pass removes most pairs before the slow cointegration test.
    correlation = prices.pct_change(fill_method=None).corr()
    found = []
    for y, x in combinations(prices.columns, 2):
        if correlation.at[y, x] >= cfg.min_correlation - 1e-9:
            result = evaluate_pair(prices, y, x, cfg)
            if result:
                found.append(result)
    table = pd.DataFrame(found, columns=COLUMNS)
    return table.sort_values("score").head(cfg.top_n).reset_index(drop=True)


def filter_funnel(prices: pd.DataFrame, cfg: ScreenConfig | None = None) -> dict[str, int]:
    """How many pairs survive each filter. Useful for judging the thresholds."""
    cfg = cfg or ScreenConfig()
    counts = {"all pairs": 0, "correlated": 0, "cointegrated": 0, "usable half-life": 0,
              "mean-reverting (Hurst)": 0}
    correlation = prices.pct_change(fill_method=None).corr()
    for y, x in combinations(prices.columns, 2):
        counts["all pairs"] += 1
        pair = prices[[y, x]].dropna()
        if len(pair) < cfg.min_days or not correlation.at[y, x] >= cfg.min_correlation:
            continue
        counts["correlated"] += 1
        log_y, log_x = np.log(pair[y]), np.log(pair[x])
        if not coint(log_y, log_x)[1] < cfg.max_pvalue:
            continue
        counts["cointegrated"] += 1
        spread = log_y - ols_beta(log_y, log_x) * log_x
        if not cfg.min_half_life <= half_life(spread) <= cfg.max_half_life:
            continue
        counts["usable half-life"] += 1
        if hurst_exponent(spread) < cfg.max_hurst:
            counts["mean-reverting (Hurst)"] += 1
    return counts
