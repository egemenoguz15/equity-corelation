"""Every tunable number of the strategy, in one place."""

from dataclasses import dataclass, field

UNIVERSE: dict[str, list[str]] = {
    "Tech": ["AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "ADBE", "CRM", "AMD", "QCOM", "TXN", "IBM",
             "INTC", "CSCO"],
    "Communication": ["GOOGL", "META", "NFLX", "DIS", "CMCSA", "VZ", "T", "CHTR"],
    "Consumer discretionary": ["AMZN", "TSLA", "HD", "MCD", "SBUX", "NKE", "LOW", "BKNG", "TJX"],
    "Consumer staples": ["WMT", "PG", "COST", "KO", "PEP", "PM", "MO", "TGT", "CL", "KHC"],
    "Financials": ["JPM", "V", "MA", "BAC", "WFC", "GS", "MS", "AXP", "C", "BLK", "SPGI", "CB"],
    "Health care": ["LLY", "UNH", "JNJ", "MRK", "ABBV", "TMO", "DHR", "PFE", "ABT", "AMGN",
                    "ISRG", "SYK", "MDT", "BMY", "CVS"],
    "Energy": ["XOM", "CVX", "COP", "EOG", "SLB", "OXY", "MPC", "PSX", "VLO"],
    "Industrials": ["GE", "CAT", "UNP", "BA", "HON", "UPS", "RTX", "LMT", "DE", "MMM"],
    "Materials": ["LIN", "SHW", "FCX", "ECL", "NEM"],
    "Real estate": ["PLD", "AMT", "EQIX", "SPG", "O", "WELL", "PSA", "DLR"],
    "Utilities": ["NEE", "DUK", "SO", "AEP", "EXC", "XEL", "SRE", "PEG"],
}


def universe_tickers() -> list[str]:
    return [ticker for group in UNIVERSE.values() for ticker in group]


@dataclass(frozen=True)
class ScreenConfig:
    """Hard filters a pair has to pass on the training window."""

    max_pvalue: float = 0.05      # Engle-Granger cointegration test
    min_half_life: float = 5      # days; faster is indistinguishable from noise
    max_half_life: float = 60     # days; slower ties up capital for too long
    max_hurst: float = 0.5        # below 0.5 means mean-reverting
    min_correlation: float = 0.60  # daily return correlation
    min_days: int = 252
    top_n: int = 8


@dataclass(frozen=True)
class StrategyConfig:
    start: str = "2015-01-01"
    end: str = "2026-06-01"

    # Walk-forward windows, in trading days
    train_days: int = 504
    test_days: int = 126

    # Entry/exit rules, in z-score units
    entry_grid: tuple[float, ...] = (1.0, 1.5, 2.0)
    exit_z: float = 0.5
    stop_z: float = 10.0
    max_hold_half_lives: float = 3

    # Signal quality filters
    corr_window: int = 60
    corr_min: float = 0.0
    vol_window: int = 126
    vol_mult: float = 2.0

    # Kalman filter for the hedge ratio
    kalman_delta: float = 1e-5
    kalman_obs_noise: float = 1e-3
    kalman_init_var: float = 1e-3

    transaction_cost: float = 0.001
    risk_free_rate: float = 0.04
    reliable_trades: int = 5      # pairs with fewer trades are flagged in the report

    # Two corrections to the original method. Off by default, so the default run
    # reproduces the originally published numbers. See "Known limitations" in the README.
    warm_filters: bool = False    # feed training history into the rolling filters
    fund_idle_pairs: bool = False  # selected pairs that never trade still hold their share

    screen: ScreenConfig = field(default_factory=ScreenConfig)
