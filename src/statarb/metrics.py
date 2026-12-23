"""Performance measurement."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def sharpe_ratio(returns: pd.Series, risk_free: float = 0.04) -> float:
    if len(returns) < 5:
        return float("-inf")
    vol = returns.std()
    if vol == 0:
        return 0.0
    return float((returns.mean() - risk_free / TRADING_DAYS) / vol * np.sqrt(TRADING_DAYS))


def count_trades(returns: pd.Series) -> int:
    """Number of times the return series goes from idle to active."""
    return int((returns != 0).astype(int).diff().clip(lower=0).sum())


def equity_curve(returns: pd.Series) -> pd.Series:
    return (1 + returns).cumprod()


def drawdown(returns: pd.Series) -> pd.Series:
    equity = equity_curve(returns)
    return equity / equity.cummax() - 1


@dataclass(frozen=True)
class Performance:
    start: str
    end: str
    days: int
    total_return: float
    annual_return: float
    annual_volatility: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown: float
    trades: int
    win_rate: float

    def as_dict(self) -> dict:
        return asdict(self)


def measure(returns: pd.Series, risk_free: float = 0.04) -> Performance:
    excess = returns.mean() - risk_free / TRADING_DAYS
    scale = np.sqrt(TRADING_DAYS)
    vol, down_vol = returns.std(), returns[returns < 0].std()
    growth = equity_curve(returns).iloc[-1]
    annual = growth ** (TRADING_DAYS / len(returns)) - 1
    worst = drawdown(returns).min()
    active = returns[returns != 0]

    return Performance(
        start=str(returns.index[0].date()),
        end=str(returns.index[-1].date()),
        days=len(returns),
        total_return=float(growth - 1),
        annual_return=float(annual),
        annual_volatility=float(vol * scale),
        sharpe=float(excess / vol * scale) if vol > 0 else float("nan"),
        sortino=float(excess / down_vol * scale) if down_vol > 0 else float("nan"),
        calmar=float(annual / abs(worst)) if worst != 0 else float("nan"),
        max_drawdown=float(worst),
        trades=count_trades(returns),
        win_rate=float((active > 0).mean()) if len(active) else float("nan"),
    )
