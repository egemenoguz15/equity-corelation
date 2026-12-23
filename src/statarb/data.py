"""Price download and cleaning."""

import hashlib
from pathlib import Path

import pandas as pd
import yfinance as yf


def clean_prices(raw: pd.DataFrame, min_coverage: float = 0.80) -> pd.DataFrame:
    """Drop tickers with too many gaps, then forward-fill the remaining ones."""
    kept = raw.dropna(axis=1, thresh=int(len(raw) * min_coverage))
    return kept.ffill().dropna(how="all")


def load_prices(
    tickers: list[str], start: str, end: str, cache_dir: Path | None = Path(".cache")
) -> pd.DataFrame:
    """Return adjusted closes, one column per ticker, reusing a local CSV when present."""
    cache_file = None
    if cache_dir is not None:
        key = hashlib.sha256(",".join([*tickers, start, end]).encode()).hexdigest()[:12]
        cache_file = Path(cache_dir) / f"prices-{key}.csv"
        if cache_file.exists():
            return pd.read_csv(cache_file, index_col=0, parse_dates=True)

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo Finance returned no data. Check your connection and try again.")
    # Keep the requested order: it decides which stock is the dependent leg of a pair.
    closes = raw["Close"]
    prices = clean_prices(closes[[ticker for ticker in tickers if ticker in closes]])

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        prices.to_csv(cache_file)
    return prices
