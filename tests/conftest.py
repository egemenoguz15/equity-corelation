import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def prices() -> pd.DataFrame:
    """Synthetic market: AAA and BBB are cointegrated, CCC is an independent random walk."""
    rng = np.random.default_rng(7)
    days = pd.bdate_range("2018-01-01", periods=760)
    base = 4 + np.cumsum(rng.normal(0, 0.012, len(days)))
    gap = np.zeros(len(days))
    for t in range(1, len(days)):
        gap[t] = 0.93 * gap[t - 1] + rng.normal(0, 0.006)
    other = 4 + np.cumsum(rng.normal(0, 0.012, len(days)))
    return pd.DataFrame(
        {"AAA": np.exp(0.5 + base + gap), "BBB": np.exp(base), "CCC": np.exp(other)}, index=days)
