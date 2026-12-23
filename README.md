# Pairs trading, tested honestly

A walk-forward backtest of a cointegration-based pairs trading strategy on 107 US large caps, 2015–2026.

**The short answer: the strategy has no edge.** It earned about 2% in total over nine out-of-sample years, and lost about 2% once two flaws in the original method are corrected. The value of this project is in the testing: every parameter is fitted on past data only, costs are charged, and the weak spots are written down.

![Growth of 1 unit and drawdown, pairs portfolio against buy and hold](docs/overview.png)

## Results

Out of sample, January 2017 to January 2026, 0.1% transaction cost:

| | Original method | Corrected method | Buy and hold |
|---|---:|---:|---:|
| Total return | +2.00% | −2.08% | +308.48% |
| Annualised volatility | 2.81% | 0.83% | 17.74% |
| Sharpe ratio (4% risk-free rate) | −1.33 | −5.11 | 0.75 |
| Maximum drawdown | −6.81% | −4.42% | −35.79% |
| Trades | 57 | 102 | – |

Buy and hold is there for context rather than as a target: it carries full market risk, while the pairs portfolio is dollar-neutral and mostly in cash. The backtest gives idle cash no interest, so the Sharpe ratio is harsh on it.

<details>
<summary>Return per pair</summary>

![Total return of each traded pair](docs/pairs.png)

</details>

## How it works

The history is cut into 18 folds. Each one trains on 504 trading days and trades the next 126.

1. **Screen.** Of 5,671 possible pairs, keep those with a return correlation of at least 0.60, an Engle-Granger p-value below 0.05, a half-life of 5 to 60 days and a Hurst exponent below 0.5. The best eight go on.
2. **Fit.** A Kalman filter tracks the hedge ratio. The entry threshold (1.0, 1.5 or 2.0 standard deviations) is the one with the best Sharpe ratio on the training window.
3. **Trade.** Enter when the spread is stretched. Exit when it returns to within 0.5 standard deviations, or after three half-lives. Orders execute the day after the signal.
4. **Combine.** Pairs share the capital equally.

## Quick start

Needs Python 3.11 or newer.

```bash
git clone https://github.com/egemenoguz15/equity-corelation.git
cd equity-corelation
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .

statarb backtest                 # about a minute; writes report and charts to results/
statarb backtest --corrected     # with both method corrections
statarb screen --tickers V MA JPM BAC GS MS --funnel
```

Prices come from Yahoo Finance and are cached in `.cache/`. No API key is needed.

## Known limitations

**Fixed by `--corrected`:**

- **Cold filters.** The correlation filter needs 60 days of history, but the original method restarts it in every test window. No trade can open in the first 60 of each 126 days, and the volatility filter never switches on at all. The corrected run feeds it the training history.
- **Hindsight in position sizing.** Capital is split among the pairs that *turned out* to trade, which nobody knows in advance. The corrected run also reserves a share for selected pairs that stay idle.

**Still open:**

- **Survivorship bias.** The universe is today's large caps, so companies that failed or shrank are missing.
- **Many tests, few trades.** Screening thousands of pairs at p < 0.05 produces false positives, and most pairs trade fewer than five times.
- **Fragile inputs.** The same code gave +0.80% in the report committed in July 2026 and +2.00% on prices downloaded in December. Yahoo revises its adjusted prices, and small changes alter which pairs pass.
- **Simple costs.** Borrowing fees and market impact are not modelled, and positions still open at the end of a fold close for free.

## Project layout

```
src/statarb/
  config.py      universe and every parameter
  data.py        price download, cleaning, cache
  screener.py    pair selection
  stats.py       half-life, Hurst exponent, Kalman filter
  signals.py     entry, exit and filter rules
  backtest.py    walk-forward engine
  metrics.py     performance measures
  charts.py, report.py, cli.py
tests/           includes a look-ahead check: changing future prices must not change past returns
```

```bash
pip install pytest ruff
pytest
ruff check .
```

## Türkçe özet

Birlikte hareket eden hisse çiftlerini bulup aralarındaki fark açıldığında işlem yapan bir stratejinin, yalnızca geçmiş veriye bakarak yapılmış testi. Sonuç: strateji kazandırmıyor. Dokuz yılda toplam getiri yaklaşık %2, yöntemdeki iki hata düzeltildiğinde ise yaklaşık −%2.

*This is a research project, not investment advice.*
