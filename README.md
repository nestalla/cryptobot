# CryptoBot

Twice-daily 12-hour direction forecast for **BTC** and **XRP**: UP or DOWN with a probability,
the top 3 reasons, nearest resistance and support (liquidity zones), and risk flags.
Runs free on GitHub Actions at **1:00 PM and 1:00 AM Manila time**, publishes to GitHub Pages,
and emails each forecast.

> Research tool only, not financial advice. Short-term crypto moves are mostly noise:
> a 53–56% hit rate over hundreds of forecasts is a good result.

## What it uses (all free)

| Area | Source |
| --- | --- |
| Price (hourly candles) | Coinbase Exchange, Kraken fallback |
| Order book (buy/sell walls) | Coinbase + Kraken |
| Funding, open interest, long/short | OKX, Bybit fallback |
| Macro (10y yield, dollar, Nasdaq 100) | FRED (free API key) |
| Fear & Greed | alternative.me |
| MVRV (on-chain) | Coin Metrics community API |
| US economic calendar | faireconomy.media weekly feed |
| News | CoinDesk, Cointelegraph, The Block, Decrypt RSS, scored by FinBERT |

## One-time setup (about 15 minutes)

1. **Create the repo** `nestalla/cryptobot` on GitHub as **Public** (free GitHub Pages needs it)
   and upload all these files, keeping the folders (`cryptobot/`, `docs/`, `.github/workflows/`).
2. **Free FRED key**: sign up at fred.stlouisfed.org → My Account → API Keys → Request API key.
3. **Gmail app password**: in your Google Account → Security, turn on 2-Step Verification,
   then search "App passwords" and create one named CryptoBot. Copy the 16-character password.
4. **Add secrets**: repo → Settings → Secrets and variables → Actions → New repository secret:

   | Name | Value |
   | --- | --- |
   | `FRED_API_KEY` | your FRED key |
   | `GMAIL_USER` | nestalla7@gmail.com |
   | `GMAIL_APP_PASSWORD` | the 16-character app password |
   | `EMAIL_TO` | nestalla7@gmail.com |

5. **Turn on Pages**: Settings → Pages → Source: *Deploy from a branch* → Branch `main`, folder `/docs`.
   Your page: `https://nestalla.github.io/cryptobot/`
6. **First run**: Actions tab → *Forecast* → *Run workflow*. The first run downloads ~4 years of
   candles and trains the models, so it takes 10–20 minutes. Later runs take a few minutes.
   Check the log for the line `walk-forward hit … PASSED` or `did NOT beat baselines`.

After that it runs on its own twice a day, and retrains on the 1st of each month.

## Run now (on-demand forecasts)

Tap **Run now** on the page for a fresh forecast at any time (about 3–4 minutes). One-time setup:
tap ⚙ and follow the steps to create a fine-grained GitHub token limited to this repo with
**Actions: Read and write**. The token is saved only in that browser. On-demand runs are not
emailed, are marked "Run now" in the history, and count in the hit rate.

The page also shows the live price every 30 seconds, the move since the forecast and whether the
call is currently winning, time left, RSI 1h/4h, MVRV, and a 3-day chart with the liquidity zones.

## Search any coin

Type any Coinbase-listed symbol (SOL, ETH, DOGE…) in the search box at the top and tap **Analyze**.
The live chart appears at once; the full analysis (12-hour forecast, reasons, RSI, MVRV, 50/100 MAs,
volume, resistance/support, liquidity) runs on GitHub in about 3–6 minutes the first time and is shown
above BTC and XRP. Searched coins are never emailed or added to the hit rate. **✕ Remove** returns to
BTC and XRP only. Results are saved in `docs/data/adhoc/<COIN>.json`; a coin's model is reused for 7 days.

## How it works

```
GitHub Actions (05:00 + 17:00 UTC)
  ├─ data_sources.py  price, order book, derivatives, macro, fear & greed, calendar, RSS
  ├─ features.py      ~45 features: trend, momentum, volatility, volume, liquidity zones,
  │                   BTC→XRP cross-asset, macro, time
  ├─ live.py          order-book walls, liquidation estimates, FinBERT news, calendar
  ├─ model.py         LightGBM per coin, walk-forward tested, calibrated probabilities
  ├─ explain.py       SHAP drivers → plain-English reasons
  ├─ run_forecast.py  grades the forecast from 12h ago, writes docs/data/, sends email
  └─ docs/index.html  the page
```

- **Label**: UP if the close 12 hours later is higher than the close at run time.
- **Always a direction**: UP when probability ≥ 50%, otherwise DOWN. Strength: weak (<55%),
  moderate (55–60%), strong (≥60%).
- **Liquidity zones**: clusters of swing highs/lows, high-volume price zones (30-day volume
  profile), round numbers, order-book walls and estimated liquidation levels. Zone strength =
  how many of these line up within 0.5%.
- **Validation**: 18 monthly walk-forward folds plus an untouched final 90 days. Results are in
  `docs/data/model_report.json`. If the model doesn't beat *always UP*, *repeat last 12h* and a
  coin flip, the page and email show an "unproven" warning.
- **Live-only signals** (order book, derivatives, news, calendar) have no free history. They are
  logged to `data/live_features.csv` from day one and shown on the card. After ~6 months, set
  `USE_LIVE_FEATURES_IN_MODEL = True` in `cryptobot/config.py` so the next retrain uses them.

## Run locally (optional)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
export FRED_API_KEY=...            # optional; macro features are skipped without it
python -m cryptobot.train          # train + walk-forward report
python -m cryptobot.run_forecast   # one forecast (email only if the Gmail variables are set)
```

## Notes

- GitHub's scheduler can start runs 5–15 minutes late. Forecasts always use the last completed
  hourly candle (e.g. the 1:00 PM close), so grading stays exact.
- Coinbase relisted XRP in July 2023, so XRP history starts there.
- If OKX and Bybit both block GitHub's servers, derivatives show as unavailable and the run continues.
