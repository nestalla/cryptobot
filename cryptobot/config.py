"""CryptoBot settings. Everything here is free to run."""
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"            # cached candles, live snapshots (committed to repo)
MODEL_DIR = ROOT / "models"         # trained models + calibrators
SITE_DIR = ROOT / "docs"            # GitHub Pages folder
SITE_DATA = SITE_DIR / "data"       # forecasts.json, history.csv, model_report.json

MANILA = ZoneInfo("Asia/Manila")

HORIZON_H = 12                      # forecast 12 hours ahead

COINS = {
    "BTC": {
        "coinbase": "BTC-USD",
        "kraken": "XBTUSD",
        "okx_swap": "BTC-USDT-SWAP",
        "okx_ccy": "BTC",
        "bybit": "BTCUSDT",
        "history_start": "2022-01-01",
    },
    "XRP": {
        "coinbase": "XRP-USD",      # Coinbase relisted XRP in July 2023, so history starts there
        "kraken": "XRPUSD",
        "okx_swap": "XRP-USDT-SWAP",
        "okx_ccy": "XRP",
        "bybit": "XRPUSDT",
        "history_start": "2023-07-14",
    },
}

# FRED series (free API key): 10-year yield, broad dollar index, Nasdaq 100
FRED_SERIES = {"dgs10": "DGS10", "dxy": "DTWEXBGS", "ndx": "NASDAQ100"}

NEWS_FEEDS = [
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "https://cointelegraph.com/rss",
    "https://www.theblock.co/rss.xml",
    "https://decrypt.co/feed",
]

CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
FEAR_GREED_URL = "https://api.alternative.me/fng/?limit=0&format=json"

# Live-only features (order book, derivatives, news, calendar) are logged from day one.
# Flip this to True at a monthly retrain once ~6 months of live history exist.
USE_LIVE_FEATURES_IN_MODEL = False
LIVE_FEATURES_MIN_ROWS = 300        # per coin, before live features may be used

# Walk-forward validation
WF_TEST_MONTHS = 18                 # monthly test folds
HOLDOUT_DAYS = 90                   # untouched final test period

HTTP_TIMEOUT = 20
USER_AGENT = "CryptoBot/1.0 (+https://github.com/nestalla/cryptobot)"


def coin_cfg(sym: str) -> dict:
    """Settings for any Coinbase-listed coin (BTC/XRP use the table above)."""
    sym = sym.upper()
    if sym in COINS:
        return COINS[sym]
    return {"coinbase": f"{sym}-USD", "kraken": f"{sym}USD", "okx_swap": f"{sym}-USDT-SWAP",
            "okx_ccy": sym, "bybit": f"{sym}USDT", "history_start": "2022-01-01"}
