"""Free public data fetchers. Every function fails soft: it logs and returns None/empty
so one broken source never stops a run (except price, which is required)."""
from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

from . import config

log = logging.getLogger("cryptobot.data")
_session = requests.Session()
_session.headers["User-Agent"] = config.USER_AGENT


def _get(url, params=None, retries=3):
    for attempt in range(retries):
        try:
            r = _session.get(url, params=params, timeout=config.HTTP_TIMEOUT)
            if r.status_code == 429:
                time.sleep(2 + attempt * 3)
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            log.warning("retry %s (%s)", url, e)
            time.sleep(1 + attempt * 2)
    raise RuntimeError(f"gave up on {url}")


# --------------------------------------------------------------------------- price
CANDLE_COLS = ["open", "high", "low", "close", "volume"]


def _coinbase_candles(product: str, start: datetime, end: datetime) -> pd.DataFrame:
    """Hourly candles from Coinbase Exchange (max 300 per request)."""
    rows = []
    cur = start
    step = timedelta(hours=300)
    while cur < end:
        nxt = min(cur + step, end)
        data = _get(
            f"https://api.exchange.coinbase.com/products/{product}/candles",
            {"granularity": 3600, "start": cur.isoformat(), "end": nxt.isoformat()},
        )
        rows.extend(data)  # [time, low, high, open, close, volume]
        cur = nxt
        time.sleep(0.15)
    if not rows:
        return pd.DataFrame(columns=CANDLE_COLS)
    df = pd.DataFrame(rows, columns=["t", "low", "high", "open", "close", "volume"])
    df["t"] = pd.to_datetime(df["t"], unit="s", utc=True)
    return df.drop_duplicates("t").set_index("t").sort_index()[CANDLE_COLS].astype(float)


def _kraken_candles(pair: str) -> pd.DataFrame:
    """Last ~720 hourly candles from Kraken (fallback for recent data)."""
    data = _get("https://api.kraken.com/0/public/OHLC", {"pair": pair, "interval": 60})
    if data.get("error"):
        raise RuntimeError(data["error"])
    key = next(k for k in data["result"] if k != "last")
    df = pd.DataFrame(
        data["result"][key],
        columns=["t", "open", "high", "low", "close", "vwap", "volume", "count"],
    )
    df["t"] = pd.to_datetime(df["t"].astype(int), unit="s", utc=True)
    return df.set_index("t").sort_index()[CANDLE_COLS].astype(float)


def load_candles(coin: str, now: datetime | None = None) -> pd.DataFrame:
    """Cached hourly candles indexed by candle START time (UTC). Only complete candles.
    Updates the CSV cache in data/ incrementally."""
    cfg = config.coin_cfg(coin)
    now = now or datetime.now(timezone.utc)
    last_complete_start = now.replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = config.DATA_DIR / f"candles_{coin}.csv"

    if path.exists():
        cached = pd.read_csv(path, index_col=0, parse_dates=True)
        cached.index = pd.to_datetime(cached.index, utc=True)
        start = cached.index.max() + timedelta(hours=1)
    else:
        cached = pd.DataFrame(columns=CANDLE_COLS)
        start = pd.Timestamp(cfg["history_start"], tz="UTC").to_pydatetime()

    new = pd.DataFrame(columns=CANDLE_COLS)
    if start <= last_complete_start:
        try:
            new = _coinbase_candles(cfg["coinbase"], start, last_complete_start + timedelta(hours=1))
        except Exception as e:  # noqa: BLE001
            log.warning("Coinbase candles failed for %s (%s); trying Kraken", coin, e)
            try:
                new = _kraken_candles(cfg["kraken"])
                new = new[new.index >= pd.Timestamp(start)]
            except Exception as e2:  # noqa: BLE001
                log.error("Kraken candles failed too for %s (%s)", coin, e2)

    frames = [f for f in (cached, new) if len(f)]
    df = pd.concat(frames) if frames else pd.DataFrame(columns=CANDLE_COLS)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df[df.index <= pd.Timestamp(last_complete_start)]
    df.to_csv(path)
    return df


# --------------------------------------------------------------------------- order book
def _coinbase_book(product: str):
    d = _get(f"https://api.exchange.coinbase.com/products/{product}/book", {"level": 2})
    bids = [(float(p), float(s)) for p, s, *_ in d["bids"]]
    asks = [(float(p), float(s)) for p, s, *_ in d["asks"]]
    return bids, asks


def _kraken_book(pair: str):
    d = _get("https://api.kraken.com/0/public/Depth", {"pair": pair, "count": 500})
    if d.get("error"):
        raise RuntimeError(d["error"])
    book = next(iter(d["result"].values()))
    bids = [(float(p), float(s)) for p, s, *_ in book["bids"]]
    asks = [(float(p), float(s)) for p, s, *_ in book["asks"]]
    return bids, asks


def fetch_order_book(coin: str) -> dict | None:
    """Combined Coinbase + Kraken book. Returns {'bids': [(price, size)], 'asks': [...], 'sources': [...]}"""
    cfg = config.coin_cfg(coin)
    bids, asks, sources = [], [], []
    for name, fn, arg in (("coinbase", _coinbase_book, cfg["coinbase"]), ("kraken", _kraken_book, cfg["kraken"])):
        try:
            b, a = fn(arg)
            bids += b
            asks += a
            sources.append(name)
        except Exception as e:  # noqa: BLE001
            log.warning("order book %s failed for %s: %s", name, coin, e)
    if not sources:
        return None
    return {"bids": bids, "asks": asks, "sources": sources}


# --------------------------------------------------------------------------- derivatives
def _okx_derivs(cfg) -> dict:
    out = {}
    fr = _get("https://www.okx.com/api/v5/public/funding-rate", {"instId": cfg["okx_swap"]})
    out["funding_rate"] = float(fr["data"][0]["fundingRate"])
    oi = _get(
        "https://www.okx.com/api/v5/rubik/stat/contracts/open-interest-volume",
        {"ccy": cfg["okx_ccy"], "period": "1H"},
    )["data"]  # newest first: [ts, oi_usd, vol_usd]
    if len(oi) > 24:
        out["oi_usd"] = float(oi[0][1])
        out["oi_change_24h"] = float(oi[0][1]) / float(oi[24][1]) - 1
    ls = _get(
        "https://www.okx.com/api/v5/rubik/stat/contracts/long-short-account-ratio",
        {"ccy": cfg["okx_ccy"], "period": "1H"},
    )["data"]
    if ls:
        out["long_short_ratio"] = float(ls[0][1])
    out["source"] = "okx"
    return out


def _bybit_derivs(cfg) -> dict:
    out = {}
    t = _get("https://api.bybit.com/v5/market/tickers", {"category": "linear", "symbol": cfg["bybit"]})
    tk = t["result"]["list"][0]
    out["funding_rate"] = float(tk["fundingRate"])
    out["oi_usd"] = float(tk["openInterestValue"])
    oi = _get(
        "https://api.bybit.com/v5/market/open-interest",
        {"category": "linear", "symbol": cfg["bybit"], "intervalTime": "1h", "limit": 25},
    )["result"]["list"]  # newest first, in coins
    if len(oi) > 24:
        out["oi_change_24h"] = float(oi[0]["openInterest"]) / float(oi[24]["openInterest"]) - 1
    ls = _get(
        "https://api.bybit.com/v5/market/account-ratio",
        {"category": "linear", "symbol": cfg["bybit"], "period": "1h", "limit": 1},
    )["result"]["list"]
    if ls:
        buy, sell = float(ls[0]["buyRatio"]), float(ls[0]["sellRatio"])
        out["long_short_ratio"] = buy / sell if sell else np.nan
    out["source"] = "bybit"
    return out


def fetch_derivatives(coin: str) -> dict | None:
    cfg = config.coin_cfg(coin)
    for fn in (_okx_derivs, _bybit_derivs):
        try:
            return fn(cfg)
        except Exception as e:  # noqa: BLE001
            log.warning("derivatives %s failed for %s: %s", fn.__name__, coin, e)
    return None


# --------------------------------------------------------------------------- macro + sentiment index
def fetch_fred() -> pd.DataFrame:
    """Daily macro series from FRED. Needs free FRED_API_KEY env var; returns empty if missing."""
    key = os.environ.get("FRED_API_KEY")
    if not key:
        log.warning("FRED_API_KEY not set; macro features will be empty")
        return pd.DataFrame()
    cols = {}
    for name, sid in config.FRED_SERIES.items():
        try:
            d = _get(
                "https://api.stlouisfed.org/fred/series/observations",
                {"series_id": sid, "api_key": key, "file_type": "json", "observation_start": "2021-01-01"},
            )
            s = pd.Series(
                {pd.Timestamp(o["date"], tz="UTC"): float(o["value"]) for o in d["observations"] if o["value"] != "."}
            )
            cols[name] = s
        except Exception as e:  # noqa: BLE001
            log.warning("FRED %s failed: %s", sid, e)
    if not cols:
        return pd.DataFrame()
    df = pd.DataFrame(cols).sort_index().ffill()
    path = config.DATA_DIR / "macro.csv"
    df.to_csv(path)
    return df


def fetch_fear_greed() -> pd.Series:
    try:
        d = _get(config.FEAR_GREED_URL)["data"]
        s = pd.Series({pd.Timestamp(int(x["timestamp"]), unit="s", tz="UTC"): float(x["value"]) for x in d})
        return s.sort_index()
    except Exception as e:  # noqa: BLE001
        log.warning("fear & greed failed: %s", e)
        return pd.Series(dtype=float)


# --------------------------------------------------------------------------- on-chain (MVRV)
def fetch_mvrv(coin: str) -> pd.Series:
    """Daily MVRV ratio (market cap / realized cap) from the free Coin Metrics community API.
    Cached in data/mvrv_<coin>.csv; returns the cache if the API fails."""
    path = config.DATA_DIR / f"mvrv_{coin}.csv"
    url = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
    params = {"assets": coin.lower(), "metrics": "CapMVRVCur", "frequency": "1d",
              "start_time": "2021-01-01", "page_size": 10000}
    vals = {}
    try:
        d = _get(url, params)
        while True:
            for row in d.get("data", []):
                if row.get("CapMVRVCur") not in (None, ""):
                    vals[pd.Timestamp(row["time"]).tz_convert("UTC").normalize()] = float(row["CapMVRVCur"])
            nxt = d.get("next_page_url")
            if not nxt:
                break
            d = _get(nxt)
    except Exception as e:  # noqa: BLE001
        log.warning("MVRV failed for %s: %s", coin, e)
    if vals:
        s = pd.Series(vals).sort_index()
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        s.rename("mvrv").to_csv(path)
        return s
    if path.exists():
        c = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
        c.index = pd.to_datetime(c.index, utc=True)
        return c
    return pd.Series(dtype=float)


def fetch_price_history(coin: str) -> pd.Series:
    """Long daily USD close history (Coin Metrics community, free) for 50/100-week and
    50/100-month averages on the page. Cached in data/price_daily_<coin>.csv."""
    path = config.DATA_DIR / f"price_daily_{coin}.csv"
    url = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
    params = {"assets": coin.lower(), "metrics": "PriceUSD", "frequency": "1d",
              "start_time": "2013-01-01", "page_size": 10000}
    vals = {}
    try:
        d = _get(url, params)
        while True:
            for row in d.get("data", []):
                if row.get("PriceUSD") not in (None, ""):
                    vals[pd.Timestamp(row["time"]).tz_convert("UTC").normalize()] = float(row["PriceUSD"])
            nxt = d.get("next_page_url")
            if not nxt:
                break
            d = _get(nxt)
    except Exception as e:  # noqa: BLE001
        log.warning("price history failed for %s: %s", coin, e)
    if vals:
        s = pd.Series(vals).sort_index()
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        s.rename("close").to_csv(path)
        return s
    if path.exists():
        c = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
        c.index = pd.to_datetime(c.index, utc=True)
        return c
    return pd.Series(dtype=float)


# --------------------------------------------------------------------------- calendar
def fetch_calendar() -> list[dict]:
    """High-impact US releases this week: [{'title', 'time' (UTC Timestamp)}]."""
    try:
        d = _get(config.CALENDAR_URL)
    except Exception as e:  # noqa: BLE001
        log.warning("calendar failed: %s", e)
        return []
    out = []
    for ev in d:
        if ev.get("country") == "USD" and ev.get("impact") == "High":
            try:
                out.append({"title": ev["title"], "time": pd.Timestamp(ev["date"]).tz_convert("UTC")})
            except Exception:  # noqa: BLE001
                continue
    return sorted(out, key=lambda e: e["time"])


# --------------------------------------------------------------------------- news
def fetch_headlines(hours: int = 12, now: datetime | None = None) -> list[dict]:
    import feedparser

    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=hours)
    seen, out = set(), []
    for url in config.NEWS_FEEDS:
        try:
            resp = _session.get(url, timeout=config.HTTP_TIMEOUT)
            feed = feedparser.parse(resp.content)
        except Exception as e:  # noqa: BLE001
            log.warning("feed %s failed: %s", url, e)
            continue
        for e in feed.entries:
            tp = e.get("published_parsed") or e.get("updated_parsed")
            if not tp:
                continue
            ts = datetime(*tp[:6], tzinfo=timezone.utc)
            title = (e.get("title") or "").strip()
            if ts < cutoff or not title or title.lower() in seen:
                continue
            seen.add(title.lower())
            out.append({"title": title, "time": ts, "link": e.get("link", ""), "source": url.split("/")[2]})
    return sorted(out, key=lambda x: x["time"], reverse=True)
