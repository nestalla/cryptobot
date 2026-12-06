"""Live-only signals: order-book walls, estimated liquidation clusters, derivatives,
news and calendar. These have no free history, so they are logged from go-live
(data/live_features.csv) and shown on the forecast card."""
from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd

from . import config, features

log = logging.getLogger("cryptobot.live")


# --------------------------------------------------------------------------- order book
def book_signals(book: dict | None, price: float) -> tuple[dict, list]:
    """Walls = 0.25% buckets within ±5% holding >3x the median bucket's USD size."""
    if not book:
        return {}, []
    out, levels = {}, []
    edges = np.arange(-5, 5.0001, 0.25)

    def bucket(orders):
        p = np.array([o[0] for o in orders])
        usd = np.array([o[0] * o[1] for o in orders])
        pct = (p / price - 1) * 100
        m = (pct >= -5) & (pct <= 5)
        hist, _ = np.histogram(pct[m], bins=edges, weights=usd[m])
        return hist

    bids, asks = bucket(book["bids"]), bucket(book["asks"])
    centers = (edges[:-1] + edges[1:]) / 2
    within2 = np.abs(centers) <= 2
    b2, a2 = bids[within2].sum(), asks[within2].sum()
    out["book_bid_usd_2pct"] = b2
    out["book_ask_usd_2pct"] = a2
    out["book_imbalance_2pct"] = (b2 - a2) / (b2 + a2) if (b2 + a2) else np.nan

    for side, hist, sign, label in ((bids, bids, -1, "buy wall"), (asks, asks, 1, "sell wall")):
        nz = hist[hist > 0]
        if not len(nz):
            continue
        med = np.median(nz)
        walls = [(centers[i], hist[i]) for i in range(len(hist)) if hist[i] > 3 * med and np.sign(centers[i]) == sign]
        if walls:
            nearest = min(walls, key=lambda w: abs(w[0]))
            key = "ask_wall" if sign > 0 else "bid_wall"
            out[f"{key}_dist_pct"] = nearest[0]
            out[f"{key}_usd"] = nearest[1]
            levels += [(price * (1 + c / 100), label) for c, _ in walls]
    bw, aw = out.get("bid_wall_usd", 0), out.get("ask_wall_usd", 0)
    out["wall_ratio"] = (bw / aw) if aw else np.nan
    return out, levels


# --------------------------------------------------------------------------- liquidations (estimate)
def liquidation_levels(candles: pd.DataFrame, price: float, oi_change: float | None) -> tuple[dict, list]:
    """Rough estimate: traders who opened positions at the last 3 days' busiest prices
    with 10x/25x/50x leverage get force-closed at entry*(1 -/+ 1/L). Weighted by volume.
    Only meaningful when open interest has been rising (new leveraged positions)."""
    win = candles.tail(72)
    if len(win) < 24:
        return {}, []
    tp = ((win["high"] + win["low"] + win["close"]) / 3).values
    vol = win["volume"].values
    hist, edges = np.histogram(tp, bins=24, weights=vol)
    centers = (edges[:-1] + edges[1:]) / 2
    top = centers[np.argsort(hist)[-5:]]
    longs = [(p * (1 - 1 / L), "long liquidations") for p in top for L in (10, 25, 50)]
    shorts = [(p * (1 + 1 / L), "short liquidations") for p in top for L in (10, 25, 50)]
    longs = [x for x in longs if x[0] < price]
    shorts = [x for x in shorts if x[0] > price]
    out = {}
    if longs:
        out["liq_long_dist_pct"] = (max(p for p, _ in longs) / price - 1) * 100
    if shorts:
        out["liq_short_dist_pct"] = (min(p for p, _ in shorts) / price - 1) * 100
    if oi_change is not None and oi_change < 0:
        return out, []  # OI falling: leverage already flushed, don't treat as zones
    return out, longs + shorts


# --------------------------------------------------------------------------- news
HIGH = r"\b(sec|etf|lawsuit|ruling|court|hack|hacked|exploit|fed|fomc|rate cut|rate hike|cpi|inflation|ban|bankrupt|insolvenc|outage|halt|approv|tariff|liquidat|delist)\w*"
MED = r"\b(whale|inflow|outflow|treasury|regulat|stablecoin|reserve|partnership|listing|upgrade|mining|miner)\w*"
POS = r"\b(surge|soar|rally|jump|gain|record|bull|approv|inflow|adopt|breakout|rebound)\w*"
NEG = r"\b(plunge|crash|drop|fall|slump|bear|hack|exploit|outflow|ban|lawsuit|sell-off|selloff|liquidat|fear)\w*"

_finbert = None


def _load_finbert():
    global _finbert
    if _finbert is None:
        try:
            from transformers import pipeline

            _finbert = pipeline("text-classification", model="ProsusAI/finbert", top_k=None, truncation=True)
        except Exception as e:  # noqa: BLE001
            log.warning("FinBERT unavailable (%s); using keyword sentiment", e)
            _finbert = False
    return _finbert


def _keyword_sentiment(t: str) -> float:
    p, n = len(re.findall(POS, t, re.I)), len(re.findall(NEG, t, re.I))
    return 0.0 if p + n == 0 else (p - n) / (p + n)


def score_headlines(heads: list[dict]) -> list[dict]:
    model = _load_finbert()
    sents = None
    if model and heads:
        try:
            res = model([h["title"] for h in heads], batch_size=16)
            sents = []
            for r in res:
                d = {x["label"].lower(): x["score"] for x in r}
                sents.append(d.get("positive", 0) - d.get("negative", 0))
        except Exception as e:  # noqa: BLE001
            log.warning("FinBERT scoring failed: %s", e)
    for i, h in enumerate(heads):
        t = h["title"]
        h["sentiment"] = float(sents[i]) if sents else _keyword_sentiment(t)
        h["impact"] = "high" if re.search(HIGH, t, re.I) else "medium" if re.search(MED, t, re.I) else "low"
        coins = []
        if re.search(r"\b(xrp|ripple)\b", t, re.I):
            coins.append("XRP")
        if re.search(r"\b(bitcoin|btc)\b", t, re.I):
            coins.append("BTC")
        h["coins"] = coins or ["market"]
    return heads


def news_signals(heads: list[dict], coin: str) -> tuple[dict, list[dict]]:
    sym_re = re.compile(rf"\b{re.escape(coin)}\b", re.I)
    rel = [h for h in heads if coin in h["coins"] or "market" in h["coins"] or sym_re.search(h["title"])]
    if not rel:
        return {"news_count": 0}, []
    w = np.array([3 if h["impact"] == "high" else 2 if h["impact"] == "medium" else 1 for h in rel], float)
    s = np.array([h["sentiment"] for h in rel])
    high = [h for h in rel if h["impact"] == "high"]
    out = {
        "news_count": len(rel),
        "news_sentiment": float((w * s).sum() / w.sum()),
        "news_high_impact": len(high),
        "news_coin_specific": sum(1 for h in rel if coin in h["coins"] or sym_re.search(h["title"])),
    }
    if coin == "XRP":
        out["xrp_legal_etf_flag"] = int(any(re.search(r"\b(sec|etf|court|ruling|lawsuit)\w*", h["title"], re.I) for h in rel if "XRP" in h["coins"]))
    return out, sorted(high, key=lambda h: abs(h["sentiment"]), reverse=True)


# --------------------------------------------------------------------------- calendar
def calendar_signals(events: list[dict], t: pd.Timestamp) -> tuple[dict, list[dict]]:
    upcoming = [e for e in events if e["time"] > t]
    inside = [e for e in upcoming if e["time"] <= t + pd.Timedelta(hours=config.HORIZON_H)]
    out = {
        "event_in_window": int(bool(inside)),
        "hours_to_event": (upcoming[0]["time"] - t).total_seconds() / 3600 if upcoming else np.nan,
    }
    return out, inside


# --------------------------------------------------------------------------- display zones
def display_zones(candles_start_idx: pd.DataFrame, price: float, extra_levels: list, n: int = 2):
    """Zones shown on the card, nearest first: history levels + order-book walls +
    liquidation estimates + daily moving averages. Returns (resistances, supports)."""
    df = candles_start_idx.tail(721)
    df = df.set_axis(df.index + pd.Timedelta(hours=1))
    sh, sl = features.swing_points(df)
    levels, _ = features.historical_levels(df, sh, sl, price)
    levels += extra_levels
    return features.zone_list(price, levels, True, n), features.zone_list(price, levels, False, n)


def log_live_row(row: dict):
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = config.DATA_DIR / "live_features.csv"
    df = pd.DataFrame([row])
    if path.exists():
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
    df.to_csv(path, index=False)
