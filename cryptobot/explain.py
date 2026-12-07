"""Turns the model's biggest drivers into plain-English reasons (free, no AI API)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _pct(v, d=1):
    return f"{v * 100:+.{d}f}%"


def _rsi_state(v):
    return "oversold" if v < 30 else "overbought" if v > 70 else "weak" if v < 45 else "strong" if v > 55 else "neutral"


def mvrv_zone(v):
    return ("undervalued, below cost basis" if v < 1 else "fair" if v < 2.4
            else "heated" if v < 3.5 else "overheated")


def describe(name: str, v: float, push_up: bool) -> str | None:
    """One sentence for a feature value. Returns None if the value is missing."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    tiny = {"dxy_chg_1d": 0.0005, "ndx_chg_1d": 0.001, "us10y_chg_1d": 0.005, "mvrv_chg_7d": 0.005,
            "fear_greed_chg_3d": 0.5, "ret_1h": 0.0005, "ret_4h": 0.001, "ret_12h": 0.002, "ret_24h": 0.002,
            "ema20_slope": 0.0002, "ema50_slope": 0.0002, "d20_slope": 0.0005, "macd_hist": 1e-5}
    if name in tiny and abs(v) < tiny[name]:
        return None  # a change too small to be a real reason (e.g. no dollar data on weekends)
    d = "supports UP" if push_up else "supports DOWN"
    trend_word = lambda x: "uptrend" if x >= 2 else "downtrend" if x <= -2 else "sideways"
    T = {
        "rsi14": lambda: f"RSI 1h at {v:.0f} ({_rsi_state(v)})",
        "rsi14_4h": lambda: f"RSI 4h at {v:.0f} ({_rsi_state(v)})",
        "btc_rsi14": lambda: f"BTC RSI 1h at {v:.0f} ({_rsi_state(v)})",
        "stoch_rsi": lambda: f"Stochastic RSI at {v * 100:.0f} ({'oversold' if v < .2 else 'overbought' if v > .8 else 'mid-range'})",
        "macd_hist": lambda: f"MACD momentum {'turning up' if v > 0 else 'turning down'}",
        "btc_macd_hist": lambda: f"BTC MACD momentum {'turning up' if v > 0 else 'turning down'}",
        "px_vs_ema20": lambda: f"Price {abs(v) * 100:.1f}% {'above' if v > 0 else 'below'} the 20-hour average",
        "px_vs_ema50": lambda: f"Price {abs(v) * 100:.1f}% {'above' if v > 0 else 'below'} the 50-hour average",
        "px_vs_ema200": lambda: f"Price {abs(v) * 100:.1f}% {'above' if v > 0 else 'below'} the 200-hour average",
        "px_vs_ema20_4h": lambda: f"Price {abs(v) * 100:.1f}% {'above' if v > 0 else 'below'} the 4-hour trend line",
        "px_vs_ema200_4h": lambda: f"Price {'above' if v > 0 else 'below'} the long-term 4-hour trend ({_pct(v)})",
        "btc_px_vs_ema50": lambda: f"BTC {'above' if v > 0 else 'below'} its 50-hour average",
        "ema20_slope": lambda: f"Short-term trend {'rising' if v > 0 else 'falling'}",
        "ema50_slope": lambda: f"Medium-term trend {'rising' if v > 0 else 'falling'}",
        "ret_1h": lambda: f"Last hour {_pct(v, 2)}",
        "ret_4h": lambda: f"Last 4 hours {_pct(v)}",
        "ret_12h": lambda: f"Last 12 hours {_pct(v)}",
        "ret_24h": lambda: f"Last 24 hours {_pct(v)}",
        "ret_72h": lambda: f"Last 3 days {_pct(v)}",
        "btc_ret_12h": lambda: f"BTC moved {_pct(v)} in the last 12 hours",
        "atr_pct": lambda: f"Volatility {'high' if v > 0.012 else 'low'} (ATR {v * 100:.2f}% per hour)",
        "rvol_24h": lambda: f"24h volatility {'elevated' if v > 0.01 else 'calm'}",
        "bb_width": lambda: f"Bollinger bands {'wide' if v > 0.05 else 'tight (squeeze)'}",
        "bb_pos": lambda: f"Price near the {'upper' if v > 0.8 else 'lower' if v < 0.2 else 'middle of the'} Bollinger band",
        "vol_ratio": lambda: f"Volume {v:.1f}x its recent average",
        "obv_trend": lambda: f"Volume flow {'into buying' if v > 0 else 'into selling'}",
        "dist_7d_high": lambda: f"{abs(v) * 100:.1f}% below the 7-day high",
        "dist_7d_low": lambda: f"{v * 100:.1f}% above the 7-day low",
        "res_dist_pct": lambda: f"Resistance zone {v:.1f}% above price",
        "res_strength": lambda: f"Resistance zone strength {v:.0f}/4",
        "res_reach": lambda: f"Nearest resistance {'within' if v < 1 else 'beyond'} the expected 12h move",
        "sup_dist_pct": lambda: f"Support zone {abs(v):.1f}% below price",
        "sup_strength": lambda: f"Support zone strength {v:.0f}/4",
        "sup_reach": lambda: f"Nearest support {'within' if v < 1 else 'beyond'} the expected 12h move",
        "poc_dist_pct": lambda: f"Price {abs(v):.1f}% {'above' if v > 0 else 'below'} the 30-day busiest price",
        "btc_corr_30d": lambda: f"Correlation with BTC {v:.2f}",
        "us10y_chg_1d": lambda: f"US 10-year yield {'up' if v > 0 else 'down'} {abs(v) * 100:.0f} bps",
        "dxy_chg_1d": lambda: f"US dollar {'stronger' if v > 0 else 'weaker'} ({_pct(v, 2)})",
        "ndx_chg_1d": lambda: f"Nasdaq 100 {_pct(v)} last session",
        "fear_greed": lambda: f"Fear & Greed at {v:.0f} ({'extreme fear' if v < 25 else 'fear' if v < 45 else 'extreme greed' if v > 75 else 'greed' if v > 55 else 'neutral'})",
        "fear_greed_chg_3d": lambda: f"Fear & Greed {'up' if v > 0 else 'down'} {abs(v):.0f} points in 3 days",
        "mvrv": lambda: f"MVRV at {v:.2f} ({mvrv_zone(v)})",
        "mvrv_chg_7d": lambda: f"MVRV {'up' if v > 0 else 'down'} {abs(v) * 100:.1f}% in 7 days",
        "mvrv_vs_1y": lambda: f"MVRV {abs(v) * 100:.0f}% {'above' if v > 0 else 'below'} its 1-year average",
        "px_vs_d20": lambda: f"Price {abs(v) * 100:.1f}% {'above' if v > 0 else 'below'} the 20-day average",
        "px_vs_d50": lambda: f"Price {abs(v) * 100:.1f}% {'above' if v > 0 else 'below'} the 50-day average",
        "d20_slope": lambda: f"20-day average {'rising' if v > 0 else 'falling'}",
        "ret_168h": lambda: f"Last 7 days {_pct(v)}",
        "ret_720h": lambda: f"Last 30 days {_pct(v)}",
        "dd_30d": lambda: f"{abs(v) * 100:.1f}% below the 30-day high",
        "trend_1h": lambda: f"Hourly trend: {trend_word(v)}",
        "trend_1d": lambda: f"Daily trend: {trend_word(v)}",
        "hour": lambda: "Typical move for this time of day",
        "dow": lambda: "Typical move for this day of the week",
        "weekend": lambda: "Weekend trading pattern",
    }
    fn = T.get(name)
    text = fn() if fn else f"{name.replace('_', ' ')} = {v:.3g}"
    return f"{text}: {d}"


def top_reasons(row: pd.Series, contrib: np.ndarray, columns: list[str], call_up: bool, k: int = 3) -> list[str]:
    """Top drivers in the direction of the call first, then the strongest opposing one if room."""
    order = np.argsort(-np.abs(contrib))
    reasons = []
    for j in order:
        if (contrib[j] > 0) != call_up:
            continue
        s = describe(columns[j], row.get(columns[j]), contrib[j] > 0)
        if s:
            reasons.append(s)
        if len(reasons) == k:
            break
    return reasons


def strength(p: float) -> str:
    e = abs(p - 0.5)
    return "weak" if e < 0.05 else "moderate" if e < 0.10 else "strong"
