"""Feature engineering. Rows are indexed by candle CLOSE time (UTC): the row at t only
uses information available at t. Label = close(t+12h) > close(t)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

H = config.HORIZON_H


# --------------------------------------------------------------------------- indicators
def ema(s, span):
    return s.ewm(span=span, adjust=False).mean()


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def atr(df, n=14):
    pc = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def round_step(price: float) -> float:
    """Psychological round-number step: ~$5,000 for BTC near $90k, $0.50 for XRP near $2."""
    if not price or price <= 0 or np.isnan(price):
        return np.nan
    return 5 * 10 ** (np.floor(np.log10(price)) - 1)


# --------------------------------------------------------------------------- levels
def swing_points(df, k=5):
    """Pivot highs/lows confirmed k bars later (no look-ahead). Returns two Series of
    level values placed at their CONFIRMATION time."""
    hi, lo = df["high"], df["low"]
    is_hi = hi == hi.rolling(2 * k + 1, center=True).max()
    is_lo = lo == lo.rolling(2 * k + 1, center=True).min()
    sh = hi.where(is_hi).shift(k)  # known k bars after the pivot
    sl = lo.where(is_lo).shift(k)
    return sh, sl


def volume_profile_levels(prices, volumes, bins=60, hvn_mult=1.5):
    """High-volume price levels (bin centers) and point of control."""
    if len(prices) < 24:
        return np.array([]), np.nan
    lo, hi = np.nanmin(prices), np.nanmax(prices)
    if not np.isfinite(lo) or hi <= lo:
        return np.array([]), np.nan
    hist, edges = np.histogram(prices, bins=bins, range=(lo, hi), weights=volumes)
    centers = (edges[:-1] + edges[1:]) / 2
    poc = centers[np.argmax(hist)]
    mean = hist.mean()
    return centers[hist > hvn_mult * mean], poc


def nearest_zone(price, levels, above=True, band=0.005):
    """Nearest cluster of levels above/below price. levels: list of (price, source).
    Returns dict(low, high, mid, dist_pct, strength, sources) or None."""
    side = [(p, s) for p, s in levels if (p > price if above else p < price) and abs(p / price - 1) <= 0.12]
    if not side:
        return None
    side.sort(key=lambda x: abs(x[0] - price))
    anchor = side[0][0]
    cluster = [(p, s) for p, s in side if abs(p / anchor - 1) <= band]
    ps = [p for p, _ in cluster]
    srcs = sorted({s for _, s in cluster})
    mid = float(np.mean(ps))
    return {
        "low": float(min(ps)),
        "high": float(max(ps)),
        "mid": mid,
        "dist_pct": (mid / price - 1) * 100,
        "strength": len(srcs),
        "sources": srcs,
    }


def zone_list(price, levels, above=True, n=2, band=0.005, max_dist=0.25):
    """Up to n distinct zones on one side, nearest first (next resistance / next support)."""
    side = sorted([(p, s) for p, s in levels if (p > price if above else p < price) and abs(p / price - 1) <= max_dist],
                  key=lambda x: abs(x[0] - price))
    zones = []
    while side and len(zones) < n:
        anchor = side[0][0]
        cl = [(p, s) for p, s in side if abs(p / anchor - 1) <= band]
        side = [x for x in side if x not in cl]
        ps, srcs = [p for p, _ in cl], sorted({s for _, s in cl})
        mid = float(np.mean(ps))
        zones.append({"low": float(min(ps)), "high": float(max(ps)), "mid": mid,
                      "dist_pct": (mid / price - 1) * 100, "strength": len(srcs), "sources": srcs})
    return zones


def historical_levels(win: pd.DataFrame, sh: pd.Series, sl: pd.Series, price: float):
    """Levels that can be rebuilt from price history alone (so they are backtestable)."""
    levels = []
    levels += [(float(v), "swing high") for v in sh.dropna().tail(12).values]
    levels += [(float(v), "swing low") for v in sl.dropna().tail(12).values]
    tp = ((win["high"] + win["low"] + win["close"]) / 3).values
    hvn, poc = volume_profile_levels(tp, win["volume"].values)
    levels += [(float(v), "high-volume zone") for v in hvn]
    step = round_step(price)
    if np.isfinite(step):
        base = np.floor(price / step) * step
        levels += [(float(base + i * step), "round number") for i in (-2, -1, 0, 1, 2, 3)]
    return levels, poc


# --------------------------------------------------------------------------- main feature builder
def price_features(c: pd.DataFrame) -> pd.DataFrame:
    """c: hourly candles indexed by START time. Returns features indexed by CLOSE time."""
    df = c.copy()
    df.index = df.index + pd.Timedelta(hours=1)
    close = df["close"]
    f = pd.DataFrame(index=df.index)

    # trend
    for span, name in ((20, "ema20"), (50, "ema50"), (200, "ema200"), (80, "ema20_4h"), (200 * 4, "ema200_4h")):
        e = ema(close, span)
        f[f"px_vs_{name}"] = close / e - 1
    f["ema20_slope"] = ema(close, 20).pct_change(5)
    f["ema50_slope"] = ema(close, 50).pct_change(5)
    macd = ema(close, 12) - ema(close, 26)
    f["macd_hist"] = (macd - ema(macd, 9)) / close

    # momentum
    f["rsi14"] = rsi(close, 14)
    f["rsi14_4h"] = rsi(close, 56)
    r = f["rsi14"]
    f["stoch_rsi"] = (r - r.rolling(14).min()) / (r.rolling(14).max() - r.rolling(14).min())
    for n in (1, 4, 12, 24, 72):
        f[f"ret_{n}h"] = close.pct_change(n)

    # volatility
    a = atr(df, 14)
    f["atr_pct"] = a / close
    m20, s20 = close.rolling(20).mean(), close.rolling(20).std()
    f["bb_width"] = 4 * s20 / m20
    f["bb_pos"] = (close - (m20 - 2 * s20)) / (4 * s20)
    lr = np.log(close).diff()
    f["rvol_24h"] = lr.rolling(24).std()

    # volume
    f["vol_ratio"] = df["volume"] / df["volume"].rolling(20).mean()
    obv = (np.sign(close.diff()).fillna(0) * df["volume"]).cumsum()
    f["obv_trend"] = obv.diff(12) / df["volume"].rolling(24).sum()

    # 7-day range
    f["dist_7d_high"] = close / df["high"].rolling(168).max() - 1
    f["dist_7d_low"] = close / df["low"].rolling(168).min() - 1

    # liquidity zones from history (swing points, volume profile, round numbers)
    sh, sl = swing_points(df)
    exp_move = (f["rvol_24h"] * np.sqrt(H)).values
    cols = {k: np.full(len(df), np.nan) for k in (
        "res_dist_pct", "res_strength", "sup_dist_pct", "sup_strength", "poc_dist_pct", "res_reach", "sup_reach")}
    W = 720  # 30 days
    highs, lows = df["high"], df["low"]
    for i in range(W, len(df)):
        win = df.iloc[i - W:i + 1]
        price = close.iat[i]
        lv, poc = historical_levels(win, sh.iloc[i - W:i + 1], sl.iloc[i - W:i + 1], price)
        res = nearest_zone(price, lv, above=True)
        sup = nearest_zone(price, lv, above=False)
        if res:
            cols["res_dist_pct"][i] = res["dist_pct"]
            cols["res_strength"][i] = res["strength"]
            if exp_move[i] > 0:
                cols["res_reach"][i] = (res["dist_pct"] / 100) / exp_move[i]
        if sup:
            cols["sup_dist_pct"][i] = sup["dist_pct"]
            cols["sup_strength"][i] = sup["strength"]
            if exp_move[i] > 0:
                cols["sup_reach"][i] = abs(sup["dist_pct"] / 100) / exp_move[i]
        if np.isfinite(poc):
            cols["poc_dist_pct"][i] = (price / poc - 1) * 100
    for k, v in cols.items():
        f[k] = v

    # higher-timeframe trend context (daily ≈ 24 hourly bars), so a rally inside an
    # uptrend is not read the same way as a bounce inside a downtrend
    e20, e50 = ema(close, 20), ema(close, 50)
    d20, d50 = ema(close, 20 * 24), ema(close, 50 * 24)
    f["px_vs_d20"] = close / d20 - 1
    f["px_vs_d50"] = close / d50 - 1
    f["d20_slope"] = d20.pct_change(24)
    f["ret_168h"] = close.pct_change(168)
    f["ret_720h"] = close.pct_change(720)
    f["dd_30d"] = close / df["high"].rolling(720).max() - 1
    f["trend_1h"] = np.sign(close - e20) + np.sign(e20 - e50) + np.sign(e20.diff(5))
    f["trend_1d"] = np.sign(close - d20) + np.sign(d20 - d50) + np.sign(d20.diff(24))

    # time
    f["hour"] = f.index.hour
    f["dow"] = f.index.dayofweek
    f["weekend"] = (f["dow"] >= 5).astype(int)
    return f


def add_cross_asset(f: pd.DataFrame, btc_f: pd.DataFrame, own_close: pd.Series, btc_close: pd.Series):
    cols = ["ret_12h", "rsi14", "px_vs_ema50", "macd_hist"]
    x = btc_f[cols].add_prefix("btc_")
    f = f.join(x, how="left")
    r1, r2 = own_close.pct_change(), btc_close.reindex(own_close.index).pct_change()
    f["btc_corr_30d"] = r1.rolling(720).corr(r2)
    return f


def _asof(f: pd.DataFrame, other: pd.DataFrame, name: str) -> pd.DataFrame:
    """merge_asof with matching datetime units; never lets an optional input break a run."""
    try:
        left = f.sort_index()
        left.index = pd.DatetimeIndex(left.index).as_unit("ns")
        right = other.sort_index()
        right.index = pd.DatetimeIndex(right.index).tz_convert("UTC").as_unit("ns")
        return pd.merge_asof(left, right, left_index=True, right_index=True, direction="backward")
    except Exception as e:  # noqa: BLE001
        import logging
        logging.getLogger("cryptobot.features").warning("skipping %s features: %s", name, e)
        return f


def add_macro(f: pd.DataFrame, macro: pd.DataFrame, fng: pd.Series):
    """Daily data lagged one full day (FRED publishes with a delay)."""
    if macro is not None and len(macro):
        m = pd.DataFrame(index=macro.index)
        if "dgs10" in macro:
            m["us10y_chg_1d"] = macro["dgs10"].diff()
        if "dxy" in macro:
            m["dxy_chg_1d"] = macro["dxy"].pct_change(fill_method=None)
        if "ndx" in macro:
            m["ndx_chg_1d"] = macro["ndx"].pct_change(fill_method=None)
        m.index = m.index + pd.Timedelta(days=1, hours=23)  # usable from the end of the following day
        f = _asof(f, m, "macro")
    if fng is not None and len(fng):
        g = pd.DataFrame({"fear_greed": fng, "fear_greed_chg_3d": fng.diff(3)})
        g.index = g.index + pd.Timedelta(days=1)  # daily value usable after the day ends
        f = _asof(f, g, "fear & greed")
    return f


def add_mvrv(f: pd.DataFrame, mvrv: pd.Series | None):
    """Daily MVRV, usable from the end of the following day (no look-ahead)."""
    if mvrv is None or not len(mvrv):
        return f
    m = pd.DataFrame({"mvrv": mvrv})
    m["mvrv_chg_7d"] = mvrv.pct_change(7, fill_method=None)
    m["mvrv_vs_1y"] = mvrv / mvrv.rolling(365, min_periods=90).mean() - 1
    m.index = m.index + pd.Timedelta(days=1, hours=1)
    return _asof(f, m, "MVRV")


def add_label(f: pd.DataFrame, close_by_close_time: pd.Series):
    fut = close_by_close_time.shift(-H)
    f["future_ret"] = fut / close_by_close_time - 1
    f["label"] = (fut > close_by_close_time).astype(float).where(fut.notna())
    return f


NON_FEATURES = {"label", "future_ret"}


def model_columns(f: pd.DataFrame) -> list[str]:
    return [c for c in f.columns if c not in NON_FEATURES]


def build(candles: dict[str, pd.DataFrame], macro: pd.DataFrame, fng: pd.Series,
          mvrv: dict[str, pd.Series] | None = None) -> dict[str, pd.DataFrame]:
    """Returns {coin: feature frame with label} for every coin."""
    pf = {c: price_features(df) for c, df in candles.items()}
    closes = {c: df["close"].set_axis(df.index + pd.Timedelta(hours=1)) for c, df in candles.items()}
    out = {}
    for coin, f in pf.items():
        if coin != "BTC" and "BTC" in pf:
            f = add_cross_asset(f, pf["BTC"], closes[coin], closes["BTC"])
        f = add_macro(f, macro, fng)
        f = add_mvrv(f, (mvrv or {}).get(coin))
        f = add_label(f, closes[coin])
        out[coin] = f
    return out
