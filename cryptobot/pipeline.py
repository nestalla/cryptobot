"""Shared data loading for training and forecasting."""
from __future__ import annotations

import logging

import pandas as pd

from . import config, data_sources as ds, features

log = logging.getLogger("cryptobot")


def load_macro() -> pd.DataFrame:
    m = ds.fetch_fred()
    if len(m):
        return m
    path = config.DATA_DIR / "macro.csv"
    if path.exists():
        m = pd.read_csv(path, index_col=0, parse_dates=True)
        m.index = pd.to_datetime(m.index, utc=True)
        log.warning("using cached macro data")
        return m
    return pd.DataFrame()


def load_all(now=None):
    candles = {}
    for coin in config.COINS:  # BTC first (dict order) so XRP can use BTC features
        c = ds.load_candles(coin, now)
        if len(c) < 1000:
            log.error("%s: only %d candles available", coin, len(c))
        candles[coin] = c
    macro = load_macro()
    fng = ds.fetch_fear_greed()
    mvrv = {coin: ds.fetch_mvrv(coin) for coin in config.COINS}
    feats = features.build(candles, macro, fng, mvrv)
    return candles, feats
