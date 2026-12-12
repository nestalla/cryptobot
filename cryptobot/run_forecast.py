"""Twice-daily run (1 PM and 1 AM Manila): python -m cryptobot.run_forecast

1. Update data   2. Grade forecasts from 12h ago   3. Forecast BTC and XRP
4. Write docs/data/forecasts.json + history.csv   5. Email the result"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config, data_sources as ds, explain, features, live, model, notify, pipeline, train

log = logging.getLogger("cryptobot.run")
HIST_PATH = config.SITE_DATA / "history.csv"
HIST_COLS = ["run_time_utc", "run_time_manila", "coin", "price", "prob_up", "call", "prob_call", "strength",
             "target_time_utc", "target_price", "actual", "correct", "move_pct", "status", "model_validated", "kind"]


def manila(ts: pd.Timestamp, short=False) -> str:
    t = ts.tz_convert(config.MANILA)
    return t.strftime("%-I:%M %p") if short else t.strftime("%b %-d, %Y %-I:%M %p")


def _clean(v):
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else round(float(v), 6)
    if isinstance(v, np.integer):
        return int(v)
    return v


# --------------------------------------------------------------------------- history + scoring
def load_history() -> pd.DataFrame:
    if HIST_PATH.exists():
        h = pd.read_csv(HIST_PATH).reindex(columns=HIST_COLS)
        return h.astype({"actual": object, "status": object, "call": object, "strength": object, "kind": object})
    return pd.DataFrame(columns=HIST_COLS)


def grade(hist: pd.DataFrame, candles: dict[str, pd.DataFrame]) -> pd.DataFrame:
    for i, r in hist[hist["status"] == "pending"].iterrows():
        c = candles.get(r["coin"])
        if c is None or not len(c):
            continue
        closes = c["close"].set_axis(c.index + pd.Timedelta(hours=1))
        tt = pd.Timestamp(r["target_time_utc"])
        if tt not in closes.index:
            continue
        tp = float(closes[tt])
        up = tp > float(r["price"])
        hist.loc[i, ["target_price", "actual", "correct", "move_pct", "status"]] = [
            tp, "UP" if up else "DOWN", int((r["call"] == "UP") == up), (tp / float(r["price"]) - 1) * 100, "scored"]
    return hist


def scorecard(hist: pd.DataFrame, coin: str, now: pd.Timestamp) -> dict:
    s = hist[(hist["coin"] == coin) & (hist["status"] == "scored")].copy()
    if not len(s):
        return {"n": 0}
    s["t"] = pd.to_datetime(s["run_time_utc"], utc=True)
    s30 = s[s["t"] >= now - pd.Timedelta(days=30)]
    correct = s["correct"].astype(float)
    return {
        "n": int(len(s)),
        "hit": float(correct.mean()),
        "n_30d": int(len(s30)),
        "hit_30d": float(s30["correct"].astype(float).mean()) if len(s30) else None,
        "always_up_hit": float((s["actual"] == "UP").mean()),
    }


def daily_mas(c: pd.DataFrame, price: float) -> dict:
    """50- and 100-day simple moving averages of completed daily (UTC) closes."""
    closes = c["close"].set_axis(c.index + pd.Timedelta(hours=1))
    daily = closes.resample("D", label="left", closed="left").last()
    if len(daily) and closes.index[-1].hour != 0:
        daily = daily.iloc[:-1]  # drop today's unfinished day
    out = {}
    for n in (50, 100):
        if len(daily) >= n:
            ma = float(daily.tail(n).mean())
            out[f"ma{n}"] = ma
            out[f"ma{n}_dist_pct"] = (price / ma - 1) * 100      # where price is vs the MA
            out[f"ma{n}_move_pct"] = (ma / price - 1) * 100      # move needed to reach the MA
    if "ma50" in out and "ma100" in out:
        out["trend"] = "50-day above 100-day (uptrend)" if out["ma50"] > out["ma100"] else "50-day below 100-day (downtrend)"
    return out


def volume_stats(c: pd.DataFrame) -> dict:
    """Coinbase volume in USD: last hour and last 24h, with the 7-day highs and lows."""
    w = c.tail(168)
    if len(w) < 168:
        return {}
    usd = (w["volume"] * w["close"]).set_axis(w.index + pd.Timedelta(hours=1))
    days = [usd.iloc[i * 24:(i + 1) * 24] for i in range(7)]  # 7 back-to-back 24h windows ending now
    day_sums = [(d.index[-1], float(d.sum())) for d in days]
    hi_d, lo_d = max(day_sums, key=lambda x: x[1]), min(day_sums, key=lambda x: x[1])
    hi_h, lo_h = usd.idxmax(), usd.idxmin()
    lbl = lambda ts: ts.tz_convert(config.MANILA).strftime("%b %-d, %-I %p")
    return {
        "last_hour_usd": float(usd.iloc[-1]),
        "last_24h_usd": day_sums[-1][1],
        "high_24h_usd": hi_d[1], "high_24h_end": lbl(hi_d[0]),
        "low_24h_usd": lo_d[1], "low_24h_end": lbl(lo_d[0]),
        "high_hour_usd": float(usd[hi_h]), "high_hour_at": lbl(hi_h),
        "low_hour_usd": float(usd[lo_h]), "low_hour_at": lbl(lo_h),
        "vs_7d_avg_day": day_sums[-1][1] / (sum(v for _, v in day_sums) / 7) - 1,
    }


# --------------------------------------------------------------------------- main
def analyze_coin(coin, f, c, bundle, validated, heads, events, now, log_live=True):
    """Full card for one coin: forecast, reasons, levels, liquidity, MAs, volume, RSI, MVRV."""
    d = {"data_notes": []}
    t = f.index.max()
    if t < pd.Timestamp(now) - pd.Timedelta(hours=3):
        d["data_notes"].append(f"Latest price is from {manila(t)}; data may be stale")
    price = float(c["close"].iloc[-1])

    # live signals (logged for future training; shown on the card)
    book = ds.fetch_order_book(coin)
    derivs = ds.fetch_derivatives(coin) or {}
    if not book:
        d["data_notes"].append("Order book unavailable")
    if not derivs:
        d["data_notes"].append("Derivatives data unavailable")
    bsig, blevels = live.book_signals(book, price)
    lsig, llevels = live.liquidation_levels(c, price, derivs.get("oi_change_24h"))
    nsig, high_news = live.news_signals(heads, coin)
    csig, cal_inside = live.calendar_signals(events, t)
    live_row = {"t": t.isoformat(), "coin": coin, **bsig, **lsig, **nsig, **csig,
                **{k: v for k, v in derivs.items() if k != "source"}}
    if log_live:
        live.log_live_row(live_row)

    row = f.loc[[t]].drop(columns=["label", "future_ret"], errors="ignore")
    for k, v in live_row.items():
        if k not in ("t", "coin"):
            row[f"live_{k}"] = v
    p, contrib = model.predict(bundle, row)
    call_up = p >= 0.5
    mas = daily_mas(c, price)
    ma_levels = [(mas[k], f"{k[2:]}-day MA") for k in ("ma50", "ma100") if k in mas]
    # structure (swings, volume zones, round numbers, MAs) -> resistance / support
    res_list, sup_list = live.display_zones(c, price, ma_levels)
    res, sup = (res_list[0] if res_list else None), (sup_list[0] if sup_list else None)
    # liquidity (order-book walls, estimated liquidations) -> upper / lower band
    liq_levels = blevels + llevels
    liq_up = features.zone_list(price, liq_levels, True, 1, band=0.004, max_dist=0.10)
    liq_dn = features.zone_list(price, liq_levels, False, 1, band=0.004, max_dist=0.10)
    liquidity = {"upper": liq_up[0] if liq_up else None, "lower": liq_dn[0] if liq_dn else None}

    risks = [f"{e['title']} at {manila(e['time'], short=True)} Manila, inside this window" for e in cal_inside]
    risks += [f"High-impact news: {h['title']}" for h in high_news[:2]]
    if derivs.get("funding_rate") is not None and abs(derivs["funding_rate"]) > 0.0005:
        side = "longs" if derivs["funding_rate"] > 0 else "shorts"
        risks.append(f"Funding rate {derivs['funding_rate'] * 100:.3f}%: {side} crowded, squeeze risk")

    d.update({
        "price": price,
        "run_time_utc": t.isoformat(),
        "prob_up": round(p, 4),
        "call": "UP" if call_up else "DOWN",
        "prob_call": round(p if call_up else 1 - p, 4),
        "strength": explain.strength(p),
        "reasons": explain.top_reasons(row.iloc[0].reindex(bundle["columns"]), contrib, bundle["columns"], call_up),
        "resistance": res,
        "support": sup,
        "resistances": res_list,
        "supports": sup_list,
        "moving_averages": mas,
        "liquidity": liquidity,
        "liq_levels": [[round(float(lp), 8), lab] for lp, lab in llevels],   # estimated liquidation prices
        "risks": risks,
        "live": {k: _clean(v) for k, v in live_row.items() if k not in ("t", "coin")},
        "model_validated": validated,
        "volume": volume_stats(c),
        "rsi_1h": _clean(f.at[t, "rsi14"]),
        "rsi_4h": _clean(f.at[t, "rsi14_4h"]),
        "mvrv": _clean(f.at[t, "mvrv"]) if "mvrv" in f else None,
        "mvrv_zone": explain.mvrv_zone(f.at[t, "mvrv"]) if "mvrv" in f and pd.notna(f.at[t, "mvrv"]) else None,
        "target_time_utc": (t + pd.Timedelta(hours=config.HORIZON_H)).isoformat(),
        "chart": [[ts.isoformat(), round(float(v), 6)] for ts, v in
                  c["close"].tail(168).set_axis(c.index[-168:] + pd.Timedelta(hours=1)).items()],
    })

    return d, t, p


def _slot_start(now: datetime) -> pd.Timestamp:
    """Start of the current 12h forecast slot: 05:00 or 17:00 UTC (1 PM / 1 AM Manila)."""
    ts = pd.Timestamp(now).floor("h")
    for back in range(0, 13):
        cand = ts - pd.Timedelta(hours=back)
        if cand.hour in (5, 17):
            return cand
    return ts


def run():
    now = datetime.now(timezone.utc)
    kind = os.environ.get("RUN_KIND", "scheduled")
    if kind == "scheduled":
        # The forecast is started on time by an outside timer; GitHub's own (often late) schedule is a
        # backup. Whichever comes second finds this slot already done and stops, so no double email.
        h = load_history()
        done = h[(h["kind"].fillna("scheduled") == "scheduled") &
                 (pd.to_datetime(h["run_time_utc"], utc=True) >= _slot_start(now))]
        if len(done):
            log.info("Scheduled forecast for this slot already done (%s); skipping.", done["run_time_utc"].iloc[-1])
            return None
    candles, feats = pipeline.load_all(now)

    if any(model.load(c) is None for c in config.COINS):
        log.info("No trained model yet: training first (takes a few minutes)")
        train.run(feats)

    report_path = config.SITE_DATA / "model_report.json"
    reports = {r["coin"]: r for r in json.loads(report_path.read_text())} if report_path.exists() else {}

    heads = live.score_headlines(ds.fetch_headlines(config.HORIZON_H, now))
    events = ds.fetch_calendar()

    hist = grade(load_history(), candles)
    out = {"generated_utc": now.isoformat(timespec="seconds"), "kind": kind, "coins": {}, "headlines": []}
    run_t = None

    for coin in config.COINS:
        f, bundle = feats[coin], model.load(coin)
        if not len(f) or bundle is None:
            out["coins"][coin] = {"data_notes": ["No price data or model available; skipped this run"]}
            continue
        validated = bool(reports.get(coin, {}).get("passed", False))
        d, t, p = analyze_coin(coin, f, candles[coin], bundle, validated, heads, events, now)
        out["coins"][coin] = d
        run_t = t if run_t is None else max(run_t, t)

        prev = hist[(hist["coin"] == coin) & (hist["status"] == "scored")].tail(1)
        if len(prev):
            pr = prev.iloc[0]
            d["previous"] = {"call": pr["call"], "prob_call": float(pr["prob_call"]), "actual": pr["actual"],
                             "correct": bool(int(pr["correct"])), "move_pct": float(pr["move_pct"])}

        new = {"run_time_utc": t.isoformat(), "run_time_manila": manila(t), "coin": coin, "price": d["price"],
               "prob_up": round(p, 4), "call": d["call"], "prob_call": d["prob_call"], "strength": d["strength"],
               "target_time_utc": (t + pd.Timedelta(hours=config.HORIZON_H)).isoformat(),
               "status": "pending", "model_validated": int(validated), "kind": kind}
        hist = hist[~((hist["coin"] == coin) & (hist["run_time_utc"] == new["run_time_utc"]))]  # reruns replace
        hist = pd.concat([hist, pd.DataFrame([new])], ignore_index=True)

    if run_t is not None:
        out["run_time_manila"] = manila(run_t)
        out["run_time_manila_short"] = manila(run_t, short=True)
        out["target_time_manila"] = manila(run_t + pd.Timedelta(hours=config.HORIZON_H))
    else:
        out["run_time_manila"] = out["run_time_manila_short"] = out["target_time_manila"] = manila(pd.Timestamp(now))
    out["model_validated"] = all(d.get("model_validated", False) for d in out["coins"].values())
    for coin, d in out["coins"].items():
        d["scorecard"] = scorecard(hist, coin, pd.Timestamp(now))
    out["headlines"] = [{"title": h["title"], "source": h["source"], "link": h["link"], "impact": h["impact"],
                         "sentiment": round(h["sentiment"], 2), "coins": h["coins"],
                         "time_manila": manila(pd.Timestamp(h["time"]), short=True)} for h in heads[:15]]
    out["page_url"] = os.environ.get("PAGE_URL", "")

    config.SITE_DATA.mkdir(parents=True, exist_ok=True)
    # long daily closes for the page's weekly/monthly moving averages
    try:
        long_hist = {}
        for coin in config.COINS:
            ph = ds.fetch_price_history(coin)
            if len(ph):
                long_hist[coin] = [[ts.strftime("%Y-%m-%d"), round(float(v), 6)] for ts, v in ph.items()]
        if long_hist:
            (config.SITE_DATA / "daily_history.json").write_text(json.dumps(long_hist, separators=(",", ":")))
    except Exception as e:  # noqa: BLE001
        log.warning("daily history not written: %s", e)
    hist.to_csv(HIST_PATH, index=False)
    (config.SITE_DATA / "forecasts.json").write_text(json.dumps(out, indent=2, default=_clean))
    log.info("Forecast written (%s run): %s", kind, notify.subject(out))
    if kind == "scheduled":
        notify.send(out)
    else:
        log.info("On-demand run: no email")
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run()
