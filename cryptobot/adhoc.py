"""On-demand analysis of any Coinbase-listed coin (from the page's search box).

    COIN=SOL python -m cryptobot.adhoc

Builds the same card as BTC/XRP (12h forecast, reasons, levels, liquidity, MAs,
volume, RSI, MVRV) and writes docs/data/adhoc/<COIN>.json. Never emailed, never
added to the history or hit-rate scorecard."""
from __future__ import annotations

import json
import logging
import os
import re
import sys
from datetime import datetime, timezone

import joblib
import pandas as pd

from . import config, data_sources as ds, features, live, model, pipeline
from .run_forecast import _clean, analyze_coin, manila

log = logging.getLogger("cryptobot.adhoc")
MODEL_MAX_AGE_DAYS = 7


def _model_for(coin: str, f: pd.DataFrame) -> tuple[dict, dict]:
    """Reuse a model trained in the last 7 days, otherwise train (walk-forward when possible)."""
    path = config.MODEL_DIR / f"{coin}.joblib"
    rep_path = config.MODEL_DIR / f"{coin}_report.json"
    if path.exists() and rep_path.exists():
        rep = json.loads(rep_path.read_text())
        age = pd.Timestamp.now(tz="UTC") - pd.Timestamp(rep["trained_utc"])
        if age < pd.Timedelta(days=MODEL_MAX_AGE_DAYS) and rep.get("version") == model.MODEL_VERSION:
            return joblib.load(path), rep
    try:
        rep = model.train_coin(coin, f)
    except RuntimeError as e:  # short history: no room for walk-forward testing
        log.warning("%s: %s; training without validation", coin, e)
        data = f.dropna(subset=["label"])
        cols = features.model_columns(data)
        from sklearn.isotonic import IsotonicRegression
        m = model._new_model().fit(data[cols], data["label"].values)
        calib = IsotonicRegression(out_of_bounds="clip").fit([0, 1], [0, 1])
        joblib.dump({"model": m, "calibrator": calib, "columns": cols, "medians": data[cols].median(),
                     "backend": model.BACKEND}, path)
        rep = {"coin": coin, "trained_utc": datetime.now(timezone.utc).isoformat(timespec="minutes"),
               "rows": int(len(data)), "passed": False, "version": model.MODEL_VERSION, "note": "too little history to test the model"}
    rep_path.write_text(json.dumps(rep, default=str))
    return joblib.load(path), rep


def run(sym: str):
    sym = sym.strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{2,10}", sym):
        raise SystemExit(f"Invalid coin symbol: {sym!r}")
    out_dir = config.SITE_DATA / "adhoc"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{sym}.json"
    now = datetime.now(timezone.utc)
    result = {"coin": sym, "generated_utc": now.isoformat(timespec="seconds"), "kind": "search"}

    try:
        candles = {"BTC": ds.load_candles("BTC", now)}
        if sym != "BTC":
            candles[sym] = ds.load_candles(sym, now)
        c = candles[sym]
        if len(c) < 24 * 60:
            raise RuntimeError(f"{sym}-USD has too little price history on Coinbase ({len(c)} hours)")
        macro = pipeline.load_macro()
        fng = ds.fetch_fear_greed()
        mvrv = {k: ds.fetch_mvrv(k) for k in candles}
        f = features.build(candles, macro, fng, mvrv)[sym]

        bundle, rep = _model_for(sym, f)
        heads = live.score_headlines(ds.fetch_headlines(config.HORIZON_H, now))
        events = ds.fetch_calendar()
        d, t, p = analyze_coin(sym, f, c, bundle, bool(rep.get("passed")), heads, events, now, log_live=False)
        d["model_report"] = {k: rep.get(k) for k in ("trained_utc", "rows", "passed", "note")}
        if "walk_forward" in rep:
            d["model_report"]["walk_forward_hit"] = rep["walk_forward"]["hit_rate"]
            d["model_report"]["always_up_hit"] = rep["walk_forward"]["baseline_always_up"]
        if d.get("mvrv") is None:
            d["data_notes"].append("MVRV not available for this coin")
        ph = ds.fetch_price_history(sym)
        result.update({
            "data": d,
            "run_time_manila": manila(t),
            "target_time_manila": manila(t + pd.Timedelta(hours=config.HORIZON_H)),
            "daily_history": [[ts.strftime("%Y-%m-%d"), round(float(v), 8)] for ts, v in ph.items()] if len(ph) else [],
        })
    except Exception as e:  # noqa: BLE001
        log.exception("analysis failed for %s", sym)
        result["error"] = str(e)

    out_path.write_text(json.dumps(result, default=_clean))
    log.info("wrote %s (%s)", out_path, "error: " + result["error"] if "error" in result else
             f"{result['data']['call']} {result['data']['prob_call']:.1%}")
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("COIN", ""))
