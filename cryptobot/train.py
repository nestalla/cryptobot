"""Monthly retrain: python -m cryptobot.train"""
from __future__ import annotations

import logging
import sys

import pandas as pd

from . import config, model, pipeline

log = logging.getLogger("cryptobot.train")


def _with_live_features(coin: str, f: pd.DataFrame) -> pd.DataFrame:
    """Once enough live history exists (and the config flag is on), add live features."""
    path = config.DATA_DIR / "live_features.csv"
    if not config.USE_LIVE_FEATURES_IN_MODEL or not path.exists():
        return f
    live = pd.read_csv(path)
    live = live[live["coin"] == coin].copy()
    if len(live) < config.LIVE_FEATURES_MIN_ROWS:
        log.info("%s: only %d live rows; live features stay off", coin, len(live))
        return f
    live["t"] = pd.to_datetime(live["t"], utc=True)
    live = live.set_index("t").drop(columns=["coin"]).select_dtypes("number").add_prefix("live_")
    return f.join(live, how="inner")


def run(feats: dict | None = None) -> list[dict]:
    if feats is None:
        _, feats = pipeline.load_all()
    reports = []
    for coin, f in feats.items():
        f = _with_live_features(coin, f)
        rep = model.train_coin(coin, f)
        wf, ho = rep["walk_forward"], rep["holdout"]
        log.info(
            "%s: walk-forward hit %.1f%% (always-up %.1f%%, persistence %.1f%%), brier %.4f | holdout hit %.1f%% | %s",
            coin, wf["hit_rate"] * 100, wf["baseline_always_up"] * 100, wf["baseline_persistence"] * 100,
            wf["brier"], ho["hit_rate"] * 100, "PASSED" if rep["passed"] else "did NOT beat baselines",
        )
        reports.append(rep)
    model.save_report(reports)
    return reports


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run()
    sys.exit(0)
