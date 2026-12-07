"""Model training with walk-forward validation, baselines and calibration.
Uses LightGBM; falls back to scikit-learn if LightGBM is not installed."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from . import config
from .features import model_columns

log = logging.getLogger("cryptobot.model")

try:
    import lightgbm as lgb

    BACKEND = "lightgbm"
except Exception:  # noqa: BLE001
    lgb = None
    BACKEND = "sklearn"


MODEL_VERSION = 2  # 2: higher-timeframe trend features + smooth calibration


def _new_model():
    if BACKEND == "lightgbm":
        return lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.02, num_leaves=15, min_child_samples=200,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, verbose=-1,
        )
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=200)


class PlattCalibrator:
    """Smooth probability calibration (logistic fit on the model's log-odds).
    Unlike isotonic steps, every small change in the inputs moves the probability."""

    def fit(self, p, y):
        from sklearn.linear_model import LogisticRegression
        self.lr = LogisticRegression(C=1.0).fit(_logit(np.asarray(p)).reshape(-1, 1), np.asarray(y))
        return self

    def predict(self, p):
        return self.lr.predict_proba(_logit(np.asarray(p, dtype=float)).reshape(-1, 1))[:, 1]


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def contributions(model, X: pd.DataFrame, medians: pd.Series) -> np.ndarray:
    """Per-feature push on the log-odds of UP (SHAP values with LightGBM;
    replace-with-median occlusion with the fallback backend)."""
    if BACKEND == "lightgbm":
        return model.booster_.predict(X, pred_contrib=True)[:, :-1]
    base = _logit(model.predict_proba(X)[:, 1])
    out = np.zeros(X.shape)
    for j, c in enumerate(X.columns):
        Xo = X.copy()
        Xo[c] = medians[c]
        out[:, j] = base - _logit(model.predict_proba(Xo)[:, 1])
    return out


# --------------------------------------------------------------------------- metrics
def metrics(p: np.ndarray, y: np.ndarray, ret12_prev: np.ndarray) -> dict:
    call = p >= 0.5
    hit = float((call == (y == 1)).mean())
    strong = (p >= 0.55) | (p <= 0.45)
    persist = ret12_prev > 0
    buckets = {}
    for lo, hi in ((0.5, 0.55), (0.55, 0.6), (0.6, 1.01)):
        m = (np.maximum(p, 1 - p) >= lo) & (np.maximum(p, 1 - p) < hi)
        if m.sum():
            buckets[f"{int(lo*100)}-{min(int(hi*100),100)}%"] = {"n": int(m.sum()), "hit": float((call[m] == (y[m] == 1)).mean())}
    return {
        "n": int(len(y)),
        "hit_rate": hit,
        "brier": float(np.mean((p - y) ** 2)),
        "strong_n": int(strong.sum()),
        "strong_hit_rate": float((call[strong] == (y[strong] == 1)).mean()) if strong.any() else None,
        "baseline_always_up": float((y == 1).mean()),
        "baseline_persistence": float((persist == (y == 1)).mean()),
        "baseline_coin_flip": 0.5,
        "by_confidence": buckets,
    }


def _passes(m: dict) -> bool:
    return (
        m["hit_rate"] > m["baseline_always_up"]
        and m["hit_rate"] > m["baseline_persistence"]
        and m["hit_rate"] > 0.5
        and m["brier"] < 0.25
    )


# --------------------------------------------------------------------------- training
def train_coin(coin: str, f: pd.DataFrame) -> dict:
    data = f.dropna(subset=["label"])
    cols = model_columns(data)
    X, y = data[cols], data["label"].values
    ret_prev = data["ret_12h"].fillna(0).values
    t = data.index

    holdout_start = t.max() - pd.Timedelta(days=config.HOLDOUT_DAYS)
    dev = t < holdout_start - pd.Timedelta(hours=config.HORIZON_H)
    hold = t >= holdout_start

    # walk-forward over the last WF_TEST_MONTHS months of the dev period
    dev_t = t[dev]
    month_starts = pd.date_range(dev_t.max() - pd.DateOffset(months=config.WF_TEST_MONTHS), dev_t.max(), freq="MS", tz="UTC")
    oos_p, oos_idx = [], []
    for i, ms in enumerate(month_starts):
        me = month_starts[i + 1] if i + 1 < len(month_starts) else dev_t.max() + pd.Timedelta(hours=1)
        tr = dev & (t < ms - pd.Timedelta(hours=config.HORIZON_H))
        te = dev & (t >= ms) & (t < me)
        if tr.sum() < 3000 or te.sum() < 50:
            continue
        m = _new_model().fit(X[tr], y[tr])
        oos_p.append(m.predict_proba(X[te])[:, 1])
        oos_idx.append(np.where(te)[0])
    if not oos_p:
        raise RuntimeError(f"{coin}: not enough history for walk-forward testing")
    oos_p = np.concatenate(oos_p)
    oos_idx = np.concatenate(oos_idx)
    wf = metrics(oos_p, y[oos_idx], ret_prev[oos_idx])

    calib = PlattCalibrator().fit(oos_p, y[oos_idx])

    # untouched final test period
    m_dev = _new_model().fit(X[dev], y[dev])
    hp = calib.predict(m_dev.predict_proba(X[hold])[:, 1])
    ho = metrics(hp, y[hold], ret_prev[hold])

    # live model: all labelled data
    final = _new_model().fit(X, y)
    medians = X.median()
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "calibrator": calib, "columns": cols, "medians": medians, "backend": BACKEND},
                config.MODEL_DIR / f"{coin}.joblib")

    passed = _passes(wf) and ho["hit_rate"] > ho["baseline_always_up"]
    return {
        "coin": coin,
        "version": MODEL_VERSION,
        "trained_utc": datetime.now(timezone.utc).isoformat(timespec="minutes"),
        "backend": BACKEND,
        "rows": int(len(data)),
        "history_from": str(t.min()),
        "features": len(cols),
        "walk_forward": wf,
        "holdout": ho,
        "passed": bool(passed),
    }


def load(coin: str) -> dict | None:
    path = config.MODEL_DIR / f"{coin}.joblib"
    return joblib.load(path) if path.exists() else None


def predict(bundle: dict, row: pd.DataFrame) -> tuple[float, np.ndarray]:
    X = row.reindex(columns=bundle["columns"])
    raw = bundle["model"].predict_proba(X)[:, 1]
    p = float(bundle["calibrator"].predict(raw)[0])
    contrib = contributions(bundle["model"], X, bundle["medians"])[0]
    return p, contrib


def save_report(reports: list[dict]):
    config.SITE_DATA.mkdir(parents=True, exist_ok=True)
    (config.SITE_DATA / "model_report.json").write_text(json.dumps(reports, indent=2, default=str))
