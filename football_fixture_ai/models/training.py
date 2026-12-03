"""Training and model selection (PRD §10–11, §22).

- Chronological split: burn-in season (Elo warm-up) | train | validation | test.
- Hybrid α, calibration and the default model are chosen on validation only.
- Test metrics are reported, never used for choices.
- The production bundle is then refit on every finished match with the chosen settings.
"""
from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from ..config import ARTIFACTS_DIR, CONFIG, Config
from ..data_pipeline.sources import FINISHED
from ..evaluation.metrics import brier_1x2, encode, expected_calibration_error, log_loss_1x2
from .elo_model import EloProbabilityModel, outcome_label
from .goal_model import GoalModel
from .hybrid_model import ProbabilityCalibrator, blend, tune_alpha
from .result_model import ResultModel

log = logging.getLogger(__name__)
BUNDLE_PATH = ARTIFACTS_DIR / "model_bundle.joblib"


def finished(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["status"] == FINISHED) & df["home_goals"].notna()]


def default_split(seasons: list[str]) -> dict[str, list[str]]:
    """Last complete season = test, the one before = validation, first = Elo burn-in."""
    s = sorted(seasons)
    if len(s) < 4:
        raise ValueError(f"need at least 4 complete seasons, got {s}")
    return {"burn_in": s[:1], "train": s[1:-2], "validation": [s[-2]], "test": [s[-1]]}


class Predictor:
    """Everything needed to turn feature rows into hybrid probabilities."""

    def __init__(self, cfg: Config, alpha: float, ml_kind: str, use_calibration: bool, default_model: str):
        self.cfg, self.alpha, self.ml_kind = cfg, alpha, ml_kind
        self.use_calibration, self.default_model = use_calibration, default_model
        self.elo = EloProbabilityModel(cfg.elo.home_advantage)
        self.ml = GoalModel(ml_kind)
        self.poisson = GoalModel("poisson")
        self.calibrator: ProbabilityCalibrator | None = None
        self.version: str = ""

    def fit(self, train: pd.DataFrame) -> "Predictor":
        self.elo.fit(train)
        self.ml.fit(train)
        self.poisson.fit(train)
        return self

    def components(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        return {"elo": self.elo.predict_proba(df), "ml": self.ml.predict_proba(df),
                "poisson": self.poisson.predict_proba(df)}

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        c = self.components(df)
        if self.default_model == "hybrid":
            p = blend(c["elo"], c["ml"], self.alpha)
        else:
            p = c[self.default_model]
        if self.calibrator is not None:
            p = self.calibrator.transform(p)
        lam_h, lam_a = self.ml.expected_goals(df)
        return pd.DataFrame({
            "match_id": df["match_id"].to_numpy(),
            "p_home_win": p[:, 0], "p_draw": p[:, 1], "p_away_win": p[:, 2],
            "p_elo_home": c["elo"][:, 0], "p_elo_draw": c["elo"][:, 1], "p_elo_away": c["elo"][:, 2],
            "p_ml_home": c["ml"][:, 0], "p_ml_draw": c["ml"][:, 1], "p_ml_away": c["ml"][:, 2],
            "expected_home_goals": lam_h, "expected_away_goals": lam_a,
            "model_version": self.version,
        })


def _metrics(p: np.ndarray, y: np.ndarray) -> dict:
    return {"log_loss": log_loss_1x2(p, y), "brier": brier_1x2(p, y), "ece": expected_calibration_error(p, y)}


def _baseline(train: pd.DataFrame, n: int) -> np.ndarray:
    """League-average outcome frequencies (captures historical home advantage)."""
    y = encode([outcome_label(h, a) for h, a in zip(train["home_goals"], train["away_goals"])])
    freq = np.bincount(y, minlength=3) / len(y)
    return np.tile(freq, (n, 1))


def evaluate_candidates(features: pd.DataFrame, cfg: Config = CONFIG) -> dict:
    fin = finished(features)
    complete = [s for s, g in fin.groupby("season") if len(g) >= 370]
    split = default_split(complete)
    parts = {k: fin[fin["season"].isin(v)] for k, v in split.items()}
    y = {k: encode([outcome_label(h, a) for h, a in zip(d["home_goals"], d["away_goals"])]) for k, d in parts.items()}

    # --- fit on train, predict validation & test
    elo = EloProbabilityModel(cfg.elo.home_advantage).fit(parts["train"])
    pois = GoalModel("poisson").fit(parts["train"])
    gbm = GoalModel("gbm").fit(parts["train"])
    res = ResultModel().fit(parts["train"])
    preds = {}
    for k in ("validation", "test"):
        d = parts[k]
        preds[k] = {"baseline": _baseline(parts["train"], len(d)), "elo": elo.predict_proba(d),
                    "poisson": pois.predict_proba(d), "gbm": gbm.predict_proba(d), "logistic_wdl": res.predict_proba(d)}

    val_ll = {m: log_loss_1x2(p, y["validation"]) for m, p in preds["validation"].items()}
    ml_kind = "gbm" if val_ll["gbm"] <= val_ll["poisson"] else "poisson"
    alpha, alpha_curve = tune_alpha(preds["validation"]["elo"], preds["validation"][ml_kind], y["validation"])
    for k in ("validation", "test"):
        preds[k]["hybrid"] = blend(preds[k]["elo"], preds[k][ml_kind], alpha)
    val_ll["hybrid"] = log_loss_1x2(preds["validation"]["hybrid"], y["validation"])

    # Default = hybrid only if it beats its components on validation (PRD §22)
    candidates = {m: val_ll[m] for m in ("elo", ml_kind, "hybrid")}
    default_model = min(candidates, key=candidates.get)
    default_key = "ml" if default_model == ml_kind else default_model

    # Calibration: 5-fold CV inside validation; keep it only if it lowers log loss
    p_val = preds["validation"][default_model]
    use_cal = _calibration_helps(p_val, y["validation"])

    report = {
        "split": split,
        "n": {k: int(len(v)) for k, v in parts.items()},
        "ml_kind": ml_kind, "alpha_elo": alpha, "alpha_start": cfg.hybrid_alpha_elo,
        "alpha_curve": alpha_curve, "default_model": default_model, "use_calibration": use_cal,
        "validation": {m: _metrics(p, y["validation"]) for m, p in preds["validation"].items()},
        "test": {m: _metrics(p, y["test"]) for m, p in preds["test"].items()},
    }
    report["_choice"] = (alpha, ml_kind, use_cal, default_key)
    return report


def _calibration_helps(p: np.ndarray, y: np.ndarray, folds: int = 5) -> bool:
    idx = np.arange(len(y))
    raw, cal = [], []
    for f in range(folds):
        te = idx % folds == f
        c = ProbabilityCalibrator().fit(p[~te], y[~te])
        raw.append(log_loss_1x2(p[te], y[te]))
        cal.append(log_loss_1x2(c.transform(p[te]), y[te]))
    return float(np.mean(cal)) < float(np.mean(raw)) - 1e-4


def train_production(features: pd.DataFrame, cfg: Config = CONFIG) -> tuple[Predictor, dict]:
    report = evaluate_candidates(features, cfg)
    alpha, ml_kind, use_cal, default_key = report.pop("_choice")
    fin = finished(features)
    fin = fin[~fin["season"].isin(report["split"]["burn_in"])]
    predictor = Predictor(cfg, alpha, ml_kind, use_cal, default_key).fit(fin)
    if use_cal:
        # Calibrate on the most recent season using out-of-time predictions from a model fit before it
        last = sorted(fin["season"].unique())[-1]
        prior = Predictor(cfg, alpha, ml_kind, False, default_key).fit(fin[fin["season"] != last])
        recent = fin[fin["season"] == last]
        y_recent = encode([outcome_label(h, a) for h, a in zip(recent["home_goals"], recent["away_goals"])])
        p_recent = prior.predict(recent)[["p_home_win", "p_draw", "p_away_win"]].to_numpy()
        predictor.calibrator = ProbabilityCalibrator().fit(p_recent, y_recent)

    data_hash = hashlib.sha1(pd.util.hash_pandas_object(fin[["match_id", "home_goals", "away_goals"]],
                                                        index=False).values.tobytes()).hexdigest()[:8]
    trained_at = datetime.now(timezone.utc)
    predictor.version = f"{trained_at:%Y%m%d-%H%M}-{default_key}-{data_hash}"
    report.update(model_version=predictor.version, trained_at=trained_at.isoformat(), n_train_production=len(fin))
    BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"predictor": predictor, "report": report}, BUNDLE_PATH)
    return predictor, report


def load_bundle() -> dict:
    if not BUNDLE_PATH.exists():
        raise FileNotFoundError(f"{BUNDLE_PATH} missing — run `python main.py train` first")
    return joblib.load(BUNDLE_PATH)
