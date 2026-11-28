"""
Stateless LightGBM + Conformal Calibration inference engine.
Uses ONLY `lightgbm`, `numpy`, and standard library `json`/`math` (zero pandas/sklearn/duckdb).
"""

from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path
from typing import TypedDict
import lightgbm as lgb
import numpy as np

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

FEATURE_ORDER: tuple[str, ...] = (
    "prev_leg_arr_delay_min",
    "turnaround_slack_min",
    "effective_slack_min",
    "leg_number_of_day",
    "origin_inbound_delay_rate_1h",
    "origin_congestion_ratio",
    "dest_congestion_ratio",
    "sched_block_min",
    "hour_of_day",
    "day_of_week",
)


class PredictionResult(TypedDict):
    prob_delay_15: float
    prob_delay_45: float
    p10_delay_min: float
    p50_delay_min: float
    p90_delay_min: float


def _platt_transform(raw_prob: float, coef: float, intercept: float) -> float:
    p = min(max(raw_prob, 1e-6), 1.0 - 1e-6)
    logit = math.log(p / (1.0 - p))
    z = min(max(coef * logit + intercept, -30.0), 30.0)
    return 1.0 / (1.0 + math.exp(-z))


class TailGraphPredictor:
    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = artifacts_dir
        self.calibration = json.loads((artifacts_dir / "calibration.json").read_text(encoding="utf-8"))
        self.ablation = json.loads((artifacts_dir / "ablation_metrics.json").read_text(encoding="utf-8"))

        self.feature_names: list[str] = list(self.calibration["feature_names"])
        if tuple(self.feature_names) != FEATURE_ORDER:
            raise RuntimeError(f"Artifact feature mismatch: {self.feature_names} != {list(FEATURE_ORDER)}")

        # Primary booster is model.txt (p50 median delay), paired with quantile & binary boosters
        self.booster_p50 = lgb.Booster(model_file=str(artifacts_dir / "model.txt"))
        self.booster_p10 = lgb.Booster(model_file=str(artifacts_dir / "model_p10.txt"))
        self.booster_p90 = lgb.Booster(model_file=str(artifacts_dir / "model_p90.txt"))
        self.booster_d15 = lgb.Booster(model_file=str(artifacts_dir / "model_delay15.txt"))
        self.booster_d45 = lgb.Booster(model_file=str(artifacts_dir / "model_delay45.txt"))

        self.q_hat_80 = float(self.calibration["conformal_cqr"]["q_hat_80_min"])
        self.platt_15 = self.calibration["probability_calibration"]["delay_15"]
        self.platt_45 = self.calibration["probability_calibration"]["delay_45"]

    def score_features(self, features: dict[str, float]) -> PredictionResult:
        vec = np.array([[float(features[col]) for col in FEATURE_ORDER]], dtype=np.float64)

        raw_p50 = float(self.booster_p50.predict(vec)[0])
        raw_p10 = float(self.booster_p10.predict(vec)[0])
        raw_p90 = float(self.booster_p90.predict(vec)[0])

        raw_prob15 = float(self.booster_d15.predict(vec)[0])
        raw_prob45 = float(self.booster_d45.predict(vec)[0])

        prob_15 = _platt_transform(raw_prob15, float(self.platt_15["coef"]), float(self.platt_15["intercept"]))
        prob_45 = _platt_transform(raw_prob45, float(self.platt_45["coef"]), float(self.platt_45["intercept"]))
        prob_45 = min(prob_45, prob_15)

        # Apply Conformalized Quantile Regression adjustment & enforce non-crossing quantiles
        p50 = round(raw_p50, 1)
        p10 = round(min(raw_p10, raw_p50) - self.q_hat_80, 1)
        p90 = round(max(raw_p90, raw_p50) + self.q_hat_80, 1)

        return {
            "prob_delay_15": round(prob_15, 4),
            "prob_delay_45": round(prob_45, 4),
            "p10_delay_min": max(-35.0, p10),
            "p50_delay_min": max(-25.0, p50),
            "p90_delay_min": max(p50, p90),
        }


@lru_cache(maxsize=1)
def get_predictor() -> TailGraphPredictor:
    return TailGraphPredictor()
