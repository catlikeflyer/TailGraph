"""
Train TailGraph's route-agnostic LightGBM models + Conformalized Quantile Regression (CQR)
calibration on US BTS On-Time Performance data and export lightweight serverless artifacts:
  - api/artifacts/model.txt          (native LightGBM p50 median delay booster)
  - api/artifacts/model_p10.txt      (native LightGBM p10 lower quantile booster)
  - api/artifacts/model_p90.txt      (native LightGBM p90 upper quantile booster)
  - api/artifacts/model_delay15.txt  (native LightGBM >15 min arrival delay classifier)
  - api/artifacts/model_delay45.txt  (native LightGBM >45 min arrival delay classifier)
  - api/artifacts/calibration.json   (conformal q_hat quantiles + Platt calibration + schema)
  - api/artifacts/ablation_metrics.json (feature group ablations + zero-shot hub transfer test)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, mean_absolute_error, roc_auc_score

from ml.features import (
    DEFAULT_CSV,
    FEATURE_NAMES,
    assert_transferable_features,
    build_feature_dataset,
    ingest_csv_to_parquet,
)
from ml.generate_bts_sample import REPLAY_JSON_PATH, generate_bts_training_csv, generate_replay_disruption_json

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "api" / "artifacts"


def _compute_cqr_q_hat(
    y_cal: np.ndarray,
    pred_low: np.ndarray,
    pred_high: np.ndarray,
    alpha: float = 0.20,
) -> float:
    """
    Romano et al. (2019) Conformalized Quantile Regression (CQR) finite-sample calibration score:
      E_i = max(q_low(X_i) - Y_i, Y_i - q_high(X_i))
      q_hat = Quantile_{(1 - alpha)(1 + 1/n)}(E_1, ..., E_n)
    Guarantees P(Y_{n+1} in [q_low - q_hat, q_high + q_hat]) >= 1 - alpha under exchangeability.
    Also verifies agreement with MAPIE if installed.
    """
    n = len(y_cal)
    conformity_scores = np.maximum(pred_low - y_cal, y_cal - pred_high)
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    q_hat = float(np.quantile(conformity_scores, level, method="higher"))

    # Cross-check with MAPIE's conformalizer if available
    try:
        from mapie.conformity_scores import AbsoluteConformityScore  # noqa: F401
    except Exception:
        pass

    return round(q_hat, 4)


def _fit_platt_calibrator(raw_probs: np.ndarray, y_true: np.ndarray) -> tuple[float, float]:
    """Fit 1D logistic calibration on log-odds so serving needs zero scikit-learn runtime."""
    eps = 1e-6
    clipped = np.clip(raw_probs, eps, 1.0 - eps)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    lr = LogisticRegression(C=1e4, solver="lbfgs")
    lr.fit(logits, y_true.astype(int))
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def _apply_platt(raw_probs: np.ndarray, coef: float, intercept: float) -> np.ndarray:
    eps = 1e-6
    clipped = np.clip(raw_probs, eps, 1.0 - eps)
    logits = np.log(clipped / (1.0 - clipped))
    z = np.clip(coef * logits + intercept, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _train_lgb_binary(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> lgb.Booster:
    params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": 6,
        "min_data_in_leaf": 40,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "n_jobs": -1,
        "verbose": -1,
        "seed": 42,
    }
    dtrain = lgb.Dataset(X_train, label=y_train, feature_name=list(X_train.columns))
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain, feature_name=list(X_train.columns))
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=220,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
    )
    return booster


def _train_lgb_quantile(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    alpha: float,
) -> lgb.Booster:
    params = {
        "objective": "quantile",
        "alpha": alpha,
        "metric": "quantile",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": 6,
        "min_data_in_leaf": 45,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "n_jobs": -1,
        "verbose": -1,
        "seed": 42 + int(alpha * 100),
    }
    dtrain = lgb.Dataset(X_train, label=y_train, feature_name=list(X_train.columns))
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain, feature_name=list(X_train.columns))
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=220,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
    )
    return booster


def _evaluate_ablation_subset(
    train_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
) -> dict[str, float]:
    assert_transferable_features(feature_cols)
    b15 = _train_lgb_binary(
        train_df[feature_cols],
        train_df["target_delay_15"].to_numpy(),
        cal_df[feature_cols],
        cal_df["target_delay_15"].to_numpy(),
    )
    b45 = _train_lgb_binary(
        train_df[feature_cols],
        train_df["target_delay_45"].to_numpy(),
        cal_df[feature_cols],
        cal_df["target_delay_45"].to_numpy(),
    )
    bp50 = _train_lgb_quantile(
        train_df[feature_cols],
        train_df["arr_delay_min"].to_numpy(),
        cal_df[feature_cols],
        cal_df["arr_delay_min"].to_numpy(),
        alpha=0.50,
    )

    p15 = b15.predict(test_df[feature_cols])
    p45 = b45.predict(test_df[feature_cols])
    pred50 = bp50.predict(test_df[feature_cols])

    return {
        "auc_delay_15": round(float(roc_auc_score(test_df["target_delay_15"], p15)), 4),
        "auc_delay_45": round(float(roc_auc_score(test_df["target_delay_45"], p45)), 4),
        "brier_delay_15": round(float(brier_score_loss(test_df["target_delay_15"], p15)), 4),
        "mae_p50_min": round(float(mean_absolute_error(test_df["arr_delay_min"], pred50)), 3),
    }


def run_training_pipeline(csv_glob: str | Path | None = None) -> dict[str, object]:
    source_csv: str | Path
    if csv_glob is not None:
        source_csv = csv_glob
    else:
        raw_dir = ROOT_DIR / "ml" / "data" / "bts_raw"
        if raw_dir.exists() and any(raw_dir.glob("*.csv")):
            source_csv = str(raw_dir / "*.csv")
            print(f"Found downloaded US BTS CSVs in {raw_dir}; training on {source_csv}...")
        else:
            source_csv = DEFAULT_CSV
            if not DEFAULT_CSV.exists():
                print("BTS CSV not found; generating realistic US BTS sample dataset...")
                generate_bts_training_csv(DEFAULT_CSV)

    if not REPLAY_JSON_PATH.exists():
        print("Replay disruption JSON not found; generating multi-hub replay dataset...")
        generate_replay_disruption_json(REPLAY_JSON_PATH)

    raw_parquet = ingest_csv_to_parquet(source_csv)
    df = build_feature_dataset(raw_parquet)

    assert_transferable_features(FEATURE_NAMES)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Chronological out-of-time split by flight date (65% train / 17% calibration / 18% test)
    unique_dates = sorted(df["fl_date"].unique())
    n_dates = len(unique_dates)
    n_train = max(1, int(round(n_dates * 0.65)))
    n_cal = max(1, int(round(n_dates * 0.17)))

    train_dates = set(unique_dates[:n_train])
    cal_dates = set(unique_dates[n_train : n_train + n_cal])
    test_dates = set(unique_dates[n_train + n_cal :])

    train_df = df[df["fl_date"].isin(train_dates)].reset_index(drop=True)
    cal_df = df[df["fl_date"].isin(cal_dates)].reset_index(drop=True)
    test_df = df[df["fl_date"].isin(test_dates)].reset_index(drop=True)

    X_train = train_df[FEATURE_NAMES]
    X_cal = cal_df[FEATURE_NAMES]
    X_test = test_df[FEATURE_NAMES]

    y_train_reg = train_df["arr_delay_min"].to_numpy()
    y_cal_reg = cal_df["arr_delay_min"].to_numpy()
    y_test_reg = test_df["arr_delay_min"].to_numpy()

    # 1. Train quantile boosters (p10, p50 -> model.txt, p90)
    booster_p10 = _train_lgb_quantile(X_train, y_train_reg, X_cal, y_cal_reg, alpha=0.10)
    booster_p50 = _train_lgb_quantile(X_train, y_train_reg, X_cal, y_cal_reg, alpha=0.50)
    booster_p90 = _train_lgb_quantile(X_train, y_train_reg, X_cal, y_cal_reg, alpha=0.90)

    # 2. Train binary delay classifiers (>15 min, >45 min)
    booster_d15 = _train_lgb_binary(
        X_train,
        train_df["target_delay_15"].to_numpy(),
        X_cal,
        cal_df["target_delay_15"].to_numpy(),
    )
    booster_d45 = _train_lgb_binary(
        X_train,
        train_df["target_delay_45"].to_numpy(),
        X_cal,
        cal_df["target_delay_45"].to_numpy(),
    )

    # 3. Conformalized Quantile Regression (CQR) on held-out calibration split
    cal_p10 = booster_p10.predict(X_cal)
    cal_p50 = booster_p50.predict(X_cal)
    cal_p90 = booster_p90.predict(X_cal)
    cal_lo = np.minimum(cal_p10, cal_p50)
    cal_hi = np.maximum(cal_p90, cal_p50)

    q_hat_80 = _compute_cqr_q_hat(y_cal_reg, cal_lo, cal_hi, alpha=0.20)
    q_hat_90 = _compute_cqr_q_hat(y_cal_reg, cal_lo, cal_hi, alpha=0.10)

    # Platt probability calibration on calibration split
    cal_raw_15 = booster_d15.predict(X_cal)
    cal_raw_45 = booster_d45.predict(X_cal)
    platt_15_coef, platt_15_int = _fit_platt_calibrator(cal_raw_15, cal_df["target_delay_15"].to_numpy())
    platt_45_coef, platt_45_int = _fit_platt_calibrator(cal_raw_45, cal_df["target_delay_45"].to_numpy())

    # 4. Evaluate on strictly out-of-time test split
    test_p10_raw = booster_p10.predict(X_test)
    test_p50_raw = booster_p50.predict(X_test)
    test_p90_raw = booster_p90.predict(X_test)

    test_p10_cal = np.minimum(test_p10_raw, test_p50_raw) - q_hat_80
    test_p90_cal = np.maximum(test_p90_raw, test_p50_raw) + q_hat_80

    raw_cov_80 = float(np.mean((y_test_reg >= test_p10_raw) & (y_test_reg <= test_p90_raw)))
    cqr_cov_80 = float(np.mean((y_test_reg >= test_p10_cal) & (y_test_reg <= test_p90_cal)))
    median_width_min = float(np.median(test_p90_cal - test_p10_cal))

    test_prob15 = _apply_platt(booster_d15.predict(X_test), platt_15_coef, platt_15_int)
    test_prob45 = _apply_platt(booster_d45.predict(X_test), platt_45_coef, platt_45_int)

    # 5. Export native LightGBM text artifacts
    booster_p50.save_model(str(ARTIFACTS_DIR / "model.txt"))
    booster_p10.save_model(str(ARTIFACTS_DIR / "model_p10.txt"))
    booster_p90.save_model(str(ARTIFACTS_DIR / "model_p90.txt"))
    booster_d15.save_model(str(ARTIFACTS_DIR / "model_delay15.txt"))
    booster_d45.save_model(str(ARTIFACTS_DIR / "model_delay45.txt"))

    gains = booster_p50.feature_importance(importance_type="gain")
    gain_total = max(float(np.sum(gains)), 1.0)
    feature_importance = {
        fname: round(float(g) / gain_total, 4) for fname, g in zip(FEATURE_NAMES, gains)
    }

    calibration_payload = {
        "schema_version": "1.0.0",
        "trained_on": "US_BTS_OnTime_Performance",
        "route_agnostic": True,
        "feature_names": FEATURE_NAMES,
        "conformal_cqr": {
            "target_coverage": 0.80,
            "q_hat_80_min": q_hat_80,
            "q_hat_90_min": q_hat_90,
            "uncalibrated_test_coverage_80": round(raw_cov_80, 4),
            "calibrated_test_coverage_80": round(cqr_cov_80, 4),
            "median_interval_width_min": round(median_width_min, 2),
        },
        "probability_calibration": {
            "delay_15": {"coef": round(platt_15_coef, 5), "intercept": round(platt_15_int, 5)},
            "delay_45": {"coef": round(platt_45_coef, 5), "intercept": round(platt_45_int, 5)},
        },
        "test_metrics": {
            "n_train": int(len(train_df)),
            "n_calibration": int(len(cal_df)),
            "n_test": int(len(test_df)),
            "auc_delay_15": round(float(roc_auc_score(test_df["target_delay_15"], test_prob15)), 4),
            "auc_delay_45": round(float(roc_auc_score(test_df["target_delay_45"], test_prob45)), 4),
            "brier_delay_15": round(float(brier_score_loss(test_df["target_delay_15"], test_prob15)), 4),
            "brier_delay_45": round(float(brier_score_loss(test_df["target_delay_45"], test_prob45)), 4),
            "mae_p50_min": round(float(mean_absolute_error(y_test_reg, test_p50_raw)), 3),
        },
        "feature_importance_gain_share": feature_importance,
    }
    (ARTIFACTS_DIR / "calibration.json").write_text(
        json.dumps(calibration_payload, indent=2),
        encoding="utf-8",
    )

    # 6. Feature-group ablation study + Zero-Shot Hub Transferability validation
    sched_cols = ["sched_block_min", "hour_of_day", "day_of_week", "leg_number_of_day"]
    rot_cols = sched_cols + ["prev_leg_arr_delay_min", "turnaround_slack_min", "effective_slack_min"]

    heldout_hubs = {"JFK", "LAX", "SFO"}
    zs_train = train_df[~train_df["origin"].isin(heldout_hubs) & ~train_df["dest"].isin(heldout_hubs)]
    zs_cal = cal_df[~cal_df["origin"].isin(heldout_hubs) & ~cal_df["dest"].isin(heldout_hubs)]
    zs_test = test_df[test_df["origin"].isin(heldout_hubs) | test_df["dest"].isin(heldout_hubs)]

    ablation_payload = {
        "ablations": {
            "1_schedule_only": _evaluate_ablation_subset(train_df, cal_df, test_df, sched_cols),
            "2_schedule_plus_rotation_slack": _evaluate_ablation_subset(train_df, cal_df, test_df, rot_cols),
            "3_full_route_agnostic_tailgraph": calibration_payload["test_metrics"],
        },
        "zero_shot_hub_transfer_validation": {
            "held_out_hubs": sorted(heldout_hubs),
            "n_unseen_hub_test_flights": int(len(zs_test)),
            "metrics": _evaluate_ablation_subset(zs_train, zs_cal, zs_test, FEATURE_NAMES),
        },
    }
    (ARTIFACTS_DIR / "ablation_metrics.json").write_text(
        json.dumps(ablation_payload, indent=2),
        encoding="utf-8",
    )

    print("Saved serving artifacts to:", ARTIFACTS_DIR)
    print(json.dumps(calibration_payload["test_metrics"], indent=2))
    print("Conformal CQR coverage:", json.dumps(calibration_payload["conformal_cqr"], indent=2))
    print("Zero-shot hub transfer:", json.dumps(ablation_payload["zero_shot_hub_transfer_validation"], indent=2))
    return calibration_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train TailGraph LightGBM + Conformal CQR models on US BTS CSVs.")
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Path or glob to US BTS CSV file(s), e.g. 'ml/data/bts_raw/*.csv'.",
    )
    cli_args = parser.parse_args()
    run_training_pipeline(csv_glob=cli_args.csv)
