# src/models/ensemble.py
#
# PURPOSE: Combine Ridge, XGBoost and Prophet predictions into
# one ensemble prediction using weighted averaging.
#
# WHY ENSEMBLE:
# Each model has different strengths.
# Ridge is stable and handles linear patterns well.
# XGBoost captures complex non-linear feature interactions.
# Prophet captures seasonal time patterns.
# No single model is best at everything. Combining them
# weighted by their accuracy gives better predictions than
# any individual model alone.
#
# WHY WEIGHTED AVERAGE (not simple average):
# XGBoost has MAE 1.27, Ridge has MAE 1.62, Prophet has MAE 2.98.
# A simple average would give Prophet equal say as XGBoost —
# wrong, since Prophet is much less accurate on this dataset.
# Weighting by inverse MAE gives more influence to better models.
# Weight formula: w = (1/MAE) / sum(1/MAE for all models)

import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor

ROOT      = Path(__file__).resolve().parent.parent.parent
ARTIFACTS = ROOT / "artifacts"

FEATURE_COLS = [
    "humidity", "pressure_mb", "wind_kph", "precip_mm",
    "uv_index", "cloud", "latitude",
    "hour_sin", "hour_cos", "month_sin", "month_cos",
    "temp_lag_1", "temp_lag_3", "temp_rolling_mean_6",
    "temp_rolling_std_6", "air_quality_PM2.5", "air_quality_Ozone"
]
TARGET = "temperature_celsius"


def compute_weights(metrics: dict) -> dict:
    """
    Compute ensemble weights from saved model metrics.
    
    Formula: weight_i = (1/MAE_i) / sum(1/MAE for all models)
    
    Example with your actual results:
      Ridge MAE   = 1.622 → inverse = 0.616
      XGBoost MAE = 1.271 → inverse = 0.787
      Prophet MAE = 2.984 → inverse = 0.335
      
      Sum of inverses = 1.738
      
      Ridge weight   = 0.616 / 1.738 = 0.354
      XGBoost weight = 0.787 / 1.738 = 0.453
      Prophet weight = 0.335 / 1.738 = 0.193
      
      Total = 1.000 ✓
    """
    inv_maes = {m: 1.0 / metrics[m]["mae"] for m in metrics}
    total    = sum(inv_maes.values())
    weights  = {m: round(inv_maes[m] / total, 4) for m in inv_maes}

    print("[ensemble] Weights computed:")
    for m, w in weights.items():
        print(f"  {m:<10}: {w:.4f}  (MAE={metrics[m]['mae']:.3f})")

    # Save weights for inference.py to load
    with open(ARTIFACTS / "ensemble_weights.json", "w") as f:
        json.dump(weights, f, indent=2)

    return weights


def predict_ensemble(X_features: pd.DataFrame,
                     ds_series:   pd.Series,
                     weights:     dict) -> np.ndarray:
    """
    Generate ensemble prediction for a batch of rows.
    
    Args:
        X_features : DataFrame with FEATURE_COLS columns
        ds_series  : datetime Series for Prophet (same length)
        weights    : dict of model name → weight
    
    Returns:
        numpy array of ensemble predictions
    """
    ridge   = joblib.load(ARTIFACTS / "ridge_model.pkl")
    scaler  = joblib.load(ARTIFACTS / "scaler.pkl")
    xgb     = XGBRegressor()
    xgb.load_model(str(ARTIFACTS / "xgb_model.json"))
    prophet = joblib.load(ARTIFACTS / "prophet_model.pkl")

    # Ridge prediction — scaled input
    ridge_preds   = ridge.predict(scaler.transform(X_features))

    # XGBoost prediction — raw input
    xgb_preds     = xgb.predict(X_features)

    # Prophet prediction — date only
    future        = pd.DataFrame({'ds': ds_series})
    prophet_preds = prophet.predict(future)['yhat'].values

    # Weighted combination
    ensemble = (
        weights.get("ridge",   0.354) * ridge_preds   +
        weights.get("xgboost", 0.453) * xgb_preds     +
        weights.get("prophet", 0.193) * prophet_preds
    )

    return ensemble


def evaluate_ensemble():
    """
    Run ensemble on test set and compare against individual models.
    Saves final metric summary.
    """
    # Load metrics to compute weights
    with open(ARTIFACTS / "model_metrics.json") as f:
        metrics = json.load(f)

    weights = compute_weights(metrics)

    # Load test data
    path      = ROOT / "data" / "featured_data.parquet"
    df        = pd.read_parquet(path).sort_values("last_updated")
    split_idx = int(len(df) * 0.8)
    test      = df.iloc[split_idx:]

    X_test  = test[FEATURE_COLS]
    y_test  = test[TARGET]
    ds_test = test["last_updated"]

    ensemble_preds = predict_ensemble(X_test, ds_test, weights)

    mae = mean_absolute_error(y_test, ensemble_preds)
    r2  = r2_score(y_test, ensemble_preds)

    print(f"\n[ensemble] Ensemble — MAE: {mae:.3f}  R²: {r2:.3f}")

    # Save final results
    metrics["ensemble"] = {"mae": round(mae, 4), "r2": round(r2, 4)}
    with open(ARTIFACTS / "model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("[ensemble] Updated model_metrics.json with ensemble results")
    return {"mae": mae, "r2": r2, "weights": weights}


if __name__ == "__main__":
    evaluate_ensemble()