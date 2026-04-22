import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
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

def load_artifacts():
    required = ["ridge_model.pkl", "scaler.pkl",
                "xgb_model.json", "prophet_model.pkl"]
    for f in required:
        if not (ARTIFACTS / f).exists():
            raise FileNotFoundError(
                f"Missing: {f} — run train.py first"
            )

    ridge   = joblib.load(ARTIFACTS / "ridge_model.pkl")
    scaler  = joblib.load(ARTIFACTS / "scaler.pkl")

    xgb     = XGBRegressor()
    xgb.load_model(str(ARTIFACTS / "xgb_model.json"))

    prophet = joblib.load(ARTIFACTS / "prophet_model.pkl")

    print("[evaluate] All artifacts loaded successfully")
    return ridge, scaler, xgb, prophet

def get_test_data():
    """
    Load featured data and return the last 20% as test set.
    Same split logic as train.py — must match exactly.
    """
    path = ROOT / "data" / "featured_data.parquet"
    df   = pd.read_parquet(path).sort_values("last_updated")
    split_idx = int(len(df) * 0.8)
    test = df.iloc[split_idx:]
    return test


def evaluate_all():
    """
    Evaluate all three models and print comparison table.
    Saves a bar chart comparing MAE across models.
    """
    ridge, scaler, xgb, prophet = load_artifacts()
    test = get_test_data()

    X_test = test[FEATURE_COLS]
    y_test = test[TARGET]

    results = {}

    # Ridge — needs scaled input
    X_scaled     = scaler.transform(X_test)
    ridge_preds  = ridge.predict(X_scaled)
    results["Ridge"] = {
        "mae":  mean_absolute_error(y_test, ridge_preds),
        "rmse": np.sqrt(mean_squared_error(y_test, ridge_preds)),
        "r2":   r2_score(y_test, ridge_preds),
    }

    # XGBoost — no scaling needed
    xgb_preds = xgb.predict(X_test)
    results["XGBoost"] = {
        "mae":  mean_absolute_error(y_test, xgb_preds),
        "rmse": np.sqrt(mean_squared_error(y_test, xgb_preds)),
        "r2":   r2_score(y_test, xgb_preds),
    }

    # Prophet — univariate, predict on test dates only
    city_counts = test['location_name'].value_counts()
    best_city   = city_counts.index[0]
    city_test   = test[test['location_name'] == best_city].copy()
    future      = city_test[['last_updated']].rename(
                    columns={'last_updated': 'ds'})
    forecast    = prophet.predict(future)
    p_preds     = forecast['yhat'].values
    p_actual    = city_test[TARGET].values
    results["Prophet"] = {
        "mae":  mean_absolute_error(p_actual, p_preds),
        "rmse": np.sqrt(mean_squared_error(p_actual, p_preds)),
        "r2":   r2_score(p_actual, p_preds),
    }

    # Print comparison table
    print("\n" + "="*50)
    print(f"{'Model':<12} {'MAE':>8} {'RMSE':>8} {'R²':>8}")
    print("-"*50)
    for name, m in results.items():
        print(f"{name:<12} {m['mae']:>8.3f} {m['rmse']:>8.3f} {m['r2']:>8.3f}")
    print("="*50)

    # Save comparison chart
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    models    = list(results.keys())
    colors    = ['#378ADD', '#E24B4A', '#1D9E75']


    for i, metric in enumerate(['mae', 'rmse', 'r2']):
        values = [results[m][metric] for m in models]
        axes[i].bar(models, values, color=colors)
        axes[i].set_title(metric.upper())
        axes[i].set_ylabel(metric.upper())
        for j, v in enumerate(values):
            axes[i].text(j, v + 0.01, f"{v:.3f}",
                        ha='center', fontsize=10)
            
    plt.suptitle('Model Comparison — Weather Temperature Forecast',
                 fontsize=14)
    plt.tight_layout()
    out = ROOT / "reports" / "model_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"[evaluate] Chart saved: {out}")

    return results

if __name__ == "__main__":
    evaluate_all()
    