import json
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor
from prophet import Prophet
import mlflow
import mlflow.sklearn
import mlflow.xgboost


ROOT      = Path(__file__).resolve().parent.parent.parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

# ── Feature columns
# These are the exact columns the model receives at inference time.
# If you change these here, change them in inference.py too.

FEATURE_COLS = [
    "humidity", "pressure_mb", "wind_kph", "precip_mm",
    "uv_index", "cloud", "latitude",
    "hour_sin", "hour_cos", "month_sin", "month_cos",
    "temp_lag_1", "temp_lag_3", "temp_rolling_mean_6",
    "temp_rolling_std_6", "air_quality_PM2.5", "air_quality_Ozone"
]
TARGET = "temperature_celsius"

def load_featured_data() -> pd.DataFrame:
    path = ROOT / "data" / "featured_data.parquet"
    if not path.exists():
        print("[train] featured_data.parquet not found — rebuilding...")
        import sys
        sys.path.append(str(ROOT / "src"))
        from data.load_data import load_raw_data
        from data.preprocess import preprocess
        from features.build_features import run_feature_engineering

        df = load_raw_data()
        df = preprocess(df)
        df = run_feature_engineering(df)
        df.to_parquet(path, index=False)

        print(f"[train] Saved featured_data.parquet: {df.shape}")

    else:
        df = pd.read_parquet(path)
        print(f"[train] Loaded featured_data.parquet: {df.shape}")
    return df

def split_data(df: pd.DataFrame):
    """
    Time-based train/test split — 80% train, 20% test.
    
    WHY NOT random split:
    This is time series data. A random split would let the model
    train on future data and test on past data — that is cheating.
    We always split chronologically: earlier data trains,
    later data tests.
    """
    df = df.sort_values("last_updated").reset_index(drop=True)
    split_idx = int(len(df) * 0.8)
    train = df.iloc[:split_idx]
    test  = df.iloc[split_idx:]

    X_train = train[FEATURE_COLS]
    y_train = train[TARGET]
    X_test  = test[FEATURE_COLS]
    y_test  = test[TARGET]

    print(f"[train] Train size: {len(X_train):,} rows")
    print(f"[train] Test size : {len(X_test):,} rows")

    return X_train, X_test, y_train, y_test


def train_ridge(X_train, y_train, X_test, y_test) -> dict:
    
    with mlflow.start_run(run_name="Ridge"):
        # Scale features — fit on train only, transform both
        scaler  = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled  = scaler.transform(X_test)

        model = Ridge(alpha=1.0)
        model.fit(X_train_scaled, y_train)

        preds = model.predict(X_test_scaled)
        mae   = mean_absolute_error(y_test, preds)
        r2    = r2_score(y_test, preds)

        mlflow.log_param("alpha", 1.0)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)
        mlflow.sklearn.log_model(model, "ridge_model")

        # Save artifacts
        joblib.dump(model,  ARTIFACTS / "ridge_model.pkl")
        joblib.dump(scaler, ARTIFACTS / "scaler.pkl")

        print(f"[train] Ridge  — MAE: {mae:.3f}  R²: {r2:.3f}")

    return {"model": model, "scaler": scaler, "mae": mae, "r2": r2}

def train_xgboost(X_train, y_train, X_test, y_test) -> dict:
    
    with mlflow.start_run(run_name="XGBoost"):
        model = XGBRegressor(
            n_estimators  = 500,
            learning_rate = 0.05,
            max_depth     = 6,
            subsample     = 0.8,
            colsample_bytree = 0.8,
            random_state  = 42,
            n_jobs        = -1,
            verbosity     = 0,
        )
        model.fit(
            X_train, y_train,
            eval_set              = [(X_test, y_test)],
            verbose               = False,
        )
        preds = model.predict(X_test)
        mae   = mean_absolute_error(y_test, preds)
        r2    = r2_score(y_test, preds)

        mlflow.log_params(model.get_params())
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)
        mlflow.xgboost.log_model(model, "xgb_model")

        model.save_model(str(ARTIFACTS / "xgb_model.json"))
        print(f"[train] XGBoost — MAE: {mae:.3f}  R²: {r2:.3f}")


    return {"model": model, "mae": mae, "r2": r2}

def train_prophet(df: pd.DataFrame) -> dict:
    
    with mlflow.start_run(run_name="Prophet"):

        # Filter to single city with most records
        city_counts = df['location_name'].value_counts()
        best_city   = city_counts.index[0]
        city_df     = df[df['location_name'] == best_city].copy()

        # Prophet requires exactly two columns: ds (date) and y (target)
        prophet_df  = city_df[['last_updated', TARGET]].rename(
            columns={'last_updated': 'ds', TARGET: 'y'}
        )

        split_idx   = int(len(prophet_df) * 0.8)
        train_p     = prophet_df.iloc[:split_idx]
        test_p      = prophet_df.iloc[split_idx:]

        model = Prophet(
            yearly_seasonality  = True,
            weekly_seasonality  = True,
            daily_seasonality   = True,
            changepoint_prior_scale = 0.1,
        )

        model.fit(train_p)

        forecast    = model.predict(test_p[['ds']])
        preds       = forecast['yhat'].values
        mae         = mean_absolute_error(test_p['y'].values, preds)
        r2          = r2_score(test_p['y'].values, preds)

        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2",  r2)
        mlflow.log_param("city", best_city)

        joblib.dump(model, ARTIFACTS / "prophet_model.pkl")

        print(f"[train] Prophet — MAE: {mae:.3f}  R²: {r2:.3f}  city: {best_city}")

    return {"model": model, "mae": mae, "r2": r2, "city": best_city}

def save_metrics(ridge_results, xgb_results, prophet_results):
    """
    Save all model metrics to a JSON file.
    
    WHY save metrics separately:
    The API can serve its own accuracy numbers to callers.
    The report can load exact numbers without re-running models.
    MLflow also logs them but JSON is simpler to read in code.
    """
    metrics = {
        "ridge":   {"mae": round(ridge_results["mae"], 4),
                    "r2":  round(ridge_results["r2"],  4)},
        "xgboost": {"mae": round(xgb_results["mae"],   4),
                    "r2":  round(xgb_results["r2"],    4)},
        "prophet": {"mae": round(prophet_results["mae"], 4),
                    "r2":  round(prophet_results["r2"],  4),
                    "city": prophet_results["city"]},
    }
    path = ARTIFACTS / "model_metrics.json"
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[train] Metrics saved to {path}")
    print(json.dumps(metrics, indent=2))
    return metrics
              

def train_all():
    """
    Main entry point — runs the full training pipeline.
    Called by run_pipeline.py and also runnable directly.
    """
    print("\n" + "="*50)
    print("  WEATHER FORECAST — TRAINING PIPELINE")
    print("="*50)

    mlflow.set_experiment("weather-forecast")

    # Step 1 — Load data
    df = load_featured_data()

    # Step 2 — Split
    X_train, X_test, y_train, y_test = split_data(df)

    # Step 3 — Train all three models
    ridge_results   = train_ridge(X_train, y_train, X_test, y_test)
    xgb_results     = train_xgboost(X_train, y_train, X_test, y_test)
    prophet_results = train_prophet(df)

    # Step 4 — Save metrics
    metrics = save_metrics(ridge_results, xgb_results, prophet_results)

    print("\n" + "="*50)
    print("  TRAINING COMPLETE")
    print("="*50)

    return ridge_results, xgb_results, prophet_results, metrics


if __name__ == "__main__":
    train_all()
    