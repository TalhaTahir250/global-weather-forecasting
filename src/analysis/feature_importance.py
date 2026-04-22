# src/analysis/feature_importance.py
#
# PURPOSE: Identify which features matter most for predicting
# temperature using two complementary methods.
#
# METHOD 1 — Random Forest feature importance:
# Measures how much each feature reduces prediction error
# across all decision trees. Fast, gives a global ranking.
#
# METHOD 2 — SHAP values:
# SHAP (SHapley Additive exPlanations) shows not just which
# features matter but HOW they affect predictions.
# A positive SHAP value means the feature pushed the prediction
# higher. A negative value means it pushed it lower.
# This is more interpretable than raw importance scores.
#
# WHY BOTH:
# RF importance tells you WHAT matters.
# SHAP tells you WHY and HOW much for each prediction.

import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

ROOT      = Path(__file__).resolve().parent.parent.parent
REPORTS   = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts"

FEATURE_COLS = [
    "humidity", "pressure_mb", "wind_kph", "precip_mm",
    "uv_index", "cloud", "latitude",
    "hour_sin", "hour_cos", "month_sin", "month_cos",
    "temp_lag_1", "temp_lag_3", "temp_rolling_mean_6",
    "temp_rolling_std_6", "air_quality_PM2.5", "air_quality_Ozone"
]
TARGET = "temperature_celsius"


def plot_rf_importance(df: pd.DataFrame) -> None:
    """
    Train a lightweight Random Forest on a sample and
    plot feature importances as a horizontal bar chart.

    We use a sample of 10,000 rows for speed — enough to
    get reliable importance scores without waiting 10 minutes.
    """
    sample  = df[FEATURE_COLS + [TARGET]].dropna().sample(
        min(10000, len(df)), random_state=42
    )
    X = sample[FEATURE_COLS]
    y = sample[TARGET]

    rf = RandomForestRegressor(
        n_estimators=100, random_state=42,
        n_jobs=-1, max_depth=8
    )
    rf.fit(X, y)

    imp_df = pd.DataFrame({
        "feature":    FEATURE_COLS,
        "importance": rf.feature_importances_,
    }).sort_values("importance", ascending=True)

    plt.figure(figsize=(10, 7))
    colors = ["#E24B4A" if v > imp_df["importance"].median()
              else "#378ADD" for v in imp_df["importance"]]
    plt.barh(imp_df["feature"], imp_df["importance"], color=colors)
    plt.xlabel("Importance Score")
    plt.title("Random Forest Feature Importance\n(red = above median)")
    plt.tight_layout()
    out = REPORTS / "feature_importance_rf.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[feature_importance] RF chart saved: {out}")
    print(f"[feature_importance] Top 3 features: "
          f"{imp_df.tail(3)['feature'].tolist()}")


def plot_shap_importance(df: pd.DataFrame) -> None:
    """
    Use SHAP to explain XGBoost predictions.
    Creates a summary plot showing direction of feature effects.

    Reading the SHAP plot:
    - Each dot is one prediction
    - X position = SHAP value (how much it changed prediction)
    - Color = feature value (red=high, blue=low)
    - Width = how often this effect occurs

    Example interpretation:
    If temp_lag_1 dots are red on the right side, it means:
    high recent temperature → pushes prediction higher
    (makes intuitive sense — yesterday hot → today probably hot)
    """
    try:
        import shap
    except ImportError:
        print("[feature_importance] shap not installed — "
              "run: pip install shap")
        return

    sample = df[FEATURE_COLS + [TARGET]].dropna().sample(
        min(3000, len(df)), random_state=42
    )
    X = sample[FEATURE_COLS]
    y = sample[TARGET]

    xgb = XGBRegressor(
        n_estimators=200, learning_rate=0.1,
        max_depth=5, random_state=42,
        verbosity=0, n_jobs=-1
    )
    xgb.fit(X, y)

    explainer   = shap.TreeExplainer(xgb)
    shap_values = explainer.shap_values(X)

    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_values, X,
                      feature_names=FEATURE_COLS,
                      show=False, plot_size=(10, 7))
    plt.title("SHAP Feature Importance — XGBoost")
    plt.tight_layout()
    out = REPORTS / "feature_importance_shap.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[feature_importance] SHAP chart saved: {out}")


def run_feature_importance(df: pd.DataFrame) -> None:
    """Main entry point."""
    print("\n[feature_importance] Starting feature importance analysis...")
    plot_rf_importance(df)
    plot_shap_importance(df)
    print("[feature_importance] Done.")


if __name__ == "__main__":
    import sys
    sys.path.append(str(ROOT / "src"))
    from data.load_data import load_raw_data
    from data.preprocess import preprocess
    from features.build_features import run_feature_engineering
    df = run_feature_engineering(preprocess(load_raw_data()))
    run_feature_importance(df)