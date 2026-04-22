# scripts/run_pipeline.py
#
# PURPOSE: Single entry point that runs the entire project end to end.
# Execute this one file and the full pipeline runs automatically:
#
#   1. Load raw data
#   2. Preprocess (drop redundant columns, sort by time)
#   3. Feature engineering (time, cyclical, lag, rolling, anomaly)
#   4. Save featured data to parquet (so models load it fast)
#   5. Run all 5 advanced analyses (anomaly, climate, air quality,
#      spatial, feature importance)
#   6. Train 3 models (Ridge, XGBoost, Prophet)
#   7. Evaluate all models and compare metrics
#   8. Build ensemble and evaluate
#
# HOW TO RUN:
#   cd weather-forecast-pm
#   python scripts/run_pipeline.py
#
# HOW TO RUN ONE STEP ONLY:
#   python scripts/run_pipeline.py --step train
#   python scripts/run_pipeline.py --step analysis
#   python scripts/run_pipeline.py --step evaluate

import sys
import time
import argparse
from pathlib import Path

# ── Make src/ importable from scripts/ ─────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "src"))

# ── Imports ─────────────────────────────────────────────────────────────
from data.load_data                  import load_raw_data
from data.preprocess                 import preprocess
from features.build_features         import run_feature_engineering
from analysis.anomaly                import run_anomaly_analysis
from analysis.climate                import run_climate_analysis
from analysis.air_quality            import run_air_quality_analysis
from analysis.spatial                import run_spatial_analysis
from analysis.feature_importance     import run_feature_importance
from models.train                    import train_all
from models.evaluate                 import evaluate_all
from models.ensemble                 import evaluate_ensemble


# ── Helpers ─────────────────────────────────────────────────────────────
def banner(title: str) -> None:
    print("\n" + "=" * 55)
    print(f"  {title}")
    print("=" * 55)


def elapsed(start: float) -> str:
    secs = int(time.time() - start)
    return f"{secs // 60}m {secs % 60}s"


# ── Step functions ───────────────────────────────────────────────────────
def step_data() -> object:
    """Load → preprocess → feature engineer → save parquet."""
    banner("STEP 1 — DATA + FEATURE ENGINEERING")
    t = time.time()

    df = load_raw_data()
    df = preprocess(df)
    df = run_feature_engineering(df)

    # Save featured data so train.py can load it directly
    parquet_path = ROOT / "data" / "featured_data.parquet"
    df.to_parquet(parquet_path, index=False)
    print(f"[pipeline] Featured data saved: {parquet_path}")
    print(f"[pipeline] Step 1 done in {elapsed(t)}")
    return df


def step_analysis(df) -> None:
    """Run all 5 advanced analyses."""
    banner("STEP 2 — ADVANCED ANALYSES")
    t = time.time()

    run_anomaly_analysis(df)
    df = run_climate_analysis(df)
    run_air_quality_analysis(df)
    run_spatial_analysis(df)
    run_feature_importance(df)

    print(f"[pipeline] Step 2 done in {elapsed(t)}")
    print(f"[pipeline] All charts saved to: {ROOT / 'reports'}")


def step_train() -> tuple:
    """Train Ridge, XGBoost, Prophet."""
    banner("STEP 3 — MODEL TRAINING")
    t = time.time()

    results = train_all()

    print(f"[pipeline] Step 3 done in {elapsed(t)}")
    print(f"[pipeline] Models saved to: {ROOT / 'artifacts'}")
    return results


def step_evaluate() -> None:
    """Evaluate all models + ensemble."""
    banner("STEP 4 — MODEL EVALUATION + ENSEMBLE")
    t = time.time()

    individual_results = evaluate_all()
    ensemble_results   = evaluate_ensemble()

    banner("FINAL RESULTS SUMMARY")
    print(f"{'Model':<12} {'MAE':>8} {'R²':>8}")
    print("-" * 30)
    for name, m in individual_results.items():
        print(f"{name:<12} {m['mae']:>8.3f} {m['r2']:>8.3f}")
    print(f"{'Ensemble':<12} "
          f"{ensemble_results['mae']:>8.3f} "
          f"{ensemble_results['r2']:>8.3f}")
    print("-" * 30)
    print(f"\n[pipeline] Step 4 done in {elapsed(t)}")


# ── Full pipeline ────────────────────────────────────────────────────────
def run_full_pipeline() -> None:
    total_start = time.time()
    banner("WEATHER FORECAST PIPELINE — PM ACCELERATOR")
    print(f"  Project root : {ROOT}")
    print(f"  Reports      : {ROOT / 'reports'}")
    print(f"  Artifacts    : {ROOT / 'artifacts'}")

    # Ensure output folders exist
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "artifacts").mkdir(exist_ok=True)

    df = step_data()
    step_analysis(df)
    step_train()
    step_evaluate()

    banner("PIPELINE COMPLETE")
    print(f"  Total time : {elapsed(total_start)}")
    print(f"  Reports    : {ROOT / 'reports'}")
    print(f"  Artifacts  : {ROOT / 'artifacts'}")
    print(f"\n  Files produced:")
    print(f"    reports/anomaly_detection.png")
    print(f"    reports/climate_seasonal.png")
    print(f"    reports/climate_distribution.png")
    print(f"    reports/climate_trend.png")
    print(f"    reports/aq_weather_correlation.png")
    print(f"    reports/pm25_by_country.png")
    print(f"    reports/pm25_vs_temperature.png")
    print(f"    reports/spatial_maps.png")
    print(f"    reports/latitude_vs_temperature.png")
    print(f"    reports/country_temperature.png")
    print(f"    reports/feature_importance_rf.png")
    print(f"    reports/feature_importance_shap.png")
    print(f"    reports/model_comparison.png")
    print(f"    artifacts/ridge_model.pkl")
    print(f"    artifacts/xgb_model.json")
    print(f"    artifacts/prophet_model.pkl")
    print(f"    artifacts/scaler.pkl")
    print(f"    artifacts/model_metrics.json")
    print(f"    artifacts/ensemble_weights.json")


# ── CLI entry point ──────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Weather Forecast Pipeline — PM Accelerator"
    )
    parser.add_argument(
        "--step",
        choices=["all", "data", "analysis", "train", "evaluate"],
        default="all",
        help="Which step to run (default: all)"
    )
    args = parser.parse_args()

    if args.step == "all":
        run_full_pipeline()

    elif args.step == "data":
        step_data()

    elif args.step == "analysis":
        banner("LOADING DATA FOR ANALYSIS ONLY")
        import pandas as pd
        path = ROOT / "data" / "featured_data.parquet"
        if not path.exists():
            print("[pipeline] featured_data.parquet not found — running data step first")
            df = step_data()
        else:
            df = pd.read_parquet(path)
            print(f"[pipeline] Loaded existing data: {df.shape}")
        step_analysis(df)

    elif args.step == "train":
        step_train()

    elif args.step == "evaluate":
        step_evaluate()