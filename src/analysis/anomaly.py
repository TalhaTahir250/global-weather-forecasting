import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

ROOT    = Path(__file__).resolve().parent.parent.parent
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

ANOMALY_FEATURES = [
    "temperature_celsius", "pressure_mb", "humidity",
    "wind_kph", "uv_index", "air_quality_PM2.5"
]

def detect_anomalies(df: pd.DataFrame,
                     contamination: float = 0.01) -> pd.DataFrame:
    
    """
    Fit Isolation Forest and add anomaly columns to df.

    contamination=0.01 means we expect ~1% of rows to be anomalies.
    This is a reasonable assumption for global weather data where
    extreme events are rare.

    Adds two columns:
      anomaly       : -1 = anomaly, 1 = normal
      anomaly_score : lower score = more anomalous
    """
    df = df.copy()
    df["PM25_capped"] = df["air_quality_PM2.5"].clip(upper=300)

    features = ANOMALY_FEATURES.copy()
    features[features.index("air_quality_PM2.5")] = "PM25_capped"

    scaler  = StandardScaler()
    X       = scaler.fit_transform(df[features].fillna(0))

    iso     = IsolationForest(
        n_estimators  = 200,
        contamination = contamination,
        random_state  = 42,
        n_jobs        = -1,
    )

    df["anomaly"]       = iso.fit_predict(X)
    df["anomaly_score"] = iso.decision_function(X)

    n_anomalies = (df["anomaly"] == -1).sum()
    pct         = n_anomalies / len(df) * 100
    print(f"[anomaly] Flagged {n_anomalies:,} anomalies ({pct:.1f}%)")

    return df


def plot_anomalies(df: pd.DataFrame) -> None:

    sample   = df.sample(min(5000, len(df)), random_state=42)
    normal   = sample[sample["anomaly"] ==  1]
    anomalous= sample[sample["anomaly"] == -1]


    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Scatter — temperature vs humidity
    axes[0].scatter(normal["humidity"],    normal["temperature_celsius"],
                    alpha=0.3, s=5, color="#378ADD", label="Normal")
    axes[0].scatter(anomalous["humidity"], anomalous["temperature_celsius"],
                    alpha=0.8, s=20, color="#E24B4A", label="Anomaly")
    axes[0].set_xlabel("Humidity (%)")
    axes[0].set_ylabel("Temperature (°C)")
    axes[0].set_title("Anomaly Detection — Temperature vs Humidity")
    axes[0].legend()

    # Anomaly score distribution
    axes[1].hist(df["anomaly_score"], bins=60, color="#378ADD",
                 edgecolor="white")
    axes[1].axvline(x=0, color="#E24B4A", linestyle="--",
                    label="Decision boundary")
    axes[1].set_xlabel("Anomaly Score")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Anomaly Score Distribution")
    axes[1].legend()

    plt.tight_layout()
    out = REPORTS / "anomaly_detection.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[anomaly] Chart saved: {out}")


def summarize_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """
    Show top anomalous records with location and conditions.
    Useful for report — identifies real extreme weather events.
    """
    top = (df[df["anomaly"] == -1]
           .sort_values("anomaly_score")
           .head(10)[["country", "location_name",
                       "last_updated", "temperature_celsius",
                       "humidity", "pressure_mb",
                       "air_quality_PM2.5", "anomaly_score"]]
           .reset_index(drop=True))
    
    print("\n[anomaly] Top 10 most anomalous records:")
    print(top.to_string(index=False))
    return top

def run_anomaly_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Main entry point — detect, plot, summarize."""
    print("\n[anomaly] Starting anomaly detection...")
    df = detect_anomalies(df)
    plot_anomalies(df)
    summarize_anomalies(df)
    return df

if __name__ == "__main__":
    import sys
    sys.path.append(str(ROOT / "src"))
    from data.load_data import load_raw_data
    from data.preprocess import preprocess
    df = preprocess(load_raw_data())
    run_anomaly_analysis(df)


