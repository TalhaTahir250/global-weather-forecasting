import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df["hour"]      = df["last_updated"].dt.hour
    df["day"]       = df["last_updated"].dt.day
    df["month"]     = df["last_updated"].dt.month
    df["dayofweek"] = df["last_updated"].dt.dayofweek
    df["dayofyear"] = df["last_updated"].dt.dayofyear
    print(f"[features] Time features added: hour, day, month, dayofweek, dayofyear")
    return df

def add_cyclical_encoding(df: pd.DataFrame) -> pd.DataFrame:
    df["hour_sin"]  = np.sin(2 * np.pi * df["hour"]  / 24)
    df["hour_cos"]  = np.cos(2 * np.pi * df["hour"]  / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    print(f"[features] Cyclical encoding added: hour_sin, hour_cos, month_sin, month_cos")
    return df

def add_anomaly_features(df: pd.DataFrame) -> pd.DataFrame:
    df["PM25_capped"] = df["air_quality_PM2.5"].clip(upper=300)
 
    anomaly_features = [
        "temperature_celsius", "pressure_mb", "humidity",
        "wind_kph", "uv_index", "PM25_capped"
    ]

    scaler_iso = StandardScaler()
    X_scaled   = scaler_iso.fit_transform(df[anomaly_features])

    iso = IsolationForest(n_estimators=200, contamination=0.01, random_state=42)
    df["anomaly"]       = iso.fit_predict(X_scaled)   # -1 = anomaly, 1 = normal
    df["anomaly_score"] = iso.decision_function(X_scaled)

    anomaly_count = (df["anomaly"] == -1).sum()
    print(f"[features] Anomaly detection done: {anomaly_count:,} anomalies flagged ({anomaly_count/len(df)*100:.1f}%)")
    return df

def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
       
       df = df.sort_values(["location_name", "last_updated"]).reset_index(drop=True)
       df["temp_lag_1"] = df.groupby("location_name")["temperature_celsius"].shift(1)
       df["temp_lag_3"] = df.groupby("location_name")["temperature_celsius"].shift(3)
       df["temp_lag_6"] = df.groupby("location_name")["temperature_celsius"].shift(6)

       print(f"[features] Lag features added: temp_lag_1, temp_lag_3, temp_lag_6")
   
       return df

def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
      
      df["temp_rolling_mean_6"] = (
        df.groupby("location_name")["temperature_celsius"]
        .transform(lambda x: x.shift(1).rolling(6).mean())
    )
      
      df["temp_rolling_std_6"] = (
        df.groupby("location_name")["temperature_celsius"]
        .transform(lambda x: x.shift(1).rolling(6).std())
    )
      print(f"[features] Rolling features added: temp_rolling_mean_6, temp_rolling_std_6")
      return df


def run_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    print(f"\n[features] Starting feature engineering on {df.shape[0]:,} rows...")
 
    df = add_time_features(df)
    df = add_cyclical_encoding(df)
    df = add_anomaly_features(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)

    before = len(df)
    df = df.dropna().reset_index(drop=True)
    dropped = before - len(df)

    print(f"[features] Rows dropped (NaN from lags/rolling): {dropped:,}")
    print(f"[features] Final shape: {df.shape}")
    return df

# ── Quick test
if __name__ == "__main__":
    import sys
    sys.path.append(str(__import__("pathlib").Path(__file__).resolve().parent.parent))
 
    from data.load_data import load_raw_data
    from data.preprocess import preprocess
 
    df_raw   = load_raw_data()
    df_clean = preprocess(df_raw)
    df_feat  = run_feature_engineering(df_clean)
 
    print("\nNew columns added:")
    new_cols = ["hour", "day", "month", "dayofweek", "dayofyear",
                "hour_sin", "hour_cos", "month_sin", "month_cos",
                "anomaly", "anomaly_score", "PM25_capped",
                "temp_lag_1", "temp_lag_3", "temp_lag_6",
                "temp_rolling_mean_6", "temp_rolling_std_6"]
    print(df_feat[new_cols].head(5))

