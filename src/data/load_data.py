import pandas as pd
from pathlib import Path

def load_raw_data(path: str = None)-> pd.DataFrame:
    if path is None:
        path = Path(__file__).resolve().parent.parent.parent/"data"/"global_weather_repository.csv"

    df = pd.read_csv(path , parse_dates=["last_updated"])
    print(f"[load_data] Loaded: {df.shape[0]:,} rows, {df.shape[1]} columns")
    print(f"[load_data] Date range: {df['last_updated'].min()} → {df['last_updated'].max()}")
    print(f"[load_data] Countries : {df['country'].nunique()}")


    return df


if __name__ == "__main__":
    df = load_raw_data()
    print(df.head(3))