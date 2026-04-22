import pandas as pd

# ── Columns we drop and exactly WHY each one goes ─────────────────
COLS_TO_DROP = [
    # Fahrenheit duplicates — celsius columns already exist
    # keeping both would confuse the model (two columns, same info)
    "temperature_fahrenheit",
    "feels_like_fahrenheit",
 
    # Imperial unit duplicates — we keep metric only
    "wind_mph",        # same as wind_kph
    "pressure_in",     # same as pressure_mb
    "precip_in",       # same as precip_mm
    "visibility_miles",# same as visibility_km
    "gust_mph",        # same as gust_kph
 
    # Epoch is just last_updated as a number — we already have the datetime
    "last_updated_epoch",
 
    # Timezone string — redundant once we have the datetime parsed
    "timezone",
 
    # Wind direction as text e.g. "NNW" — not useful for regression
    # wind_degree (numeric) already captures this information
    "wind_direction",
 
    # Moon and sun columns — no predictive value for temperature
    # and they are stored as strings like "04:50 AM" (not numeric)
    "moon_phase",
    "sunrise",
    "sunset",
    "moonrise",
    "moonset",
]

def preprocess(df: pd.DataFrame) ->pd.DataFrame:
    
    print(f"[preprocess] Input shape : {df.shape}")
    # ── Step 1: Drop redundant columns
    # Only drop columns that actually exist in the DataFrame.
    # This protects against crashes if the CSV ever changes slightly.
    cols_present = [c for c in COLS_TO_DROP  if c in df.columns ]
    df = df.drop(columns=cols_present)
    print(f"[preprocess] After dropping columns : {df.shape}")


    # ── Step 2: Drop duplicate rows

    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    print(f"[preprocess] Duplicate rows removed : {removed}")

    # ── Step 3: Sort by time
    # Critical for correct lag + rolling features in the next step.
    df = df.sort_values("last_updated").reset_index(drop = True)

    print(f"[preprocess] Output shape : {df.shape}")
    print(f"[preprocess] Columns kept : {df.columns.tolist()}")

    return df


if __name__ == "__main__":
    from load_data import load_raw_data
 
    df_raw   = load_raw_data()
    df_clean = preprocess(df_raw)
    print("\nSample after cleaning:")
    print(df_clean.head(3))


    