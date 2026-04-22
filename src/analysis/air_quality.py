# src/analysis/air_quality.py
#
# PURPOSE: Analyze air quality parameters and their relationship
# with weather conditions.
# Answers: Does high temperature worsen air quality?
# Which countries have the worst PM2.5? How does humidity
# affect pollutant concentration?
#
# WHY THIS MATTERS:
# Assessment asks for "air quality and its correlation with
# various weather parameters" — this file covers that exactly.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

ROOT    = Path(__file__).resolve().parent.parent.parent
REPORTS = ROOT / "reports"

AQ_COLS = [
    "air_quality_Carbon_Monoxide",
    "air_quality_Ozone",
    "air_quality_Nitrogen_dioxide",
    "air_quality_Sulphur_dioxide",
    "air_quality_PM2.5",
    "air_quality_PM10",
]

WEATHER_COLS = [
    "temperature_celsius", "humidity",
    "wind_kph", "pressure_mb", "uv_index",
]


def plot_aq_weather_correlation(df: pd.DataFrame) -> None:
    """
    Heatmap showing correlation between air quality
    parameters and weather conditions.

    WHY this is useful:
    High correlation between wind speed and PM2.5 would suggest
    wind disperses pollutants. High correlation between
    temperature and ozone would confirm ozone forms faster in heat.
    These are known physical relationships — finding them in
    the data validates our analysis.
    """
    cols  = AQ_COLS + WEATHER_COLS
    avail = [c for c in cols if c in df.columns]
    corr  = df[avail].corr()

    aq_rows     = [c for c in AQ_COLS     if c in avail]
    weather_cols= [c for c in WEATHER_COLS if c in avail]
    sub_corr    = corr.loc[aq_rows, weather_cols]

    short_names = {
        "air_quality_Carbon_Monoxide":  "CO",
        "air_quality_Ozone":            "Ozone",
        "air_quality_Nitrogen_dioxide": "NO2",
        "air_quality_Sulphur_dioxide":  "SO2",
        "air_quality_PM2.5":            "PM2.5",
        "air_quality_PM10":             "PM10",
    }
    sub_corr.index = [short_names.get(i, i) for i in sub_corr.index]

    plt.figure(figsize=(10, 6))
    sns.heatmap(sub_corr, annot=True, fmt=".2f",
                cmap="RdYlGn", center=0,
                linewidths=0.5, vmin=-1, vmax=1)
    plt.title("Air Quality vs Weather Correlation")
    plt.tight_layout()
    out = REPORTS / "aq_weather_correlation.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[air_quality] Correlation chart saved: {out}")


def plot_pm25_by_country(df: pd.DataFrame, top_n: int = 15) -> None:
    """
    Bar chart of top N countries by average PM2.5.
    PM2.5 is the most health-relevant air quality metric —
    fine particles that penetrate deep into lungs.
    """
    country_pm = (df.groupby("country")["air_quality_PM2.5"]
                  .mean()
                  .sort_values(ascending=False)
                  .head(top_n)
                  .reset_index())

    plt.figure(figsize=(12, 6))
    bars = plt.barh(country_pm["country"],
                    country_pm["air_quality_PM2.5"],
                    color="#E24B4A")
    plt.xlabel("Average PM2.5")
    plt.title(f"Top {top_n} Countries by Average PM2.5")
    plt.gca().invert_yaxis()

    # WHO safe limit line
    plt.axvline(x=15, color="#378ADD", linestyle="--",
                linewidth=1.5, label="WHO safe limit (15)")
    plt.legend()
    plt.tight_layout()
    out = REPORTS / "pm25_by_country.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[air_quality] PM2.5 chart saved: {out}")


def plot_pm25_vs_temperature(df: pd.DataFrame) -> None:
    """
    Scatter plot showing relationship between temperature
    and PM2.5 concentration.
    Expected finding: higher temperatures correlate with
    higher ozone but may correlate negatively with PM2.5
    (rain washes particles out in warm humid climates).
    """
    sample = df.sample(min(8000, len(df)), random_state=42)
    sample = sample[sample["air_quality_PM2.5"] < 200]

    plt.figure(figsize=(10, 6))
    sc = plt.scatter(
        sample["temperature_celsius"],
        sample["air_quality_PM2.5"],
        c=sample["humidity"], cmap="YlOrRd_r",
        alpha=0.4, s=8
    )
    plt.colorbar(sc, label="Humidity (%)")
    plt.xlabel("Temperature (°C)")
    plt.ylabel("PM2.5")
    plt.title("PM2.5 vs Temperature (colored by Humidity)")

    # Add trend line
    z   = np.polyfit(sample["temperature_celsius"],
                     sample["air_quality_PM2.5"], 1)
    p   = np.poly1d(z)
    xs  = np.linspace(sample["temperature_celsius"].min(),
                      sample["temperature_celsius"].max(), 100)
    plt.plot(xs, p(xs), color="#E24B4A",
             linewidth=2, label="Trend")
    plt.legend()
    plt.tight_layout()
    out = REPORTS / "pm25_vs_temperature.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[air_quality] PM2.5 vs temperature chart saved: {out}")


def run_air_quality_analysis(df: pd.DataFrame) -> None:
    """Main entry point."""
    print("\n[air_quality] Starting air quality analysis...")
    plot_aq_weather_correlation(df)
    plot_pm25_by_country(df)
    plot_pm25_vs_temperature(df)
    print("[air_quality] Done.")


if __name__ == "__main__":
    import sys
    sys.path.append(str(ROOT / "src"))
    from data.load_data import load_raw_data
    from data.preprocess import preprocess
    df = preprocess(load_raw_data())
    run_air_quality_analysis(df)

