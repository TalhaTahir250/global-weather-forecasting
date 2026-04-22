#
# PURPOSE: Study long-term climate patterns across regions.
# Answers: How does temperature vary by season and region?
# Are there warming or cooling trends over time?

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


ROOT    = Path(__file__).resolve().parent.parent.parent
REPORTS = ROOT / "reports"

REGION_MAP = {
    "Asia":          ["Afghanistan","Bangladesh","Cambodia","China",
                      "India","Indonesia","Iran","Iraq","Japan",
                      "Malaysia","Myanmar","Pakistan","Philippines",
                      "Saudi Arabia","South Korea","Thailand",
                      "Turkey","Vietnam","Kuwait","Oman","Qatar",
                      "United Arab Emirates","Djibouti"],
    "Europe":        ["Albania","Andorra","Austria","Belarus","Belgium",
                      "Denmark","Estonia","Finland","France","Germany",
                      "Iceland","Italy","Latvia","Liechtenstein",
                      "Lithuania","Netherlands","Norway","Poland",
                      "Portugal","Russia","Spain","Sweden",
                      "Switzerland","Ukraine","United Kingdom"],
    "Africa":        ["Algeria","Angola","Egypt","Ethiopia","Ghana",
                      "Kenya","Morocco","Nigeria","South Africa"],
    "North America": ["Canada","Mexico","United States",
                      "United States of America"],
    "South America": ["Argentina","Brazil","Chile","Colombia","Peru"],
    "Oceania":       ["Australia"],
}


def add_region(df: pd.DataFrame) -> pd.DataFrame:
    """Map each country to its continent/region."""
    country_to_region = {}
    for region, countries in REGION_MAP.items():
        for c in countries:
            country_to_region[c] = region

    
    df = df.copy()
    df["region"] = df["country"].map(country_to_region).fillna("Other")
    return df

def plot_seasonal_patterns(df: pd.DataFrame) -> None:
    """
    Show how average temperature changes by month for each region.
    This reveals the classic Northern/Southern hemisphere seasonality.
    """
    df = add_region(df)
    df["month"] = df["last_updated"].dt.month

    seasonal = (df.groupby(["region", "month"])["temperature_celsius"]
                .mean()
                .reset_index())
    regions = [r for r in REGION_MAP.keys() if r in seasonal["region"].unique()]
    colors  = ["#E24B4A","#378ADD","#1D9E75","#EF9F27","#7F77DD","#D4537E"]

    plt.figure(figsize=(12, 6))
    for i, region in enumerate(regions):
        data = seasonal[seasonal["region"] == region]
        plt.plot(data["month"], data["temperature_celsius"],
                 marker="o", label=region,
                 color=colors[i % len(colors)], linewidth=2)
        
        plt.xticks(range(1, 13),
               ["Jan","Feb","Mar","Apr","May","Jun",
                "Jul","Aug","Sep","Oct","Nov","Dec"])
    plt.xlabel("Month")
    plt.ylabel("Average Temperature (°C)")
    plt.title("Seasonal Temperature Patterns by Region")
    plt.legend(bbox_to_anchor=(1.05, 1))
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    out = REPORTS / "climate_seasonal.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[climate] Seasonal chart saved: {out}")



def plot_temperature_distribution_by_region(df: pd.DataFrame) -> None:
    """
    Box plot showing temperature spread per region.
    Reveals not just average but variability — how extreme
    do temperatures get in each region?
    """

    df   = add_region(df)
    order= ["Asia","Africa","South America","Oceania","Europe","North America"]
    data = [df[df["region"] == r]["temperature_celsius"].dropna().values
            for r in order if r in df["region"].unique()]
    labels = [r for r in order if r in df["region"].unique()]

    plt.figure(figsize=(12, 6))
    bp = plt.boxplot(data, labels=labels, patch_artist=True,
                     medianprops=dict(color="white", linewidth=2))
    
    colors = ["#E24B4A","#EF9F27","#1D9E75","#378ADD","#7F77DD","#D4537E"]

    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    plt.ylabel("Temperature (°C)")
    plt.title("Temperature Distribution by Region")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    out = REPORTS / "climate_distribution.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[climate] Distribution chart saved: {out}")


def plot_trend_over_time(df: pd.DataFrame) -> None:
    """
    Show global average temperature trend over the dataset period.
    Uses a 7-day rolling average to smooth noise.
    """
    daily = (df.groupby(df["last_updated"].dt.date)["temperature_celsius"]
             .mean()
             .reset_index())
    daily.columns = ["date", "avg_temp"]
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.sort_values("date")
    daily["rolling_7"] = daily["avg_temp"].rolling(7, min_periods=1).mean()

    plt.figure(figsize=(14, 5))
    plt.plot(daily["date"], daily["avg_temp"],
             alpha=0.3, color="#378ADD", linewidth=0.8, label="Daily avg")
    plt.plot(daily["date"], daily["rolling_7"],
             color="#E24B4A", linewidth=2, label="7-day rolling avg")
    plt.xlabel("Date")
    plt.ylabel("Global Avg Temperature (°C)")
    plt.title("Global Temperature Trend Over Dataset Period")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    out = REPORTS / "climate_trend.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[climate] Trend chart saved: {out}")


def run_climate_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Main entry point."""
    print("\n[climate] Starting climate analysis...")
    plot_seasonal_patterns(df)
    plot_temperature_distribution_by_region(df)
    plot_trend_over_time(df)
    df = add_region(df)
    print("[climate] Done.")
    return df


if __name__ == "__main__":
    import sys
    sys.path.append(str(ROOT / "src"))
    from data.load_data import load_raw_data
    from data.preprocess import preprocess
    df = preprocess(load_raw_data())
    run_climate_analysis(df)

    
