# src/analysis/spatial.py
#
# PURPOSE: Analyze and visualize geographical patterns in weather.
# Answers: Where are the hottest/coldest places? Does latitude
# predict temperature? How does PM2.5 vary geographically?
#
# WHY SPATIAL ANALYSIS MATTERS:
# Weather is inherently geographic. A model that ignores location
# misses the most obvious signal — latitude alone explains
# ~60% of global temperature variance.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT    = Path(__file__).resolve().parent.parent.parent
REPORTS = ROOT / "reports"


def plot_temperature_world_map(df: pd.DataFrame) -> None:
    """
    Scatter plot of all locations colored by average temperature.
    Uses latitude/longitude directly — no external map library
    needed, works everywhere.
    """
    location_avg = (df.groupby(["location_name", "latitude", "longitude"])
                    .agg(avg_temp=("temperature_celsius", "mean"),
                         avg_pm25=("air_quality_PM2.5", "mean"))
                    .reset_index())

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # Temperature map
    sc1 = axes[0].scatter(
        location_avg["longitude"],
        location_avg["latitude"],
        c=location_avg["avg_temp"],
        cmap="RdYlBu_r", s=30, alpha=0.8
    )
    plt.colorbar(sc1, ax=axes[0], label="Avg Temp (°C)")
    axes[0].set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")
    axes[0].set_title("Average Temperature by Location")
    axes[0].grid(alpha=0.2)
    axes[0].axhline(y=0, color="gray",
                    linestyle="--", alpha=0.5, linewidth=0.8)

    # PM2.5 map
    sc2 = axes[1].scatter(
        location_avg["longitude"],
        location_avg["latitude"],
        c=location_avg["avg_pm25"].clip(0, 100),
        cmap="YlOrRd", s=30, alpha=0.8
    )
    plt.colorbar(sc2, ax=axes[1], label="Avg PM2.5")
    axes[1].set_xlabel("Longitude")
    axes[1].set_ylabel("Latitude")
    axes[1].set_title("Average PM2.5 by Location")
    axes[1].grid(alpha=0.2)
    axes[1].axhline(y=0, color="gray",
                    linestyle="--", alpha=0.5, linewidth=0.8)

    plt.tight_layout()
    out = REPORTS / "spatial_maps.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[spatial] Maps saved: {out}")


def plot_latitude_vs_temperature(df: pd.DataFrame) -> None:
    """
    Show the relationship between latitude and temperature.

    WHY this is important:
    Latitude is the most fundamental geographic climate driver.
    Locations near the equator (latitude ~0) are hot.
    Locations near the poles (latitude ±90) are cold.
    Finding this relationship in the data confirms our features
    are capturing real physical signals.
    """
    loc_avg = (df.groupby(["location_name", "latitude"])
               .agg(avg_temp=("temperature_celsius", "mean"))
               .reset_index())

    plt.figure(figsize=(10, 6))
    plt.scatter(loc_avg["latitude"], loc_avg["avg_temp"],
                alpha=0.5, s=20, color="#378ADD")

    # Trend line
    z  = np.polyfit(loc_avg["latitude"], loc_avg["avg_temp"], 2)
    p  = np.poly1d(z)
    xs = np.linspace(loc_avg["latitude"].min(),
                     loc_avg["latitude"].max(), 200)
    plt.plot(xs, p(xs), color="#E24B4A",
             linewidth=2.5, label="Polynomial trend")

    plt.xlabel("Latitude (°)")
    plt.ylabel("Average Temperature (°C)")
    plt.title("Latitude vs Average Temperature\n"
              "(confirms equatorial warming pattern)")
    plt.axvline(x=0, color="gray", linestyle="--",
                alpha=0.5, label="Equator")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    out = REPORTS / "latitude_vs_temperature.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[spatial] Latitude chart saved: {out}")


def plot_country_comparison(df: pd.DataFrame, top_n: int = 15) -> None:
    """
    Bar charts comparing hottest and coldest countries.
    """
    country_avg = (df.groupby("country")["temperature_celsius"]
                   .mean()
                   .sort_values(ascending=False)
                   .reset_index())

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    hot  = country_avg.head(top_n)
    cold = country_avg.tail(top_n).sort_values("temperature_celsius")

    axes[0].barh(hot["country"], hot["temperature_celsius"],
                 color="#E24B4A")
    axes[0].set_title(f"Top {top_n} Hottest Countries")
    axes[0].set_xlabel("Avg Temperature (°C)")
    axes[0].invert_yaxis()

    axes[1].barh(cold["country"], cold["temperature_celsius"],
                 color="#378ADD")
    axes[1].set_title(f"Top {top_n} Coldest Countries")
    axes[1].set_xlabel("Avg Temperature (°C)")
    axes[1].invert_yaxis()

    plt.tight_layout()
    out = REPORTS / "country_temperature.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[spatial] Country comparison saved: {out}")


def run_spatial_analysis(df: pd.DataFrame) -> None:
    """Main entry point."""
    print("\n[spatial] Starting spatial analysis...")
    plot_temperature_world_map(df)
    plot_latitude_vs_temperature(df)
    plot_country_comparison(df)
    print("[spatial] Done.")


if __name__ == "__main__":
    import sys
    sys.path.append(str(ROOT / "src"))
    from data.load_data import load_raw_data
    from data.preprocess import preprocess
    df = preprocess(load_raw_data())
    run_spatial_analysis(df)

    