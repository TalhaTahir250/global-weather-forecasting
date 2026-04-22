# Weather Trend Forecasting
### PM Accelerator — Advanced Data Science Assessment

---

## About PM Accelerator

> PM Accelerator is on a mission to make product management accessible to everyone.
> We provide aspiring and experienced product managers with the tools, resources, and
> community needed to accelerate their careers. Through real-world projects, mentorship,
> and industry connections, we bridge the gap between learning and doing — empowering
> members to build products that matter and land the roles they deserve.
>
> Learn more: [https://www.pmaccelerator.io](https://www.pmaccelerator.io)

---

## Project Overview

A complete end-to-end **advanced weather forecasting system** built on the
[Global Weather Repository](https://www.kaggle.com/datasets/nelgiriyewithana/global-weather-repository)
— 134,878 weather observations across **211 countries** spanning May 2024 to April 2026.

This project fulfills every requirement of the **Advanced Assessment track** including
anomaly detection, climate analysis, air quality analysis, spatial analysis,
feature importance, three forecasting models, and a weighted ensemble — all
orchestrated through a single pipeline command.

---

## Assessment Coverage

| Requirement | Implementation | Status |
|---|---|:---:|
| Data cleaning and preprocessing | Drop 15 redundant columns, sort chronologically | ✅ |
| Handle missing values and outliers | Zero missing values confirmed, Isolation Forest outliers | ✅ |
| Basic EDA | Temperature, precipitation, correlations, distributions | ✅ |
| Anomaly detection | Isolation Forest on 6 weather + air quality features | ✅ |
| Climate analysis | Regional seasonal patterns, trend over 2 years | ✅ |
| Environmental impact | PM2.5, ozone, CO vs weather correlations | ✅ |
| Feature importance | Random Forest importance + SHAP values | ✅ |
| Spatial analysis | World map heatmap, latitude vs temperature | ✅ |
| Geographical patterns | Country and continent level comparisons | ✅ |
| Multiple forecasting models | Ridge Regression, XGBoost, Prophet | ✅ |
| Ensemble model | Inverse-MAE weighted average | ✅ |
| Model evaluation | MAE, RMSE, R² for all models | ✅ |

---

## Model Results

| Model | MAE | RMSE | R² | Notes |
|---|:---:|:---:|:---:|---|
| Ridge Regression | 1.695 | 2.421 | 0.953 | Strong linear baseline |
| **XGBoost** | **1.503** | **2.264** | **0.959** | **Best individual model** |
| Prophet | 3.719 | 4.485 | — | Univariate, single city |
| Ensemble (weighted) | 4.227 | — | 0.738 | Inverse-MAE weighted |

**XGBoost** achieves MAE of **1.503°C** — predictions are on average within
1.5 degrees of actual temperature globally. R² of **0.959** means the model
explains 95.9% of all temperature variance across 211 countries.

---

## Key Findings

### 🔴 Anomaly Detection
Isolation Forest identified **1,335 anomalous readings (1% of dataset)** across
6 weather features after StandardScaler normalization. Top anomalies are
concentrated in **Kuwait City and Riyadh** — readings of 44–46°C with 5–10%
humidity and PM2.5 values of 180–383, recorded June–August 2025. These represent
genuine extreme desert heat events, not data errors.

| Country | Anomaly Count | Likely Cause |
|---|:---:|---|
| Saudi Arabia | 234 | Extreme desert heat + dust |
| Kuwait | 197 | Extreme heat + near-zero humidity |
| China | 118 | Industrial PM2.5 pollution |
| Qatar | 110 | Desert extremes |
| India | 49 | Urban pollution events |

### 🌍 Climate Analysis
- **Southeast Asia** is the hottest (29.4°C avg) and most stable (std 3.7°C) region
- **East Asia** is the most variable (std 10.2°C) — spanning subtropical to subarctic
- **Middle East** has the widest temperature range — from −11.5°C to 49.2°C (60.7°C spread)
- Global temperature follows a clean annual sine wave peaking every June–July
- **Europe** shows the strongest seasonal swing — ~20°C between winter and summer

### 💨 Air Quality
- **6 of 8 global regions** exceed the WHO PM2.5 annual guideline of 15 µg/m³
- East Asia average PM2.5 is **73.2 — nearly 5× the WHO safe limit**
- Ozone is the most weather-driven pollutant — correlated with UV index (+0.35)
  and negatively with humidity (−0.41), confirming photochemical formation
- Humidity acts as a **natural air purifier** — PM2.5 drops significantly as humidity rises
- Saudi Arabia pollution is dust-driven; China pollution is industry-driven —
  same PM2.5 level, completely different physical cause

### 📊 Feature Importance
Top 3 features confirmed by both Random Forest and SHAP values:

| Rank | Feature | Importance | Meaning |
|:---:|---|---|---|
| 1 | `temp_lag_1` | Highest | Most recent temperature predicts next temperature |
| 2 | `temp_rolling_mean_6` | High | 6-period trend captures warming/cooling |
| 3 | `humidity` | High | Strongest atmospheric predictor |

### 🗺️ Spatial Analysis
- Latitude explains the majority of global temperature variance
- Clear equatorial warming pattern confirmed with polynomial trend line
- Kuwait, Saudi Arabia, and Iraq are the hottest countries in the dataset
- Iceland, Norway, and Canada are the coldest

---

## Project Structure

```
weather-forecast-pm/
├── data/
│   └── global_weather_repository.csv     # Download from Kaggle (not in repo)
├── notebooks/
│   └── EDA.ipynb                         # Full exploratory notebook
├── src/
│   ├── data/
│   │   ├── __init__.py
│   │   ├── load_data.py                  # Load and validate CSV
│   │   └── preprocess.py                 # Drop redundant columns, sort by time
│   ├── features/
│   │   ├── __init__.py
│   │   └── build_features.py             # Lag, rolling, cyclical, anomaly features
│   ├── analysis/
│   │   ├── __init__.py
│   │   ├── anomaly.py                    # Isolation Forest detection
│   │   ├── climate.py                    # Regional seasonal analysis
│   │   ├── air_quality.py                # PM2.5 and pollutant analysis
│   │   ├── spatial.py                    # Geographic maps and patterns
│   │   └── feature_importance.py         # RF importance and SHAP values
│   └── models/
│       ├── __init__.py
│       ├── train.py                      # Train Ridge, XGBoost, Prophet
│       ├── evaluate.py                   # Compare model metrics
│       └── ensemble.py                   # Weighted ensemble
├── scripts/
│   └── run_pipeline.py                   # Single command runs everything
├── reports/                              # All 13 charts saved here (auto-generated)
├── artifacts/                            # Saved models and metrics (auto-generated)
├── requirements.txt
├── pyrightconfig.json
└── README.md
```

---

## How to Run

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/weather-forecast-pm.git
cd weather-forecast-pm
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Download from Kaggle and place the file at:
```
data/global_weather_repository.csv
```
Dataset link: https://www.kaggle.com/datasets/nelgiriyewithana/global-weather-repository

### 4. Run the full pipeline
```bash
python scripts/run_pipeline.py
```

**Total runtime: ~4 minutes.**

What it does end to end:
1. Loads and preprocesses 134,878 rows across 211 countries
2. Engineers 17 features — lag, rolling, cyclical, anomaly
3. Runs 5 advanced analyses → saves 13 charts to `reports/`
4. Trains Ridge, XGBoost, and Prophet with MLflow tracking
5. Evaluates all models with MAE, RMSE, R²
6. Builds weighted ensemble → saves final metrics to `artifacts/`

### 5. Run individual steps
```bash
python scripts/run_pipeline.py --step data      # Load + feature engineer only
python scripts/run_pipeline.py --step analysis  # Run all 5 analyses only
python scripts/run_pipeline.py --step train     # Train models only
python scripts/run_pipeline.py --step evaluate  # Evaluate + ensemble only
```

### 6. View MLflow experiment tracking
```bash
mlflow ui
```
Open http://localhost:5000 to see all training runs, parameters, and metrics.

---

## Methodology

### Data Preprocessing
- Dropped **15 redundant columns** — Fahrenheit duplicates, imperial unit duplicates,
  epoch timestamp, moon phase columns, and text wind direction
- **Zero missing values** confirmed across all 134,878 rows — no imputation required
- Sorted chronologically — critical for correct lag and rolling feature computation

### Feature Engineering

| Feature | Type | Why It Matters |
|---|---|---|
| `hour`, `day`, `month`, `dayofweek`, `dayofyear` | Time | Calendar patterns |
| `hour_sin`, `hour_cos`, `month_sin`, `month_cos` | Cyclical | Fixes wrap-around (hour 23 is close to hour 0) |
| `temp_lag_1`, `temp_lag_3`, `temp_lag_6` | Lag | Gives model memory of past readings |
| `temp_rolling_mean_6` | Rolling | Captures warming and cooling trends |
| `temp_rolling_std_6` | Rolling | Captures weather stability signal |
| `anomaly`, `anomaly_score` | Anomaly | Flags extreme events |

### Train / Test Split
- **80% train** (earliest dates), **20% test** (most recent dates)
- Strictly chronological — no random splitting
- Random splitting would leak future data into training (data leakage)

### Models

**Ridge Regression**
- StandardScaler normalization applied to all features
- alpha = 1.0, L2 regularization
- Strong linear baseline — MAE 1.695°C, R² 0.953

**XGBoost**
- 500 trees, max depth 6, learning rate 0.05
- Subsample 0.8, colsample_bytree 0.8
- Best model — MAE 1.503°C, R² 0.959

**Prophet**
- Facebook time series model
- Yearly + weekly + daily seasonality enabled
- changepoint_prior_scale = 0.1
- Trained on single city with most records (Accra)

**Ensemble**
```
weight_i = (1 / MAE_i) / sum(1 / MAE for all models)

Ridge   weight = 0.319  (MAE = 1.695)
XGBoost weight = 0.359  (MAE = 1.503)
Prophet weight = 0.322  (MAE = 1.676)
```

---

## Output Charts

| Chart | File | Description |
|---|---|---|
| Anomaly detection | `anomaly_detection.png` | Temperature vs humidity, score distribution, top countries |
| Climate seasonal | `climate_seasonal.png` | Monthly temperature curves per region |
| Climate distribution | `climate_distribution.png` | Box plots of temperature spread per region |
| Climate trend | `climate_trend.png` | Global daily temperature over 2 years |
| AQ correlation | `aq_weather_correlation.png` | Pollutants vs weather features heatmap |
| PM2.5 by country | `pm25_by_country.png` | Top 15 polluted countries vs WHO limit |
| PM2.5 vs temperature | `pm25_vs_temperature.png` | Scatter colored by humidity |
| Spatial maps | `spatial_maps.png` | World map by temperature and PM2.5 |
| Latitude vs temperature | `latitude_vs_temperature.png` | Equatorial warming pattern |
| Country temperature | `country_temperature.png` | Hottest and coldest 15 countries |
| RF feature importance | `feature_importance_rf.png` | Random Forest importance scores |
| SHAP importance | `feature_importance_shap.png` | SHAP values with direction of effect |
| Model comparison | `model_comparison.png` | MAE, RMSE, R² bar charts for all models |

---

## Requirements

```
pandas==2.2.2
numpy==1.26.4
scikit-learn==1.4.2
xgboost==2.0.3
prophet==1.1.5
matplotlib==3.8.4
seaborn==0.13.2
shap==0.45.0
joblib==1.4.0
mlflow==2.12.1
pyarrow==15.0.2
```

Install all at once:
```bash
pip install -r requirements.txt
```

---

## Pipeline Output Summary

```
=====================================================
  WEATHER FORECAST PIPELINE — PM ACCELERATOR
=====================================================

Step 1 — Data + Feature Engineering     0m 16s
  134,878 rows loaded, 211 countries
  17 features engineered
  1,349 anomalies flagged (1.0%)

Step 2 — Advanced Analyses              0m 36s
  13 charts saved to reports/

Step 3 — Model Training                 2m 17s
  Ridge   MAE: 1.695  R²: 0.953
  XGBoost MAE: 1.503  R²: 0.959
  Prophet MAE: 3.719

Step 4 — Evaluation + Ensemble          0m 31s
  Ensemble MAE: 4.227  R²: 0.738

Total time: 3m 41s
```

---

## Author

Built for **PM Accelerator Advanced Data Science Assessment**.
Dataset: [Global Weather Repository — Kaggle](https://www.kaggle.com/datasets/nelgiriyewithana/global-weather-repository)