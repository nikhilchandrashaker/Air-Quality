# Urban Air Quality Intelligence System

End-to-end ML pipeline forecasting urban air pollution and explaining its
drivers, built on the UCI Air Quality dataset (Italian city, hourly sensor
readings, March 2004 – April 2005).

## Environment note

This was built in an offline sandbox with no internet access for package
installation. `xgboost`, `lightgbm`, `catboost`, `shap`, and `umap-learn`
could not be installed. Substitutions used instead (all scikit-learn, all
run locally):

| Requested | Used instead | Why it's a fair substitute |
|---|---|---|
| XGBoost / LightGBM / CatBoost | Gradient Boosting, Hist Gradient Boosting | Same core algorithm family (boosted decision trees) |
| SHAP | Permutation importance + built-in feature importance + Partial Dependence Plots | Same explainability questions answered, model-agnostic |
| UMAP | PCA | Standard, fully-local dimensionality reduction for visualization |
| Streamlit / Dash | Self-contained HTML + Plotly.js (via CDN) | No server needed — open the file directly in any browser |

If you run this in an environment with internet access, swapping in the
real libraries is a drop-in change (same `.fit()` / `.predict()` API for
the models; SHAP would replace the permutation importance step).

## Pipeline

Run scripts in order from this directory:

```
python 01_data_cleaning.py          # -> air_quality_clean.csv
python 02_eda.py                    # -> eda_plots/
python 03_feature_engineering.py    # -> air_quality_features.csv
python 04_predictive_modeling.py    # -> models/, model_plots/, model_comparison_results.csv, test_predictions.csv
python 05_explainability.py         # -> explainability_plots/
python 06_clustering.py             # -> clustering_plots/, clustered_data.csv
python 07_anomaly_detection.py      # -> anomaly_plots/, anomaly_flagged_data.csv
python 08a_prepare_dashboard_data.py  # -> dashboard_data.json (already baked into 08_dashboard.html)
```

Then open **`08_dashboard.html`** directly in a browser — no server required.

## Key findings

- **Best 1-hour-ahead CO forecast**: Hist Gradient Boosting, RMSE=0.59, R²=0.82
- **Most correlated with ozone proxy**: the CO sensor (PT08.S1), r≈0.90
- **Worst hours**: 18:00–20:00 (evening rush), secondary peak at 8–9 AM
- **Weekends are cleaner**: CO drops from 2.28 (weekday avg) to 1.75 mg/m³
- **Strongest predictor of next-hour CO**: current CO level, then hour of day — well ahead of temperature or humidity
- **21 consensus anomalies** (flagged by both Isolation Forest and LOF), concentrated around evening-rush events in Nov–Dec 2004

## Directory structure

```
01-08 scripts            - the pipeline, run in order
08_dashboard.html         - the interactive dashboard (open this)
air_quality_clean.csv     - cleaned dataset
air_quality_features.csv  - feature-engineered dataset used for modeling
eda_plots/                - exploratory data analysis charts
model_plots/               - model comparison + prediction charts
explainability_plots/     - feature importance + partial dependence
clustering_plots/         - PCA cluster visualizations
anomaly_plots/            - anomaly timeline
models/                   - saved trained models (.joblib)
model_comparison_results.csv, test_predictions.csv, clustered_data.csv,
anomaly_flagged_data.csv  - intermediate results, also feed the dashboard
```
