"""
04_predictive_modeling.py

Predicts CO(GT) one hour ahead using the engineered feature set.

Models compared (note: this environment has no internet access, so
xgboost/lightgbm/catboost could not be installed - HistGradientBoosting
and GradientBoosting from scikit-learn are used as strong substitutes;
they use the same core algorithm family - gradient-boosted trees):
    - Linear Regression
    - Random Forest
    - Gradient Boosting (sklearn)
    - Hist Gradient Boosting (sklearn's fast, XGBoost-like implementation)

Evaluation: RMSE, MAE, R^2 on a chronological (non-shuffled) train/test split,
since shuffling a time series would leak future information into training.

Usage:
    python 04_predictive_modeling.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

FEATURED_PATH = Path("air_quality_features.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)
PLOT_DIR = Path("model_plots")
PLOT_DIR.mkdir(exist_ok=True)

TARGET = "CO_target_next_hour"
DROP_COLS = ["timestamp", TARGET]

TEST_FRACTION = 0.2


def load_data():
    df = pd.read_csv(FEATURED_PATH, parse_dates=["timestamp"])
    X = df.drop(columns=DROP_COLS)
    y = df[TARGET]
    timestamps = df["timestamp"]
    return X, y, timestamps


def chronological_split(X, y, timestamps, test_fraction=TEST_FRACTION):
    split_idx = int(len(X) * (1 - test_fraction))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    ts_test = timestamps.iloc[split_idx:]
    return X_train, X_test, y_train, y_test, ts_test


def evaluate(name, y_test, y_pred):
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    return {"model": name, "RMSE": rmse, "MAE": mae, "R2": r2}


def main():
    X, y, timestamps = load_data()
    X_train, X_test, y_train, y_test, ts_test = chronological_split(X, y, timestamps)
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(max_iter=300, max_depth=6, learning_rate=0.05, random_state=42),
    }

    results = []
    predictions = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        predictions[name] = y_pred
        result = evaluate(name, y_test, y_pred)
        results.append(result)
        print(f"{name:25s} RMSE={result['RMSE']:.4f}  MAE={result['MAE']:.4f}  R2={result['R2']:.4f}")
        joblib.dump(model, MODEL_DIR / f"{name.replace(' ', '_').lower()}.joblib")

    results_df = pd.DataFrame(results).sort_values("RMSE")
    results_df.to_csv("model_comparison_results.csv", index=False)
    print(f"\nBest model by RMSE: {results_df.iloc[0]['model']}")

    # Plot: model comparison bar chart
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, metric in zip(axes, ["RMSE", "MAE", "R2"]):
        ordered = results_df.sort_values(metric, ascending=(metric != "R2"))
        ax.barh(ordered["model"], ordered[metric], color="steelblue")
        ax.set_title(metric)
    fig.suptitle("Model Comparison - Predicting CO(GT) One Hour Ahead", fontsize=14)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot: best model's predictions vs actual over the test period
    best_name = results_df.iloc[0]["model"]
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(ts_test.values, y_test.values, label="Actual", color="black", linewidth=1)
    ax.plot(ts_test.values, predictions[best_name], label=f"Predicted ({best_name})", color="crimson", linewidth=1, alpha=0.8)
    ax.set_title(f"Actual vs Predicted CO(GT), 1 Hour Ahead - {best_name}")
    ax.set_xlabel("Time")
    ax.set_ylabel("CO(GT)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "actual_vs_predicted.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Save test set + predictions for the dashboard step
    test_output = pd.DataFrame({"timestamp": ts_test.values, "actual": y_test.values})
    for name, preds in predictions.items():
        test_output[f"pred_{name.replace(' ', '_').lower()}"] = preds
    test_output.to_csv("test_predictions.csv", index=False)

    print(f"\nSaved model comparison plots to {PLOT_DIR.resolve()}")
    print("Saved model_comparison_results.csv and test_predictions.csv")


if __name__ == "__main__":
    main()
