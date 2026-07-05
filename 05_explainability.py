"""
05_explainability.py

Explains the best-performing model (Hist Gradient Boosting) from step 4.

Note: SHAP could not be installed (no internet access in this environment).
As a substitute, this script uses three complementary, fully-local methods
that answer the same questions SHAP would:
    - Built-in feature importance (impurity-based, from a Random Forest
      trained for interpretability alongside the HGB model)
    - Permutation importance (model-agnostic, works for any model -
      measures how much performance drops when a feature is shuffled)
    - Partial Dependence Plots (shows how the prediction changes as a
      single feature varies, holding others at their observed distribution)

Usage:
    python 05_explainability.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance, PartialDependenceDisplay

FEATURED_PATH = Path("air_quality_features.csv")
MODEL_PATH = Path("models/hist_gradient_boosting.joblib")
PLOT_DIR = Path("explainability_plots")
PLOT_DIR.mkdir(exist_ok=True)

TARGET = "CO_target_next_hour"
DROP_COLS = ["timestamp", TARGET]
TEST_FRACTION = 0.2


def load_data():
    df = pd.read_csv(FEATURED_PATH, parse_dates=["timestamp"])
    X = df.drop(columns=DROP_COLS)
    y = df[TARGET]
    split_idx = int(len(X) * (1 - TEST_FRACTION))
    return X.iloc[:split_idx], X.iloc[split_idx:], y.iloc[:split_idx], y.iloc[split_idx:]


def plot_builtin_importance(X_train, y_train):
    # Random Forest gives a directly interpretable impurity-based importance
    rf = RandomForestRegressor(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)

    importances = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    top15 = importances.head(15)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top15.index[::-1], top15.values[::-1], color="teal")
    ax.set_title("Feature Importance (Random Forest, impurity-based) - Top 15")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "feature_importance_builtin.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("Top 10 features by built-in importance:")
    print(top15.head(10).round(4).to_string())
    return importances


def plot_permutation_importance(model, X_test, y_test):
    result = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)
    importances = pd.Series(result.importances_mean, index=X_test.columns).sort_values(ascending=False)
    top15 = importances.head(15)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top15.index[::-1], top15.values[::-1], color="darkorange")
    ax.set_title("Permutation Importance (Hist Gradient Boosting) - Top 15")
    ax.set_xlabel("Mean decrease in R2 when shuffled")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "permutation_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("\nTop 10 features by permutation importance:")
    print(top15.head(10).round(4).to_string())
    return importances


def plot_partial_dependence(model, X_train, top_features):
    fig, ax = plt.subplots(figsize=(14, 8))
    PartialDependenceDisplay.from_estimator(model, X_train, top_features, ax=ax, n_cols=3)
    fig.suptitle("Partial Dependence - How Each Feature Affects Predicted CO", y=1.02, fontsize=14)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "partial_dependence.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved partial dependence plots for: {top_features}")


def main():
    X_train, X_test, y_train, y_test = load_data()
    model = joblib.load(MODEL_PATH)

    builtin_imp = plot_builtin_importance(X_train, y_train)
    perm_imp = plot_permutation_importance(model, X_test, y_test)

    # Pick top features that exist in both importance rankings for PDPs,
    # capped at 6 for readability
    top_features = [f for f in perm_imp.head(10).index if f in X_train.columns][:6]
    plot_partial_dependence(model, X_train, top_features)

    # Answer specific questions from the brief
    print("\n--- Answering key questions ---")
    temp_rank = list(perm_imp.index).index("T") + 1
    hour_rank = list(perm_imp.index).index("hour") + 1
    rh_rank = list(perm_imp.index).index("RH") + 1
    print(f"Temperature (T) importance rank: {temp_rank} of {len(perm_imp)}")
    print(f"Hour of day importance rank: {hour_rank} of {len(perm_imp)}")
    print(f"Humidity (RH) importance rank: {rh_rank} of {len(perm_imp)}")
    print("-> Is temperature more important than time of day?",
          "Yes" if temp_rank < hour_rank else "No")

    print(f"\nAll explainability plots saved to {PLOT_DIR.resolve()}")


if __name__ == "__main__":
    main()
