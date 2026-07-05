"""
07_anomaly_detection.py

Detects unusual/hazardous pollution events using two complementary
unsupervised methods:
    - Isolation Forest (tree-based, good for global outliers)
    - Local Outlier Factor (density-based, good for local/contextual outliers)

Usage:
    python 07_anomaly_detection.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

CLEAN_PATH = Path("air_quality_clean.csv")
PLOT_DIR = Path("anomaly_plots")
PLOT_DIR.mkdir(exist_ok=True)

FEATURES = ["CO(GT)", "NOx(GT)", "NO2(GT)", "C6H6(GT)", "PT08.S5(O3)"]
CONTAMINATION = 0.02  # assume ~2% of hours are anomalous


def load_and_scale():
    df = pd.read_csv(CLEAN_PATH, parse_dates=["timestamp"])
    X = df[FEATURES]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return df, X_scaled


def run_isolation_forest(X_scaled):
    model = IsolationForest(contamination=CONTAMINATION, random_state=42, n_estimators=300)
    labels = model.fit_predict(X_scaled)  # -1 = anomaly, 1 = normal
    scores = model.decision_function(X_scaled)  # lower = more anomalous
    return labels, scores


def run_lof(X_scaled):
    model = LocalOutlierFactor(n_neighbors=35, contamination=CONTAMINATION)
    labels = model.fit_predict(X_scaled)  # -1 = anomaly, 1 = normal
    scores = model.negative_outlier_factor_
    return labels, scores


def plot_anomalies_over_time(df, if_labels, lof_labels):
    fig, axes = plt.subplots(2, 1, figsize=(15, 9), sharex=True)

    for ax, labels, title in zip(axes, [if_labels, lof_labels], ["Isolation Forest", "Local Outlier Factor"]):
        ax.plot(df["timestamp"], df["CO(GT)"], color="steelblue", linewidth=0.5, label="CO(GT)")
        anomaly_mask = labels == -1
        ax.scatter(df.loc[anomaly_mask, "timestamp"], df.loc[anomaly_mask, "CO(GT)"],
                   color="red", s=15, zorder=5, label="Anomaly")
        ax.set_title(f"Anomalies Detected by {title} ({anomaly_mask.sum()} events)")
        ax.set_ylabel("CO(GT)")
        ax.legend()

    axes[-1].set_xlabel("Time")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "anomalies_over_time.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved anomaly timeline to {PLOT_DIR / 'anomalies_over_time.png'}")


def main():
    df, X_scaled = load_and_scale()

    if_labels, if_scores = run_isolation_forest(X_scaled)
    lof_labels, lof_scores = run_lof(X_scaled)

    df["isolation_forest_anomaly"] = (if_labels == -1)
    df["isolation_forest_score"] = if_scores
    df["lof_anomaly"] = (lof_labels == -1)
    df["lof_score"] = lof_scores
    df["consensus_anomaly"] = df["isolation_forest_anomaly"] & df["lof_anomaly"]

    print(f"Isolation Forest flagged {df['isolation_forest_anomaly'].sum()} anomalies "
          f"({df['isolation_forest_anomaly'].mean()*100:.2f}%)")
    print(f"LOF flagged {df['lof_anomaly'].sum()} anomalies ({df['lof_anomaly'].mean()*100:.2f}%)")
    print(f"Consensus (both methods agree): {df['consensus_anomaly'].sum()} events")

    plot_anomalies_over_time(df, if_labels, lof_labels)

    top_consensus = df[df["consensus_anomaly"]].sort_values("isolation_forest_score").head(10)
    print("\nTop 10 consensus anomalies (most severe, by Isolation Forest score):")
    print(top_consensus[["timestamp"] + FEATURES].to_string(index=False))

    df.to_csv("anomaly_flagged_data.csv", index=False)
    print("\nSaved anomaly_flagged_data.csv")


if __name__ == "__main__":
    main()
