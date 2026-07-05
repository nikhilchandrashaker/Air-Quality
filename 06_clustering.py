"""
06_clustering.py

Clusters individual hours into pollution "pattern" archetypes based on
their pollutant profile (e.g. morning rush, afternoon clean air,
industrial spikes, nighttime pollution).

Note: UMAP could not be installed (no internet access), so PCA is used
for 2D visualization instead - it's a standard, fully-local alternative.

Algorithms: K-Means and DBSCAN
Visualization: PCA (2 components)

Usage:
    python 06_clustering.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA

CLEAN_PATH = Path("air_quality_clean.csv")
PLOT_DIR = Path("clustering_plots")
PLOT_DIR.mkdir(exist_ok=True)

CLUSTER_FEATURES = ["CO(GT)", "NOx(GT)", "NO2(GT)", "C6H6(GT)", "PT08.S5(O3)", "T", "RH"]
N_CLUSTERS = 4


def load_and_scale():
    df = pd.read_csv(CLEAN_PATH, parse_dates=["timestamp"])
    X = df[CLUSTER_FEATURES]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return df, X_scaled


def run_kmeans(X_scaled, n_clusters=N_CLUSTERS):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    return labels


def run_dbscan(X_scaled):
    dbscan = DBSCAN(eps=1.2, min_samples=20)
    labels = dbscan.fit_predict(X_scaled)
    return labels


def label_kmeans_clusters(df, labels):
    df = df.copy()
    df["cluster"] = labels
    df["hour"] = df["timestamp"].dt.hour

    profile = df.groupby("cluster")[CLUSTER_FEATURES + ["hour"]].mean().round(2)
    print("Cluster profiles (mean values):")
    print(profile.to_string())

    # Auto-generate a human-readable name per cluster based on its profile
    names = {}
    pollution_score = profile[["CO(GT)", "NOx(GT)", "NO2(GT)", "C6H6(GT)"]].mean(axis=1)
    for cluster_id in profile.index:
        avg_hour = profile.loc[cluster_id, "hour"]
        poll = pollution_score[cluster_id]
        is_high_pollution = poll > pollution_score.median()
        if 6 <= avg_hour <= 10 and is_high_pollution:
            names[cluster_id] = "Morning Rush Hour"
        elif 11 <= avg_hour <= 16 and not is_high_pollution:
            names[cluster_id] = "Afternoon Clean Air"
        elif is_high_pollution and poll == pollution_score.max():
            names[cluster_id] = "Industrial / Peak Spikes"
        elif avg_hour >= 20 or avg_hour <= 5:
            names[cluster_id] = "Nighttime Pollution"
        else:
            names[cluster_id] = f"Pattern {cluster_id}"

    print("\nAuto-labeled clusters:")
    for cid, name in names.items():
        print(f"  Cluster {cid}: {name} (avg hour={profile.loc[cid,'hour']:.1f}, "
              f"avg pollution score={pollution_score[cid]:.2f})")

    return df, names


def plot_pca(X_scaled, kmeans_labels, dbscan_labels, cluster_names):
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    explained = pca.explained_variance_ratio_.sum() * 100

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    scatter1 = axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=kmeans_labels, cmap="tab10", s=5, alpha=0.6)
    axes[0].set_title(f"K-Means Clusters (PCA, {explained:.1f}% variance explained)")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    legend_labels = [cluster_names.get(i, str(i)) for i in sorted(set(kmeans_labels))]
    handles, _ = scatter1.legend_elements()
    axes[0].legend(handles, legend_labels, title="Cluster", loc="best", fontsize=8)

    scatter2 = axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=dbscan_labels, cmap="tab10", s=5, alpha=0.6)
    axes[1].set_title("DBSCAN Clusters (PCA) - '-1' label = noise/outlier points")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")

    fig.tight_layout()
    fig.savefig(PLOT_DIR / "pca_clusters.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved PCA cluster visualization to {PLOT_DIR / 'pca_clusters.png'}")


def plot_cluster_hourly_distribution(df):
    fig, ax = plt.subplots(figsize=(12, 6))
    for cluster_id in sorted(df["cluster"].unique()):
        subset = df[df["cluster"] == cluster_id]
        hour_counts = subset["hour"].value_counts(normalize=True).sort_index()
        ax.plot(hour_counts.index, hour_counts.values, marker="o", label=f"Cluster {cluster_id}")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Proportion of Cluster's Records")
    ax.set_title("When Each Cluster Occurs During the Day")
    ax.set_xticks(range(0, 24))
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "cluster_hourly_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved cluster hourly distribution to {PLOT_DIR / 'cluster_hourly_distribution.png'}")


def main():
    df, X_scaled = load_and_scale()

    kmeans_labels = run_kmeans(X_scaled)
    dbscan_labels = run_dbscan(X_scaled)

    n_noise = (dbscan_labels == -1).sum()
    n_dbscan_clusters = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
    print(f"DBSCAN found {n_dbscan_clusters} clusters and {n_noise} noise points ({n_noise/len(df)*100:.1f}%)\n")

    df, cluster_names = label_kmeans_clusters(df, kmeans_labels)

    plot_pca(X_scaled, kmeans_labels, dbscan_labels, cluster_names)
    plot_cluster_hourly_distribution(df)

    df[["timestamp", "cluster"] + CLUSTER_FEATURES].to_csv("clustered_data.csv", index=False)
    print("\nSaved clustered_data.csv")


if __name__ == "__main__":
    main()
