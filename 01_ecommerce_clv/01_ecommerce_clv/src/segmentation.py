"""
Customer segmentation using RFM scores and K-Means.
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import os


def assign_segments(rfm: pd.DataFrame) -> pd.DataFrame:
    """
    Rule-based segmentation from RFM scores + K-Means clustering.
    """
    rfm = rfm.copy()
    if rfm.empty:
        raise ValueError("Cannot segment an empty customer table.")
    
    # Rule-based segments
    def rfm_segment(row):
        if row["RFM_Total"] >= 13:
            return "Champions"
        elif row["R_Score"] >= 4 and row["F_Score"] >= 4:
            return "Loyal Customers"
        elif row["R_Score"] >= 4 and row["F_Score"] <= 2:
            return "Promising"
        elif row["R_Score"] <= 2 and row["F_Score"] >= 4:
            return "At Risk"
        elif row["R_Score"] <= 2 and row["F_Score"] <= 2:
            return "Lost"
        elif row["M_Score"] >= 4:
            return "Big Spenders"
        else:
            return "Need Attention"
    
    rfm["Segment"] = rfm.apply(rfm_segment, axis=1)
    
    # K-Means on scaled RFM
    features = ["Recency", "Frequency", "Monetary"]
    X = rfm[features].copy()
    
    # Handle any remaining NaNs
    X = X.fillna(X.median())
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    kmeans = KMeans(n_clusters=min(5, len(rfm)), random_state=42, n_init=10)
    rfm["Cluster"] = kmeans.fit_predict(X_scaled)
    
    print("=== Segmentation Summary ===")
    print(rfm["Segment"].value_counts())
    print("\nCluster distribution:")
    print(rfm["Cluster"].value_counts().sort_index())
    
    return rfm


def plot_segments(rfm: pd.DataFrame, output_dir="outputs"):
    """
    Create visualization of segments.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Segment counts
    seg_counts = rfm["Segment"].value_counts()
    sns.barplot(x=seg_counts.values, y=seg_counts.index, ax=axes[0], palette="viridis")
    axes[0].set_title("Customer Segments (Rule-based)")
    axes[0].set_xlabel("Number of Customers")
    
    # Monetary by segment
    sns.boxplot(data=rfm, x="Monetary", y="Segment", ax=axes[1], palette="Set2")
    axes[1].set_title("Monetary Value by Segment")
    axes[1].set_xscale("log")
    
    plt.tight_layout()
    path = os.path.join(output_dir, "segment_analysis.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Chart saved: {path}")
    
    return path


if __name__ == "__main__":
    from data_generator import generate_ecommerce_data
    from cleaning import clean_transactions
    from feature_engineering import create_rfm_features, score_rfm
    
    raw = generate_ecommerce_data()
    cleaned = clean_transactions(raw)
    rfm = create_rfm_features(cleaned)
    rfm = score_rfm(rfm)
    rfm = assign_segments(rfm)
    plot_segments(rfm)
    print(rfm.head())
