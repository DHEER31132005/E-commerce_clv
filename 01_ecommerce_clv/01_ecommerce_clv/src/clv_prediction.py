"""
Customer Lifetime Value calculation and simple prediction.
"""

import pandas as pd
import numpy as np
import os


def calculate_historical_clv(rfm: pd.DataFrame, avg_margin=0.3, lifespan_months=24) -> pd.DataFrame:
    """
    Simple historical CLV approximation.
    CLV ≈ Average Order Value × Purchase Frequency × Customer Lifespan × Profit Margin
    """
    rfm = rfm.copy()
    
    # Monthly purchase frequency
    rfm["MonthlyFrequency"] = rfm["PurchaseVelocity"].fillna(rfm["Frequency"] / 12)
    
    # Historical CLV
    rfm["Historical_CLV"] = (
        rfm["AvgOrderValue"] *
        rfm["MonthlyFrequency"] *
        lifespan_months *
        avg_margin
    )
    
    # Cap extreme values
    rfm["Historical_CLV"] = rfm["Historical_CLV"].clip(upper=rfm["Historical_CLV"].quantile(0.99))
    
    return rfm


def predict_future_clv(rfm: pd.DataFrame) -> pd.DataFrame:
    """
    Simple predictive CLV based on segment and recency.
    In production this would use a regression model.
    """
    rfm = rfm.copy()
    
    # Segment multipliers
    multipliers = {
        "Champions": 1.5,
        "Loyal Customers": 1.3,
        "Big Spenders": 1.4,
        "Promising": 1.1,
        "Need Attention": 0.8,
        "At Risk": 0.6,
        "Lost": 0.3
    }
    
    rfm["SegmentMultiplier"] = rfm["Segment"].map(multipliers).fillna(1.0)
    
    # Recency decay
    rfm["RecencyDecay"] = np.exp(-rfm["Recency"] / 180)  # half-life ~6 months
    
    rfm["Predicted_CLV"] = (
        rfm["Historical_CLV"] *
        rfm["SegmentMultiplier"] *
        rfm["RecencyDecay"]
    )
    
    return rfm


def export_results(rfm: pd.DataFrame, output_dir="outputs"):
    """
    Export key results to CSV and Excel.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Main RFM + CLV table
    cols = [
        "CustomerID", "Recency", "Frequency", "Monetary", "AvgOrderValue",
        "R_Score", "F_Score", "M_Score", "RFM_Score", "RFM_Total",
        "Segment", "Cluster", "Historical_CLV", "Predicted_CLV"
    ]
    result = rfm[cols].sort_values("Predicted_CLV", ascending=False)
    
    csv_path = os.path.join(output_dir, "clv_predictions.csv")
    result.to_csv(csv_path, index=False)
    print(f"CSV saved: {csv_path}")
    
    # Summary by segment
    summary = rfm.groupby("Segment").agg(
        Customers=("CustomerID", "count"),
        Avg_Recency=("Recency", "mean"),
        Avg_Frequency=("Frequency", "mean"),
        Avg_Monetary=("Monetary", "mean"),
        Total_Monetary=("Monetary", "sum"),
        Avg_Predicted_CLV=("Predicted_CLV", "mean"),
        Total_Predicted_CLV=("Predicted_CLV", "sum")
    ).round(2).sort_values("Total_Predicted_CLV", ascending=False)
    
    excel_path = os.path.join(output_dir, "customer_summary.xlsx")
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        result.to_excel(writer, sheet_name="All_Customers", index=False)
        summary.to_excel(writer, sheet_name="Segment_Summary")
        rfm["Cluster"].value_counts().sort_index().to_excel(writer, sheet_name="Clusters")
    
    print(f"Excel saved: {excel_path}")
    return result, summary


if __name__ == "__main__":
    from data_generator import generate_ecommerce_data
    from cleaning import clean_transactions
    from feature_engineering import create_rfm_features, score_rfm
    from segmentation import assign_segments
    
    raw = generate_ecommerce_data()
    cleaned = clean_transactions(raw)
    rfm = create_rfm_features(cleaned)
    rfm = score_rfm(rfm)
    rfm = assign_segments(rfm)
    rfm = calculate_historical_clv(rfm)
    rfm = predict_future_clv(rfm)
    export_results(rfm)
    print(rfm[["CustomerID", "Segment", "Historical_CLV", "Predicted_CLV"]].head(10))
