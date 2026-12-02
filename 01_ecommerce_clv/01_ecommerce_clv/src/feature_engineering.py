"""
Advanced feature engineering: RFM + additional behavioral features.
"""

import pandas as pd
import numpy as np


def create_rfm_features(df: pd.DataFrame, analysis_date=None) -> pd.DataFrame:
    """
    Create classic RFM features + advanced behavioral metrics.
    """
    if analysis_date is None:
        analysis_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    
    print("=== Feature Engineering: RFM + Advanced ===")
    
    # Basic RFM
    rfm = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: (analysis_date - x.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TotalAmount", "sum"),
        AvgOrderValue=("TotalAmount", "mean"),
        TotalQuantity=("Quantity", "sum"),
        FirstPurchase=("InvoiceDate", "min"),
        LastPurchase=("InvoiceDate", "max"),
        UniqueProducts=("Description", "nunique"),
        UniqueCountries=("Country", "nunique")
    ).reset_index()
    
    # Tenure in days
    rfm["Tenure"] = (rfm["LastPurchase"] - rfm["FirstPurchase"]).dt.days
    
    # Purchase velocity (orders per month)
    rfm["PurchaseVelocity"] = np.where(
        rfm["Tenure"] > 0,
        rfm["Frequency"] / (rfm["Tenure"] / 30.0),
        rfm["Frequency"]
    )
    
    # Average days between orders
    rfm["AvgDaysBetweenOrders"] = np.where(
        rfm["Frequency"] > 1,
        rfm["Tenure"] / (rfm["Frequency"] - 1),
        np.nan
    )
    
    # Product diversity ratio
    rfm["ProductDiversity"] = rfm["UniqueProducts"] / rfm["Frequency"]
    
    print(f"RFM features created for {len(rfm)} customers")
    return rfm


def score_rfm(rfm: pd.DataFrame) -> pd.DataFrame:
    """
    Assign RFM scores using quantiles (1-5 scale).
    """
    rfm = rfm.copy()
    
    if rfm.empty:
        raise ValueError("Cannot score RFM features for an empty customer table.")

    # Rank before binning so repeated values and small customer sets are safe.
    def quantile_score(series: pd.Series, *, higher_is_better: bool) -> pd.Series:
        score = np.ceil(series.rank(method="first", pct=True) * 5).clip(1, 5)
        if not higher_is_better:
            score = 6 - score
        return score.astype("int8")

    rfm["R_Score"] = quantile_score(rfm["Recency"], higher_is_better=False)
    rfm["F_Score"] = quantile_score(rfm["Frequency"], higher_is_better=True)
    rfm["M_Score"] = quantile_score(rfm["Monetary"], higher_is_better=True)
    
    # Combined RFM Score
    rfm["RFM_Score"] = rfm["R_Score"].astype(str) + rfm["F_Score"].astype(str) + rfm["M_Score"].astype(str)
    rfm["RFM_Total"] = rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]
    
    return rfm


def create_cohort_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cohort analysis: month of first purchase.
    """
    df = df.copy()
    df["OrderMonth"] = df["InvoiceDate"].dt.to_period("M")
    
    # First purchase month per customer
    cohort = df.groupby("CustomerID")["OrderMonth"].min().reset_index()
    cohort.columns = ["CustomerID", "CohortMonth"]
    
    df = df.merge(cohort, on="CustomerID")
    df["CohortIndex"] = (df["OrderMonth"] - df["CohortMonth"]).apply(lambda x: x.n)
    
    return df


if __name__ == "__main__":
    from data_generator import generate_ecommerce_data
    from cleaning import clean_transactions
    
    raw = generate_ecommerce_data(n_transactions=8000)
    cleaned = clean_transactions(raw)
    rfm = create_rfm_features(cleaned)
    rfm_scored = score_rfm(rfm)
    print(rfm_scored.head())
    print(rfm_scored[["R_Score", "F_Score", "M_Score", "RFM_Total"]].describe())
