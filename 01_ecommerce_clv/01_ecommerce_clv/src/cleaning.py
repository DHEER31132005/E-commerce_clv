"""
Data cleaning pipeline for e-commerce transactions.
"""

import pandas as pd
import numpy as np


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Advanced cleaning pipeline:
    - Handle missing CustomerIDs
    - Remove/flag returns
    - Fix data types
    - Remove extreme outliers
    - Create TotalAmount
    """
    required = {"InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice", "CustomerID", "Country", "Description"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Transaction data is missing required columns: {', '.join(sorted(missing))}")

    df = df.copy()
    
    print("=== Cleaning Pipeline ===")
    print(f"Initial shape: {df.shape}")
    
    # 1. Convert InvoiceDate
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    
    # 2. Drop rows with invalid dates
    df = df.dropna(subset=["InvoiceDate"])
    
    # 3. Handle missing CustomerID - create anonymous IDs for analysis
    missing_cust = df["CustomerID"].isna().sum()
    print(f"Missing CustomerIDs: {missing_cust}")
    df["CustomerID"] = df["CustomerID"].fillna("ANON_" + df["InvoiceNo"].astype(str))
    
    # 4. Create TotalAmount
    df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]
    
    # 5. Separate returns (negative quantity)
    df["IsReturn"] = df["Quantity"] < 0
    returns = df[df["IsReturn"]].copy()
    df = df[~df["IsReturn"]].copy()
    print(f"Returns removed: {len(returns)}")
    
    # 6. Remove extreme outliers (Quantity > 100 or UnitPrice > 5000)
    before = len(df)
    df = df[(df["Quantity"] > 0) & (df["Quantity"] <= 100)]
    df = df[(df["UnitPrice"] > 0) & (df["UnitPrice"] <= 5000)]
    print(f"Outliers removed: {before - len(df)}")
    
    # 7. Optimize dtypes
    df["CustomerID"] = df["CustomerID"].astype("category")
    df["Country"] = df["Country"].astype("category")
    df["Description"] = df["Description"].astype("category")
    df["Quantity"] = pd.to_numeric(df["Quantity"], downcast="integer")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], downcast="float")
    df["TotalAmount"] = pd.to_numeric(df["TotalAmount"], downcast="float")
    
    print(f"Final shape: {df.shape}")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    return df


if __name__ == "__main__":
    from data_generator import generate_ecommerce_data
    raw = generate_ecommerce_data(n_transactions=5000)
    cleaned = clean_transactions(raw)
    print(cleaned.head())
