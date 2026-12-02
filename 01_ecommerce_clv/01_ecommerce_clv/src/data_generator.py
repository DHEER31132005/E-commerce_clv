"""
Generate realistic synthetic e-commerce transaction data.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def generate_ecommerce_data(n_customers=2000, n_transactions=15000, seed=42):
    if n_customers < 1:
        raise ValueError("n_customers must be at least 1.")
    if n_transactions < 1:
        raise ValueError("n_transactions must be at least 1.")
    rng = np.random.default_rng(seed)
    
    # Customer IDs
    customer_ids = [f"CUST_{i:05d}" for i in range(1, n_customers + 1)]
    
    # Countries
    countries = ["United Kingdom", "Germany", "France", "Spain", "Netherlands", 
                 "Belgium", "Switzerland", "Portugal", "Italy", "Austria"]
    
    # Products
    products = [
        ("Laptop", 899.99), ("Smartphone", 599.99), ("Headphones", 149.99),
        ("Tablet", 349.99), ("Smartwatch", 249.99), ("Camera", 449.99),
        ("Keyboard", 79.99), ("Mouse", 39.99), ("Monitor", 299.99),
        ("Speaker", 129.99), ("Charger", 29.99), ("Case", 19.99)
    ]
    
    # Generate transactions
    records = []
    start_date = datetime(2023, 1, 1)
    
    for i in range(n_transactions):
        cust = rng.choice(customer_ids)
        prod_name, base_price = products[rng.integers(0, len(products))]
        
        # Some customers buy more frequently
        qty = rng.choice([1, 1, 1, 2, 2, 3], p=[0.5, 0.2, 0.1, 0.1, 0.05, 0.05])
        price = round(base_price * rng.uniform(0.85, 1.15), 2)
        
        # Date with some seasonality
        days_offset = int(rng.exponential(120))
        if days_offset > 700:
            days_offset = rng.integers(0, 700)
        trans_date = start_date + timedelta(days=days_offset)
        
        country = rng.choice(countries, p=[0.35, 0.12, 0.10, 0.08, 0.07, 0.06, 0.06, 0.05, 0.06, 0.05])
        
        records.append({
            "InvoiceNo": f"INV{100000 + i}",
            "StockCode": f"P{np.random.randint(1000, 9999)}",
            "Description": prod_name,
            "Quantity": qty,
            "InvoiceDate": trans_date,
            "UnitPrice": price,
            "CustomerID": cust,
            "Country": country
        })
    
    df = pd.DataFrame(records)
    
    # Introduce some missing values and outliers for realism
    mask = rng.random(len(df)) < 0.02
    df.loc[mask, "CustomerID"] = np.nan
    
    # Some negative quantities (returns)
    return_mask = rng.random(len(df)) < 0.03
    df.loc[return_mask, "Quantity"] = -df.loc[return_mask, "Quantity"]
    
    return df


def save_data(df, path="data/transactions.csv"):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Data saved to {path} | Shape: {df.shape}")
    return path


if __name__ == "__main__":
    df = generate_ecommerce_data()
    save_data(df)
    print(df.head())
    print(df.info())
