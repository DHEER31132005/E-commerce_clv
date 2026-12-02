"""
Main orchestration script for E-commerce CLV Project.
Run this file to execute the full pipeline.
"""

import argparse
import os
import sys
from pathlib import Path

# Ensure src is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PROJECT_ROOT = Path(__file__).resolve().parents[1]

from data_generator import generate_ecommerce_data, save_data
from cleaning import clean_transactions
from feature_engineering import create_rfm_features, score_rfm
from segmentation import assign_segments, plot_segments
from clv_prediction import calculate_historical_clv, predict_future_clv, export_results


def run_pipeline(n_customers=2500, n_transactions=20000, seed=42, output_dir=None):
    output_path = Path(output_dir) if output_dir else PROJECT_ROOT / "outputs"
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    print("=" * 60)
    print("ADVANCED E-COMMERCE CUSTOMER SEGMENTATION & CLV PIPELINE")
    print("=" * 60)
    
    # 1. Generate / Load data
    print("\n[1/6] Generating synthetic transaction data...")
    raw_df = generate_ecommerce_data(n_customers=n_customers, n_transactions=n_transactions, seed=seed)
    save_data(raw_df, str(PROJECT_ROOT / "data" / "transactions.csv"))
    
    # 2. Cleaning
    print("\n[2/6] Cleaning data...")
    cleaned_df = clean_transactions(raw_df)
    
    # 3. Feature Engineering
    print("\n[3/6] Creating RFM and behavioral features...")
    rfm = create_rfm_features(cleaned_df)
    rfm = score_rfm(rfm)
    
    # 4. Segmentation
    print("\n[4/6] Performing customer segmentation...")
    rfm = assign_segments(rfm)
    plot_segments(rfm, output_dir=str(output_path))
    
    # 5. CLV Calculation
    print("\n[5/6] Calculating Customer Lifetime Value...")
    rfm = calculate_historical_clv(rfm)
    rfm = predict_future_clv(rfm)
    
    # 6. Export
    print("\n[6/6] Exporting results...")
    result, summary = export_results(rfm, output_dir=str(output_path))
    
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 60)
    print("\nTop 5 customers by Predicted CLV:")
    print(result.head(5)[["CustomerID", "Segment", "Predicted_CLV"]].to_string(index=False))
    print("\nSegment Summary:")
    print(summary.to_string())
    print(f"\nAll outputs saved in '{output_path}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the e-commerce customer segmentation and CLV pipeline.")
    parser.add_argument("--customers", type=int, default=2500, help="Number of synthetic customers (default: 2500).")
    parser.add_argument("--transactions", type=int, default=20000, help="Number of synthetic transactions (default: 20000).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible data (default: 42).")
    parser.add_argument("--output-dir", help="Output directory; relative paths are resolved from the project root.")
    args = parser.parse_args()
    run_pipeline(args.customers, args.transactions, args.seed, args.output_dir)
