# E-commerce Customer Segmentation and CLV

A reproducible Python pipeline that generates transaction data, cleans it, builds customer-level RFM features, assigns behavioral segments, estimates customer lifetime value, and exports analysis-ready files.

## Quick start

Requires Python 3.10 or newer.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/main.py
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

Run a smaller or customized dataset with:

```bash
python src/main.py --customers 1000 --transactions 8000 --seed 42 --output-dir outputs
```

Relative output paths are resolved from the project directory, so the command can be run from another working directory. The same seed produces the same synthetic input data.

## Pipeline

1. Generate synthetic transactions and save the raw input to `data/transactions.csv`.
2. Parse dates, assign anonymous IDs to missing customer IDs, remove returns and invalid/extreme line items, and optimize data types.
3. Aggregate customer recency, order frequency, monetary value, tenure, product diversity, and related features.
4. Score RFM dimensions on a 1–5 scale and assign rule-based segments plus K-Means clusters.
5. Calculate a historical CLV estimate and a heuristic future CLV estimate.
6. Export customer-level results, segment summaries, and a segment chart.

## Outputs

- `outputs/clv_predictions.csv` — customer-level RFM, segment, cluster, and CLV results, ordered by predicted CLV.
- `outputs/customer_summary.xlsx` — customer results, segment summary, and cluster counts in separate sheets.
- `outputs/segment_analysis.png` — segment size and monetary value charts.

The raw generated transactions are written to `data/transactions.csv`.

## Method and interpretation

RFM scores use five rank-based buckets. Recency is reversed so a lower number of days since the last order receives a higher score. Ties are handled deterministically. Segments are rule-based labels; clusters are independent K-Means groupings over standardized recency, frequency, and monetary value.

Historical CLV is an illustrative estimate based on average order value, monthly purchase velocity, a configurable lifespan (24 months by default), and an assumed margin (30% by default). Predicted CLV applies a segment multiplier and exponential recency decay. These are transparent heuristics, not a trained or validated forecasting model. Calibrate assumptions and validate predictions against a time-based holdout before using them for financial decisions.

The included dataset is synthetic and intended for demonstration. It does not represent actual customer behavior.

## Project layout

```text
data/       Generated transaction input
outputs/    CSV, Excel, and chart results
src/        Pipeline modules and command-line entry point
```
