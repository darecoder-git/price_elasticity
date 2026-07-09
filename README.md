# Price Elasticity Simulator

This project trains a lightweight demand model from historical sales data and uses it to estimate how price changes affect revenue.

## What it does
- Loads synthetic sales data from data/synthetic_sales.csv
- Builds lag-based features for demand modeling
- Trains a LightGBM regressor for demand prediction
- Provides a Streamlit dashboard to test pricing scenarios and see recommended prices

## Run locally
1. Create and activate a virtual environment
2. Install dependencies: pip install -r requirements.txt
3. Launch the app: streamlit run app.py

## Test
Run: pytest -q
