"""CLI to load model and predict next-week demand for input sample CSV."""
import argparse
import os
import joblib
import pandas as pd
from feature_engineering import to_weekly, make_features
from etl import load_data
from utils import inventory_policy

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "outputs", "model.joblib")

def predict(input_csv: str, output_csv: str):
    data = pd.read_csv(input_csv, parse_dates=["date"])
    weekly = to_weekly(data)
    feats = make_features(weekly)
    saved = joblib.load(MODEL_PATH)
    model = saved["model"]
    feat_cols = saved["feat_cols"]
    X = feats[feat_cols].fillna(0)
    preds = model.predict(X)
    feats["forecast_next_week"] = preds
    suggestions = []
    for i, row in feats.iterrows():
        ip = inventory_policy(float(row["forecast_next_week"]), int(row["lead_time_days"]), float(row.get("lag_1", 0)))
        suggestions.append(ip)
    feats["safety_stock"] = [s["safety_stock"] for s in suggestions]
    feats["reorder_point"] = [s["reorder_point"] for s in suggestions]
    feats["order_qty"] = [s["order_qty"] for s in suggestions]
    feats.to_csv(output_csv, index=False)
    print(f"Saved predictions and policy to {output_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="input CSV of historical usage (daily)")
    parser.add_argument("--output", required=True, help="output CSV path")
    args = parser.parse_args()
    predict(args.input, args.output)
