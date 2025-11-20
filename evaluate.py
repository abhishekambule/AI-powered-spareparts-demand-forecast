"""Load model, run on test split, compute metrics, save charts."""
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from model import train_and_save
from etl import load_data
from feature_engineering import to_weekly, make_features
from utils import mape, rmse, inventory_policy
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

def evaluate_and_plot():
    df = load_data()
    weekly = to_weekly(df)
    feats = make_features(weekly)
    metrics = train_and_save(feats)
    saved = joblib.load(os.path.join(os.path.dirname(__file__), "..", "outputs", "model.joblib"))
    model = saved["model"]
    feat_cols = saved["feat_cols"]
    X = feats[feat_cols].fillna(0)
    y = feats["target_next_week"].astype(float)
    split_idx = int(len(X) * 0.8)
    X_test, y_test = X.iloc[split_idx:], y.iloc[split_idx:]
    preds = model.predict(X_test)
    print("Eval metrics (train call):", metrics)
    print("Eval MAPE (test):", round(mape(y_test.values, preds),2), "%")
    idx = np.arange(len(preds))[:50]
    plt.figure(figsize=(8,4))
    plt.plot(idx, y_test.values[:50], label="actual")
    plt.plot(idx, preds[:50], label="pred")
    plt.legend()
    plt.title("Forecast vs Actual (first 50 test points)")
    figpath = os.path.join(FIG_DIR, "forecast_vs_actual.png")
    plt.savefig(figpath, bbox_inches="tight")
    print("Saved figure:", figpath)
    sample_weekly_sd = X_test["lag_1"].std() if "lag_1" in X_test.columns else np.std(preds)
    ip = inventory_policy(float(preds[0]), int(feats.iloc[split_idx]["lead_time_days"]), float(sample_weekly_sd))
    print("Sample inventory policy:", ip)
    out_csv = os.path.join(OUT_DIR, "predictions_head.csv")
    pd.DataFrame({"actual": y_test.values[:50], "pred": preds[:50]}).to_csv(out_csv, index=False)
    print("Saved predictions sample to", out_csv)

if __name__ == "__main__":
    evaluate_and_plot()
