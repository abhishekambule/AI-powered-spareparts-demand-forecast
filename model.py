"""Train a simple random forest regressor per SKU (or global with sku features)."""
import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from utils import mape
import numpy as np

MODEL_OUT = os.path.join(os.path.dirname(__file__), "..", "outputs", "model.joblib")
os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)

def train_and_save(df_features: pd.DataFrame, model_path: str = MODEL_OUT) -> dict:
    feat_cols = [c for c in df_features.columns if c.startswith(("lag_","rmean_"))] + ["crit_code","unit_cost","lead_time_days"]
    data = df_features.copy()
    X = data[feat_cols].fillna(0)
    y = data["target_next_week"].astype(float)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    metrics = {"mape": mape(y_test.values, preds), "rmse": float(np.sqrt(((y_test.values - preds)**2).mean()))}
    joblib.dump({"model": model, "feat_cols": feat_cols}, model_path)
    print("Saved model to", model_path)
    return metrics

if __name__ == "__main__":
    from etl import load_data
    from feature_engineering import to_weekly, make_features
    df = load_data()
    weekly = to_weekly(df)
    feats = make_features(weekly)
    metrics = train_and_save(feats)
    print("Training metrics:", metrics)
