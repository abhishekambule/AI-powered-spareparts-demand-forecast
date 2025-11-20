"""Aggregate daily usage to weekly per SKU and create lag/rolling features."""
import pandas as pd
import os
from typing import Tuple

def to_weekly(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["week"] = df["date"].dt.to_period("W").apply(lambda r: r.start_time)
    weekly = df.groupby(["site_id", "sku", "week"]).agg({
        "quantity_used": "sum",
        "unit_cost": "first",
        "lead_time_days": "first",
        "criticality": "first"
    }).reset_index()
    weekly = weekly.sort_values(["site_id","sku","week"])
    return weekly

def make_features(weekly: pd.DataFrame, lags=(1,2,4), rolling_windows=(2,4)) -> pd.DataFrame:
    df = weekly.copy()
    df = df.sort_values(["site_id","sku","week"])
    for lag in lags:
        df[f"lag_{lag}"] = df.groupby(["site_id","sku"])["quantity_used"].shift(lag).fillna(0)
    for rw in rolling_windows:
        df[f"rmean_{rw}"] = df.groupby(["site_id","sku"])["quantity_used"].shift(1).rolling(window=rw, min_periods=1).mean().reset_index(level=[0,1], drop=True).fillna(0)
    df["crit_code"] = df["criticality"].map({"High":2,"Medium":1,"Low":0}).fillna(0).astype(int)
    df["target_next_week"] = df.groupby(["site_id","sku"])["quantity_used"].shift(-1).fillna(0).astype(int)
    return df

if __name__ == "__main__":
    from etl import load_data
    df = load_data()
    weekly = to_weekly(df)
    feats = make_features(weekly)
    print("Weekly shape:", weekly.shape)
    print("Features sample:")
    print(feats.head())
