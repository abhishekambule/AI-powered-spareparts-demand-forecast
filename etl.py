"""Load and do light cleaning on synthetic dataset."""
import pandas as pd
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "synthetic_spareparts.csv")

def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df["quantity_used"] = df["quantity_used"].fillna(0).astype(int)
    df["unit_cost"] = df["unit_cost"].astype(float)
    df["lead_time_days"] = df["lead_time_days"].astype(int)
    df["month"] = df["date"].dt.month
    return df

if __name__ == "__main__":
    df = load_data()
    print("Loaded data shape:", df.shape)
    print(df.head())
