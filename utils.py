"""Helper functions and metrics."""
import numpy as np
import pandas as pd
from typing import Tuple

def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    eps = 1e-8
    denom = np.where(np.abs(y_true) < eps, eps, np.abs(y_true))
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred)**2)))

def inventory_policy(forecast: float, lead_time_days: int, weekly_sd: float, service_level=0.95) -> dict:
    z_map = {0.9:1.28, 0.95:1.645, 0.99:2.33}
    lead_weeks = max(1, int(round(lead_time_days / 7.0)))
    z = z_map.get(service_level, 1.645)
    sigma_lt = weekly_sd * (lead_weeks ** 0.5)
    safety_stock = z * sigma_lt
    demand_during_lead = forecast * lead_weeks
    reorder_point = demand_during_lead + safety_stock
    order_qty = max(1, int(round(forecast * 2)))
    return {
        "safety_stock": float(round(safety_stock, 2)),
        "reorder_point": float(round(reorder_point, 2)),
        "order_qty": int(order_qty)
    }
