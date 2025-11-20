import numpy as np
from src.utils import mape

def test_mape_zero_handling():
    y_true = np.array([0, 10, 20, 0])
    y_pred = np.array([0, 12, 18, 1])
    val = mape(y_true, y_pred)
    assert val >= 0
    assert np.isfinite(val)
