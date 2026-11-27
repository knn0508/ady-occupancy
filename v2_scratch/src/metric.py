"""Competition metric: weighted RMSE, weight = 1 / n_segments, predictions < 0 treated as 0."""
import numpy as np


def wrmse(y_true, y_pred, n_segments):
    y = np.asarray(y_true, dtype=float)
    p = np.maximum(np.asarray(y_pred, dtype=float), 0.0)
    w = 1.0 / np.asarray(n_segments, dtype=float)
    return float(np.sqrt(np.sum(w * (y - p) ** 2) / np.sum(w)))
