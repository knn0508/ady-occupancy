"""Competition metric: weighted RMSE with weight = 1 / n_segments."""
import numpy as np


def wrmse(y_true, y_pred, n_segments):
    """Predictions below 0 are treated as 0 (competition rule)."""
    y = np.asarray(y_true, dtype=float)
    p = np.maximum(np.asarray(y_pred, dtype=float), 0.0)
    w = 1.0 / np.asarray(n_segments, dtype=float)
    return float(np.sqrt(np.sum(w * (y - p) ** 2) / np.sum(w)))


def sample_weight(n_segments):
    """Use as `sample_weight` when training so the loss matches the metric."""
    return 1.0 / np.asarray(n_segments, dtype=float)
