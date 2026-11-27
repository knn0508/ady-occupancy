import numpy as np
from src.common.metric import wrmse, sample_weight


def test_example_from_rules():
    # trip A: 2 segments (w=0.5 each), y=1, p=0; trip B: 1 segment (w=1), y=1, p=1
    y = [1, 1, 1]
    p = [0, 0, 1]
    n = [2, 2, 1]
    assert abs(wrmse(y, p, n) - np.sqrt(0.5)) < 1e-9


def test_negative_predictions_are_zero():
    assert wrmse([0.5], [-3.0], [1]) == wrmse([0.5], [0.0], [1])


def test_sample_weight():
    assert list(sample_weight([1, 2, 4])) == [1.0, 0.5, 0.25]
