#!/usr/bin/env python
# coding: utf-8

import numpy as np

from tsfeatures.metrics.metrics import smape


def test_smape_integer_arrays():
    # an actual and its forecast are both zero at the first position
    y = np.array([0, 1, 2])
    y_hat = np.array([0, 1, 3])

    expected = 200 * (1 / 5) / 3
    np.testing.assert_allclose(smape(y.astype(float), y_hat.astype(float)), expected)
    np.testing.assert_allclose(smape(y, y_hat), expected)


def test_smape_all_zeros():
    assert smape(np.zeros(4, dtype=int), np.zeros(4, dtype=int)) == 0
