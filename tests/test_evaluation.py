import unittest

import numpy as np

from imputation.evaluation import baseline_predictions, errors, generator_prediction


class ShiftedRamp:
    input_shape = (None, 4, 2)

    def predict(self, windows, verbose):
        # Channel one carries the same ramp as the withheld channel zero.
        output = np.zeros_like(windows)
        output[:, 0, 0] = windows[:, 1, 1]
        return output


class EvaluationTests(unittest.TestCase):
    def test_endpoints_and_alignment(self):
        values = np.repeat(np.arange(30, dtype=float)[:, None], 2, axis=1)
        actual = values[10:20, 0].copy()
        values[10:20, 0] = np.nan
        fills = baseline_predictions(values, 10, 20, 0)
        np.testing.assert_array_equal(fills["Carry forward"], np.full(10, 9))
        np.testing.assert_allclose(fills["Interpolation"], actual)
        prediction = generator_prediction(ShiftedRamp(), values, 10, 20, 0)
        np.testing.assert_allclose(prediction, actual)
        np.testing.assert_allclose(errors(actual, prediction), [0, 0], atol=1e-12)
