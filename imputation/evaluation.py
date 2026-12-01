"""Retrospective gap filling for a single target channel."""
import numpy as np

from .timeseries import form_timeseries


def baseline_predictions(masked, start, stop, channel):
    """Fill [start, stop) using the observed readings on either side."""
    left, right = masked[[start - 1, stop], channel]
    return {
        "Carry forward": np.full(stop - start, left),
        "Interpolation": np.linspace(left, right, stop - start + 2)[1:-1],
    }


def generator_prediction(generator, masked, start, stop, channel):
    """Use training-prefix statistics and align output step zero to input start + 1."""
    window = generator.input_shape[1]
    prefix = masked[:start]
    low = prefix.min(axis=0)
    span = prefix.max(axis=0) - low
    span[span == 0] = 1
    filled = masked.copy()
    filled[start:stop, channel] = np.median(prefix[:, channel])
    normalized = (filled - low) / span
    inputs, _ = form_timeseries(normalized, window, normalized.shape[1])
    windows = inputs[start - 1:stop - 1]
    if len(windows) != stop - start:
        raise ValueError("Each scored reading needs a complete model window.")
    outputs = generator.predict(windows, verbose=0)
    return outputs[:, 0, channel] * span[channel] + low[channel]


def errors(actual, estimate):
    residual = np.asarray(estimate) - actual
    return np.mean(np.abs(residual)), np.sqrt(np.mean(residual ** 2))
