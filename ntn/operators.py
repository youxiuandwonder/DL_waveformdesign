"""Physical transmit-window directions and receive shifts on a finite OFDM grid."""

from numbers import Integral

import numpy as np


def _positive_integer(value, name):
    if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def tx_cosine_basis(block_length, oversample=1):
    """Return CP-inclusive log-window directions as [L * factor, (L - 1) // 2].

    Column m - 1 evaluates cos(2π m (sample / factor + 0.5) / L). On
    the base grid the columns span the reflection-even, zero-mean space.
    """
    length = _positive_integer(block_length, "block_length")
    factor = _positive_integer(oversample, "oversample")
    centers = (np.arange(length * factor) / factor + 0.5) / length
    modes = np.arange(1, (length - 1) // 2 + 1)
    return np.cos(2 * np.pi * centers[:, None] * modes)


def tx_window(block_length, coefficients, oversample=1):
    """Return the relative positive window for one global vector of cosine coefficients.

    Short vectors use a prefix of the cosine modes. Normalize the exponentiated
    window to unit mean-square on the base grid, at every sampling factor.
    Multiply this window into the already energy-normalized flat CP synthesis.
    """
    basis = tx_cosine_basis(block_length, oversample)
    coefficients = np.asarray(coefficients)
    if (coefficients.ndim != 1 or coefficients.size > basis.shape[1]
            or coefficients.dtype.kind not in "iuf" or not np.all(np.isfinite(coefficients))):
        raise ValueError("Expected a finite real coefficient vector within the available modes")

    log_window = basis[:, :coefficients.size] @ coefficients.astype(np.float64)
    base = log_window[::oversample]
    # Subtract a common log-amplitude before exp to keep the base norm bounded.
    relative = log_window - np.max(base)
    rms = np.sqrt(np.mean(np.exp(2 * relative[::oversample])))
    with np.errstate(over="ignore", under="ignore"):
        window = np.exp(relative - np.log(rms))
    if not np.all(np.isfinite(window) & (window > 0)):
        raise ValueError("Window amplitudes exceed the positive float64 range")
    return window


def rx_shift_offsets(blocks, active):
    """Return source-minus-output offsets in receive dictionary order.

    The block axis wraps nowhere. The carrier axis follows the supplied order of
    active bins, so adjacent entries may be separated by more than one DFT bin.
    """
    blocks = _positive_integer(blocks, "blocks")
    active = tuple(active)
    if (not active or any(not isinstance(bin_, Integral) or isinstance(bin_, bool) for bin_ in active)
            or len(active) != len(set(active))):
        raise ValueError("active must contain distinct integer bin indices")
    bins = len(active)
    offsets = (
        (dt, df)
        for dt in range(1 - blocks, blocks)
        for df in range(1 - bins, bins)
    )
    # Expand by grid radius, then prefer frequency-only, time-only, and mixed.
    return tuple(sorted(offsets, key=lambda pair: (
        max(abs(pair[0]), abs(pair[1])),
        abs(pair[0]) + abs(pair[1]),
        abs(pair[0]), abs(pair[1]), -pair[0], -pair[1],
    )))


def rx_shift_basis(blocks, active):
    """Return [K, d, d] real unit-weight readout matrices, in rx_shift_offsets order.

    Grid vectors are flattened in block-major order, with d = blocks * len(active).
    Given complex coefficients b of shape [K, d], use sum_k diag(b[k]) @ B_k.
    """
    blocks = _positive_integer(blocks, "blocks")
    active = tuple(active)
    offsets = rx_shift_offsets(blocks, active)
    bins = len(active)
    dimension = blocks * bins
    grid = np.arange(dimension).reshape(blocks, bins)
    atoms = np.zeros((len(offsets), dimension, dimension))
    for k, (dt, df) in enumerate(offsets):
        rows = grid[max(0, -dt):min(blocks, blocks - dt),
                    max(0, -df):min(bins, bins - df)].ravel()
        cols = rows + dt * bins + df
        atoms[k, rows, cols] = 1
    return atoms
