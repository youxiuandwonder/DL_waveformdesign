"""Receiver observation supports and constrained complex linear MMSE."""

from numbers import Integral

import numpy as np


def receiver_support(blocks, active, cap, causal=False):
    """Return a tuple of allowed observation indices for each block-major row.

    Frequency distance is measured in the order of ``active``. There is no
    wrapping at grid edges. Causal support excludes later observation blocks.
    """
    if not isinstance(blocks, Integral) or isinstance(blocks, bool) or blocks < 1:
        raise ValueError("blocks must be a positive integer")
    active = tuple(active)
    if not active or len(set(active)) != len(active):
        raise ValueError("Expected distinct active indices")
    if isinstance(cap, Integral) and not isinstance(cap, bool):
        cap = f"R{cap}"
    count = len(active)
    limits = {
        "R0": (0, 0), "R1": (0, 1), "R2": (0, count - 1),
        "R3": (1, 1), "R4": (1, count - 1), "R5": (blocks - 1, count - 1),
    }
    if cap not in limits:
        raise ValueError("cap must be one of R0 through R5")
    time_radius, frequency_radius = limits[cap]
    grid = np.arange(blocks * count).reshape(blocks, count)
    return tuple(
        grid[
            max(0, block - time_radius):min(blocks, block + (0 if causal else time_radius) + 1),
            max(0, carrier - frequency_radius):min(count, carrier + frequency_radius + 1),
        ].ravel()
        for block in range(blocks) for carrier in range(count)
    )


def support_latency(supports, active):
    """Maximum future observation lookahead in blocks beyond the target block."""
    count = len(tuple(active))
    return max(int(np.max(np.asarray(columns) // count)) - row // count
               for row, columns in enumerate(supports))


def _covariance(value, size, name):
    array = np.asarray(value, dtype=np.complex128)
    if (array.shape != (size, size) or not np.all(np.isfinite(array))
            or not np.allclose(array, array.conj().T, atol=1e-12, rtol=1e-10)):
        raise ValueError(f"{name} must be a finite Hermitian observation covariance")
    return (array + array.conj().T) / 2


def fit_lmmse(H, noise_cov, supports, model_error_cov=None):
    """Fit B for unit-covariance symbols and additive observation errors.

    Each row solves the covariance subproblem on that row's permitted columns.
    ``model_error_cov`` can supply the linearized additive covariance from a
    pilot fit. Its statistical approximation is determined by the caller.
    """
    H = np.asarray(H, dtype=np.complex128)
    supports = tuple(supports)
    if H.ndim != 2 or not H.size or not np.all(np.isfinite(H)) or len(supports) != H.shape[1]:
        raise ValueError("Expected a finite observations-by-symbols H and one support per symbol")
    observations, symbols = H.shape
    covariance = H @ H.conj().T + _covariance(noise_cov, observations, "noise_cov")
    if model_error_cov is not None:
        covariance += _covariance(model_error_cov, observations, "model_error_cov")
    groups = {}
    for row, columns in enumerate(supports):
        indices = np.asarray(columns)
        if (indices.ndim != 1 or not indices.size or indices.dtype.kind not in "iu"
                or np.any((indices < 0) | (indices >= observations)) or len(set(indices)) != len(indices)):
            raise ValueError("Each row needs distinct valid observation indices")
        groups.setdefault(tuple(indices), []).append(row)

    result = np.zeros((symbols, observations), dtype=np.complex128)
    for columns, rows in groups.items():
        system = covariance[np.ix_(columns, columns)]
        cross = H[np.ix_(columns, rows)]
        try:
            solved = np.linalg.solve(system, cross)
        except np.linalg.LinAlgError:
            solved = np.linalg.pinv(system, hermitian=True) @ cross
        result[np.ix_(rows, columns)] = solved.conj().T
    return result
