"""Fit nested TX and RX dictionaries to development-channel E4 operators."""

from dataclasses import dataclass
from operator import index

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class DictionaryPair:
    """Directions and atoms for all K, ordered from the first to the last.

    Slice TX as ``tx_directions[:, :k]`` and RX as ``rx_atoms[:k]``. TX
    columns are real directions in the full cosine-coefficient coordinates.
    RX atoms are output-by-input. For row-specific complex coefficients
    ``b`` of shape ``(k, d)``, combine with ``einsum('kr,krc->rc', b, atoms)``.
    The optional orders give the original TX coordinate and RX shift indices.
    """

    tx_directions: NDArray[np.float64]
    rx_atoms: NDArray[np.complex128]
    tx_coordinate_order: tuple[int, ...] | None = None
    rx_shift_order: tuple[int, ...] | None = None


def _finite_array(values: ArrayLike, name: str, ndim: int, *, real: bool = False):
    array = np.asarray(values)
    if array.ndim != ndim or not array.size:
        raise ValueError(f"{name} must be a nonempty {ndim}-D array")
    if array.dtype.kind not in ("iuf" if real else "iufc"):
        raise ValueError(f"{name} must contain {'real' if real else 'numeric'} values")
    with np.errstate(over="ignore", invalid="ignore"):
        array = array.astype(np.float64 if real else np.complex128, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values in the working dtype")
    return array


def _scale_samples(samples):
    # A common scale preserves the fit and prevents overflow in energy scores.
    scale = max(np.max(np.abs(samples.real)), np.max(np.abs(samples.imag)))
    if not scale:
        return samples
    if np.iscomplexobj(samples):
        # Real division also works for subnormal scales whose reciprocal overflows.
        return samples.real / scale + 1j * (samples.imag / scale)
    return samples / scale


def _orthogonal_rows(initial, count):
    """Complete orthonormal rows by projecting axes in coordinate order."""
    filled, width = initial.shape
    rows = np.empty((count, width), dtype=initial.dtype)
    rows[:filled] = initial
    for coordinate in range(width):
        if filled == count:
            break
        axis = np.zeros(width, dtype=initial.dtype)
        axis[coordinate] = 1
        previous = rows[:filled]
        for _ in range(2):
            axis -= (axis @ previous.conj().T) @ previous
        norm = np.linalg.norm(axis)
        if norm > 16 * np.finfo(np.float64).eps:
            rows[filled] = axis / norm
            filled += 1
    if filled != count:
        raise np.linalg.LinAlgError("could not complete the orthonormal basis")
    return rows


def _principal_rows(samples, count):
    """Return leading uncentered right singular rows in the sample orientation."""
    _, singular, right = np.linalg.svd(samples, full_matrices=False)
    tolerance = max(samples.shape) * np.finfo(np.float64).eps * singular[0]
    rank = min(count, np.count_nonzero(singular > tolerance))
    learned = right[:rank]
    for row in learned:
        pivot = row[np.argmax(np.abs(row))]
        row *= np.conj(pivot) / abs(pivot)
    return _orthogonal_rows(learned, count)


def _free_tx(samples, count):
    """Greedily improve worst-channel squared residual via weighted PCA."""
    width = samples.shape[1]
    directions = np.empty((count, width), dtype=samples.dtype)
    for step in range(count):
        complement = _orthogonal_rows(directions[:step], width)[step:]
        residual = samples @ complement.T
        direction = _principal_rows(residual, 1)[0]
        energy = np.sum(residual**2, axis=1)
        best = direction
        best_loss = np.max(energy - (residual @ direction) ** 2)
        for _ in range(8):
            losses = np.maximum(energy - (residual @ direction) ** 2, 0)
            worst = np.max(losses)
            if worst <= np.finfo(np.float64).eps * np.max(energy):
                break
            weights = 1 + 8 * (losses / worst) ** 4
            proposal = _principal_rows(residual * np.sqrt(weights[:, None]), 1)[0]
            if direction @ proposal < 0:
                proposal *= -1
            # Search between the two weighted solves as well. The worst-channel
            # residual can be smaller between their individual optima.
            for fraction in (0.25, 0.5, 0.75, 1.0):
                trial = (1 - fraction) * direction + fraction * proposal
                trial /= np.linalg.norm(trial)
                loss = np.max(energy - (residual @ trial) ** 2)
                if loss < best_loss:
                    best, best_loss = trial, loss
            direction = proposal
        directions[step] = best @ complement
    return directions.T.copy()


def _structured_rx_order(samples, shifts):
    """Order shifts by rowwise captured training energy, with identity first."""
    scores = np.empty(len(shifts), dtype=np.float64)
    for j, shift in enumerate(shifts):
        # Normalize each nonzero row because the downstream coefficients are
        # independent per row. Boundary rows contribute zero captured energy.
        scales = np.maximum(np.max(np.abs(shift.real), axis=1), np.max(np.abs(shift.imag), axis=1))
        unit_rows = np.zeros_like(shift)
        nonzero = scales > 0
        unit_rows.real[nonzero] = shift.real[nonzero] / scales[nonzero, None]
        unit_rows.imag[nonzero] = shift.imag[nonzero] / scales[nonzero, None]
        unit_rows[nonzero] /= np.linalg.norm(unit_rows[nonzero], axis=1, keepdims=True)
        projection = np.einsum("nrc,rc->nr", samples, unit_rows.conj())
        scores[j] = np.sum(np.abs(projection) ** 2)
    order = np.argsort(-scores, kind="stable").tolist()
    identity = np.eye(shifts.shape[1])
    for j, shift in enumerate(shifts):
        if np.array_equal(shift, identity):
            order.remove(j)
            order.insert(0, j)
            break
    return order


def fit_dictionaries(
    tx_training: ArrayLike,
    rx_training: ArrayLike,
    physical_rx: ArrayLike,
    *,
    max_k: int,
) -> dict[str, DictionaryPair]:
    """Fit physical, PCA, structured and free dictionary pairs.

    Pass real full TX cosine coefficients ``(N,M)`` (typically ``M=9``),
    complex unconstrained RX matrices ``(N,d,d)`` from the same E4 development
    channels and physical RX shifts ``(J,d,d)`` in their registered order.
    All samples have equal initial weight. The function uses these arrays only
    and performs no I/O. The common dimension is ``1 <= max_k <= min(M,J,d)``.

    * Physical takes TX coordinate axes and RX shifts in their supplied order.
    * PCA takes uncentered TX and vectorized RX principal directions. RX PCA
      learns whole matrix atoms with scalar sample coefficients in the fit.
    * Structured sorts TX coordinates by total squared magnitude and RX shifts
      by captured training energy with rowwise coefficients. Identity goes
      first when present. Equal energies preserve the physical order. Distinct
      shifts have disjoint support, so their rowwise energy scores are additive.
    * Free TX takes unrestricted orthonormal directions using a greedy,
      reweighted minimax heuristic. Free RX uses independent uncentered right
      singular rows for each output row. Its prefixes minimize the summed
      squared Frobenius residual over development samples in the rowwise rank
      class. A prefix permits up to K independent directions per output row.

    Numerical rank deficits are completed with projected coordinate axes so
    every requested prefix is available. Singular-vector phases are fixed by
    the largest entry. With repeated positive singular values the preferred
    basis within the tied space is nonunique and follows the NumPy SVD backend.
    """
    if isinstance(max_k, (bool, np.bool_)):
        raise ValueError("max_k must be a positive integer")
    try:
        count = index(max_k)
    except TypeError as exc:
        raise ValueError("max_k must be a positive integer") from exc
    tx = _finite_array(tx_training, "tx_training", 2, real=True)
    rx = _finite_array(rx_training, "rx_training", 3)
    shifts = _finite_array(physical_rx, "physical_rx", 3)
    samples, width = tx.shape
    dimension = rx.shape[1]
    if rx.shape != (samples, dimension, dimension):
        raise ValueError("rx_training must contain one square matrix per TX training vector")
    if shifts.shape[1:] != (dimension, dimension):
        raise ValueError("physical_rx must have the same matrix shape as rx_training")
    available = min(width, len(shifts), dimension)
    if not 1 <= count <= available:
        raise ValueError(f"max_k must be between 1 and {available}, inclusive")

    tx = _scale_samples(tx)
    rx = _scale_samples(rx)
    tx_axes = np.eye(width)
    physical_order = tuple(range(count))
    tx_order = np.argsort(-np.sum(tx**2, axis=0), kind="stable")[:count].tolist()
    rx_order = _structured_rx_order(rx, shifts)[:count]
    free_rx = np.empty((count, dimension, dimension), dtype=np.complex128)
    for row in range(dimension):
        free_rx[:, row] = _principal_rows(rx[:, row, :], count)
    return {
        "physical": DictionaryPair(
            tx_axes[:, :count].copy(), shifts[:count].copy(), physical_order, physical_order
        ),
        "pca": DictionaryPair(
            _principal_rows(tx, count).T.copy(),
            _principal_rows(rx.reshape(samples, -1), count).reshape(count, dimension, dimension),
        ),
        "structured": DictionaryPair(
            tx_axes[:, tx_order], shifts[rx_order], tuple(tx_order), tuple(rx_order)
        ),
        "free": DictionaryPair(_free_tx(tx, count), free_rx),
    }
