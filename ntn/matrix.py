"""Dense diagnostics for complex-linear time-frequency links and receivers."""

from collections.abc import Callable
from dataclasses import dataclass
from operator import index

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class MatrixPartition:
    """Components in output-by-input order, with energy summed over inputs.

    Each input cell is assumed mutually uncorrelated, zero mean, and of unit
    variance. Under this assumption each component's output energy is the sum
    of its squared-magnitude entries in each row. The energy vectors follow
    the matrix row order, and the scalar properties sum over all output cells.
    """

    desired: NDArray[np.complex128]
    ici: NDArray[np.complex128]
    isi: NDArray[np.complex128]
    signal_energy_per_output: NDArray[np.float64]
    ici_energy_per_output: NDArray[np.float64]
    isi_energy_per_output: NDArray[np.float64]

    @property
    def interference_energy_per_output(self) -> NDArray[np.float64]:
        return self.ici_energy_per_output + self.isi_energy_per_output

    @property
    def signal_energy(self) -> float:
        return float(self.signal_energy_per_output.sum())

    @property
    def ici_energy(self) -> float:
        return float(self.ici_energy_per_output.sum())

    @property
    def isi_energy(self) -> float:
        return float(self.isi_energy_per_output.sum())

    @property
    def interference_energy(self) -> float:
        return self.ici_energy + self.isi_energy


@dataclass(frozen=True)
class NoiseDiagnostics:
    """Covariance, per-output variance, and dimensionless noise enhancement."""

    covariance: NDArray[np.complex128]
    output_variance: NDArray[np.float64]
    noise_enhancement: NDArray[np.float64]
    reference_variance: float

    @property
    def mean_noise_enhancement(self) -> float:
        return float(self.noise_enhancement.mean())


def _positive_size(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer")
    try:
        size = index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if size <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return size


def _complex_array(values: ArrayLike, name: str, ndim: int) -> NDArray[np.complex128]:
    array = np.asarray(values)
    if array.ndim != ndim or not array.size:
        raise ValueError(f"{name} must be a nonempty {ndim}-D array")
    if array.dtype.kind not in "buifc":
        raise ValueError(f"{name} must have a numeric dtype")
    with np.errstate(over="ignore", invalid="ignore"):
        array = array.astype(np.complex128, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite complex128 values")
    return array


def _real_scalar(value: float, name: str) -> float:
    array = np.asarray(value)
    if array.ndim != 0 or array.dtype.kind not in "uif":
        raise ValueError(f"{name} must be a finite real scalar")
    result = float(array)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be a finite real scalar")
    return result


def probe(
    operator: Callable[[NDArray[np.complex128]], ArrayLike], input_size: int
) -> NDArray[np.complex128]:
    """Return the dense matrix of a complex-linear vector-to-vector operator.

    Column j is the response to the 1-D complex128 unit vector e_j. The
    operator must return a finite, fixed-length 1-D numeric vector per call.
    Arrange any grid or sample axes inside the caller before returning a vector.
    Complex linearity is assumed. In particular, compare against a direct call
    with a general complex vector to detect an affine or conjugate-linear path.
    """
    input_size = _positive_size(input_size, "input_size")
    basis = np.zeros(input_size, dtype=np.complex128)
    basis[0] = 1
    first = _complex_array(operator(basis), "operator output at column 0", ndim=1)
    matrix = np.empty((first.size, input_size), dtype=np.complex128)
    matrix[:, 0] = first
    output_shape = first.shape
    for column in range(1, input_size):
        basis = np.zeros(input_size, dtype=np.complex128)
        basis[column] = 1
        result = _complex_array(operator(basis), f"operator output at column {column}", ndim=1)
        if result.shape != output_shape:
            raise ValueError(
                f"operator output at column {column} has shape {result.shape}, "
                f"expected {output_shape}"
            )
        matrix[:, column] = result
    return matrix


def _row_energy(matrix: NDArray[np.complex128]) -> NDArray[np.float64]:
    return np.sum(matrix.real**2 + matrix.imag**2, axis=1)


def partition(
    matrix: ArrayLike,
    input_symbols: int,
    input_bins: int,
    output_symbols: int | None = None,
    output_bins: int | None = None,
) -> MatrixPartition:
    """Partition an output-by-input operator on symbol-major grids.

    Flat index ``symbol * bins + bin`` uses the bin count of its own side.
    Input and output indices start at the same symbol and bin origins. Each
    omitted output dimension defaults to the corresponding input dimension.
    An entry is desired if both indices agree, ICI if only its symbol agrees,
    and ISI if its symbols differ, including entries with different bins.
    """
    input_symbols = _positive_size(input_symbols, "input_symbols")
    input_bins = _positive_size(input_bins, "input_bins")
    if output_symbols is None:
        output_symbols = input_symbols
    if output_bins is None:
        output_bins = input_bins
    output_symbols = _positive_size(output_symbols, "output_symbols")
    output_bins = _positive_size(output_bins, "output_bins")
    matrix = _complex_array(matrix, "matrix", ndim=2)
    expected = (output_symbols * output_bins, input_symbols * input_bins)
    if matrix.shape != expected:
        raise ValueError(f"matrix has shape {matrix.shape}, expected {expected}")

    in_symbol, in_bin = np.divmod(np.arange(expected[1]), input_bins)
    out_symbol, out_bin = np.divmod(np.arange(expected[0]), output_bins)
    same_symbol = out_symbol[:, None] == in_symbol[None, :]
    same_bin = out_bin[:, None] == in_bin[None, :]
    desired = np.where(same_symbol & same_bin, matrix, 0)
    ici = np.where(same_symbol & ~same_bin, matrix, 0)
    isi = np.where(~same_symbol, matrix, 0)
    with np.errstate(over="ignore", invalid="ignore"):
        signal_energy = _row_energy(desired)
        ici_energy = _row_energy(ici)
        isi_energy = _row_energy(isi)
        total_energy = signal_energy.sum() + ici_energy.sum() + isi_energy.sum()
    if not np.isfinite(total_energy):
        raise ValueError("matrix energy must be finite in float64")
    return MatrixPartition(desired, ici, isi, signal_energy, ici_energy, isi_energy)


def noise_covariance(
    receive_matrix: ArrayLike, noise_var: float = 1.0, *, reference_norm: float = 1.0
) -> NoiseDiagnostics:
    """Propagate proper complex white time noise through ``W = receive_matrix``.

    The sample variance ``noise_var`` is E[|n|²], with half that variance in
    each real quadrature. Rows of W are outputs and columns are time samples,
    so the covariance is ``noise_var * W @ W.conj().T``. Enhancement is each
    squared row norm divided by ``reference_norm**2``. For positive noise it
    equals output variance divided by the reference variance, where the
    reference is a receiver row of the declared L2 norm. The row-norm ratio
    also applies at zero noise. This diagnostic depends only on the receiver.
    """
    receive_matrix = _complex_array(receive_matrix, "receive_matrix", ndim=2)
    noise_var = _real_scalar(noise_var, "noise_var")
    reference_norm = _real_scalar(reference_norm, "reference_norm")
    if noise_var < 0:
        raise ValueError("noise_var must be nonnegative")
    if reference_norm <= 0:
        raise ValueError("reference_norm must be positive")

    reference_power_gain = reference_norm * reference_norm
    reference_variance = noise_var * reference_power_gain
    if not np.isfinite(reference_power_gain) or reference_power_gain == 0:
        raise ValueError("squared reference_norm must be positive and finite in float64")
    if not np.isfinite(reference_variance) or (noise_var > 0 and reference_variance == 0):
        raise ValueError("reference variance must be representable in float64")

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        gram = receive_matrix @ receive_matrix.conj().T
        covariance = noise_var * gram
        enhancement = gram.diagonal().real / reference_power_gain
    if not np.isfinite(covariance).all() or not np.isfinite(enhancement).all():
        raise ValueError("noise covariance and enhancement must be finite in float64")
    output_variance = covariance.diagonal().real.copy()
    return NoiseDiagnostics(covariance, output_variance, enhancement, reference_variance)
