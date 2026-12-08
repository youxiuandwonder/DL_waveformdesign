"""Energy-matched transmit synthesis for the fixed block-major OFDM grid."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from numbers import Integral

import numpy as np

from ntn.operators import tx_window


DEPLOYED_WINDOW = (-0.10, 0.0, 0.0, 0.0)
FAMILIES = {
    "T0": "Upstream flat CP-OFDM",
    "T1": "CP-inclusive cosine amplitude window",
    "T2": "Sample phase diagonal",
    "T3": "Block-local carrier phase diagonal",
    "T4": "Adjacent complex Givens layers",
    "T5": "Carrier phase, Givens and permutation product",
    "T6": "Positive carrier allocation and local couplings",
    "T7": "Low-rank subspace change",
    "T8": "Full complex synthesis",
}


def _finite(value, name, *, real=False):
    array = np.asarray(value)
    if array.dtype.kind not in ("iuf" if real else "iufc") or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite {'real' if real else 'numeric'} values")
    return array.astype(np.float64 if real else np.complex128, copy=False)


def _shape(shape):
    if len(shape) != 2 or any(not isinstance(v, Integral) or isinstance(v, bool) or v < 1 for v in shape):
        raise ValueError("Expected a positive matrix shape (N, d)")
    return tuple(shape)


def _unit_fro(matrix):
    peak = max(np.max(np.abs(matrix.real)), np.max(np.abs(matrix.imag)))
    if peak == 0:
        raise ValueError("Cannot energy-normalize a zero matrix")
    # Divide the real arrays separately so a subnormal peak needs no reciprocal.
    scaled = matrix.real / peak + 1j * (matrix.imag / peak)
    norm = np.linalg.norm(scaled.ravel())
    return scaled / norm, float(peak) * float(norm)


def normalize_candidate(matrix, g0):
    """Project a nonzero finite complex matrix onto the G0 Frobenius sphere."""
    base = _finite(g0, "g0")
    raw = _finite(matrix, "matrix")
    if raw.shape != _shape(base.shape):
        raise ValueError("Candidate synthesis must have the same shape as g0")
    _, target = _unit_fro(base)
    if not np.isfinite(target):
        raise ValueError("g0 norm must be representable in float64")
    return _unit_fro(raw)[0] * target


def pack_dense(matrix):
    """Pack the complete ambient coordinates: all C-order real, then imaginary entries."""
    matrix = _finite(matrix, "matrix")
    _shape(matrix.shape)
    return np.concatenate((matrix.real.ravel(), matrix.imag.ravel()))


def unpack_dense(coordinates, shape):
    """Invert pack_dense for the supplied sample/payload shape."""
    shape = _shape(shape)
    coordinates = _finite(coordinates, "coordinates", real=True)
    size = shape[0] * shape[1]
    if coordinates.shape != (2 * size,):
        raise ValueError(f"Expected {2 * size} real ambient coordinates")
    return (coordinates[:size] + 1j * coordinates[size:]).reshape(shape)


def canonical_direction(index, shape):
    """Return unit entry E[r,c] or 1j*E[r,c] for a canonical real coordinate index."""
    shape = _shape(shape)
    size = shape[0] * shape[1]
    if not isinstance(index, Integral) or isinstance(index, bool) or not 0 <= index < 2 * size:
        raise ValueError(f"Canonical index must be in [0, {2 * size})")
    direction = np.zeros(shape, dtype=complex)
    direction.flat[index % size] = 1 if index < size else 1j
    return direction


def _by_block(value, blocks, width, name, *, real=True):
    array = _finite(value, name, real=real)
    if array.shape == (width,):
        return np.broadcast_to(array, (blocks, width))
    if array.shape != (blocks, width):
        raise ValueError(f"{name} must have shape ({width},) or ({blocks}, {width})")
    return array


def _permutation(value, width):
    array = np.asarray(value)
    if (array.shape != (width,) or array.dtype.kind not in "iu"
            or not np.array_equal(np.sort(array), np.arange(width))):
        raise ValueError("permutation must contain each zero-based carrier position once")
    return array.astype(np.intp)


def _givens_factors(angles, phases, width):
    angles = tuple(angles)
    phases = tuple(np.zeros_like(layer) for layer in angles) if phases is None else tuple(phases)
    if len(angles) != len(phases):
        raise ValueError("angles and phases must specify the same number of layers")
    for layer, (angle, phase) in enumerate(zip(angles, phases)):
        start = layer % 2
        left = np.arange(start, width - 1, 2)
        angle = _finite(angle, "angles", real=True)
        phase = _finite(phase, "phases", real=True)
        if angle.shape != left.shape or phase.shape != left.shape:
            raise ValueError(f"Layer {layer} requires {left.size} angles and phases")
        yield "givens", (left, np.cos(angle), np.sin(angle) * np.exp(1j * phase))


def _apply_grid(grid, factors, *, transpose=False):
    """Apply to (block, carrier, batch); transpose reverses factor order, without conjugating."""
    for kind, values in reversed(factors) if transpose else factors:
        if kind == "diag":
            grid = values[..., None] * grid
        elif kind == "permute":
            grid = grid[:, np.argsort(values) if transpose else values]
        elif kind == "givens":
            left, cosine, sine = values
            right = left + 1
            lower = -sine.conj()
            upper = sine
            if transpose:
                lower, upper = upper, lower
            updated = grid.copy()
            updated[:, left] = cosine[:, None] * grid[:, left] + upper[:, None] * grid[:, right]
            updated[:, right] = lower[:, None] * grid[:, left] + cosine[:, None] * grid[:, right]
            grid = updated
        elif kind == "band":
            gains, upper, lower = values
            if transpose:
                lower, upper = upper, lower
            updated = gains[..., None] * grid
            updated[:, :-1] += upper[..., None] * grid[:, 1:]
            updated[:, 1:] += lower[..., None] * grid[:, :-1]
            grid = updated
    return grid


def _right_transform(g0, factors, blocks, width):
    # Transpose makes each sample row an independent batch of right-factor inputs.
    return _apply_grid(g0.T.reshape(blocks, width, -1), factors, transpose=True).reshape(g0.T.shape).T


def _t7_matrix(g0, structure, blocks, parameters):
    active = tuple(structure.active)
    n, cp, length = structure.n, structure.cp, structure.length
    width = len(active)
    limit = max(1, width // 4)
    edited = g0.copy()
    if "replacements" in parameters:
        if set(parameters) - {"replacements", "available_bins"}:
            raise ValueError("Select either inactive-bin replacements or CP-local edits")
        replacements = parameters["replacements"]
        available = tuple(parameters.get("available_bins", (
            bin_ for bin_ in range(min(active), max(active) + 1)
            if bin_ != 0 and bin_ not in active
        )))
        if (not isinstance(replacements, Mapping) or not set(replacements).issubset(active)
                or any(not isinstance(bin_, Integral) or isinstance(bin_, bool) for bin_ in replacements)
                or len(replacements) > limit):
            raise ValueError(f"replacements must map at most {limit} active bins to inactive bins")
        destinations = tuple(replacements.values())
        if (any(not isinstance(bin_, Integral) or isinstance(bin_, bool) for bin_ in available)
                or any(not isinstance(bin_, Integral) or isinstance(bin_, bool) for bin_ in destinations)
                or len(set(destinations)) != len(destinations)
                or any(bin_ not in available or bin_ % n in {item % n for item in active}
                       or not -(n // 2) <= bin_ < (n + 1) // 2 or bin_ == 0 for bin_ in destinations)):
            raise ValueError("Replacement bins must be distinct, approved, inactive, signed and non-DC")
        indices = np.arange(-cp, n)
        for source, destination in replacements.items():
            column = active.index(source)
            # Shift the supplied upstream CP column; this preserves its normalization.
            shift = np.exp(2j * np.pi * (destination - source) * indices / n)
            for block in range(blocks):
                rows = slice(block * length, (block + 1) * length)
                edited[rows, block * width + column] *= shift
        return edited

    rows = np.asarray(parameters.get("cp_offsets", ()), dtype=object)
    columns = np.asarray(parameters.get("columns", ()), dtype=object)
    coefficients = _finite(parameters.get("coefficients", ()), "coefficients")
    if (rows.ndim != 1 or rows.shape != columns.shape or rows.shape != coefficients.shape
            or rows.size > limit or any(not isinstance(v, Integral) or isinstance(v, bool)
                                       for v in (*rows, *columns))
            or any(not 0 <= v < cp for v in rows) or any(not 0 <= v < width for v in columns)
            or len(set(zip(rows, columns))) != rows.size):
        raise ValueError(f"Use up to {limit} distinct CP-offset/carrier-column pairs within each block")
    if np.linalg.norm(coefficients) > 0.25:
        raise ValueError("CP-local coefficient norm must be at most 0.25")
    if rows.size:
        rows = rows.astype(np.intp)
        columns = columns.astype(np.intp)
        for block in range(blocks):
            region = g0[block * length:(block + 1) * length, block * width:(block + 1) * width]
            edited[block * length + rows, block * width + columns] += (
                np.linalg.norm(region, "fro") * coefficients
            )
    return edited


@dataclass(frozen=True)
class PreparedCandidate:
    """Structured factors plus an optional lazy dense matrix for simulation."""

    family: str
    _g0: np.ndarray
    _blocks: int
    _width: int
    _factors: tuple = ()
    _samples: np.ndarray | None = None
    _scale: float = 1.0
    _dense: np.ndarray | None = None

    @cached_property
    def matrix(self):
        if self._dense is not None:
            return self._dense
        matrix = self._g0
        if self._factors:
            matrix = _right_transform(matrix, self._factors, self._blocks, self._width)
        if self._samples is not None:
            matrix = self._samples[:, None] * matrix
        return matrix * self._scale if self._scale != 1 else matrix

    def apply(self, symbols, upstream_transmit=None):
        """Use a flat-G0 upstream callback on a transformed (block, carrier) grid for T0–T6."""
        symbols = _finite(symbols, "symbols")
        shape = (self._blocks, self._width)
        if symbols.shape not in (shape, (shape[0] * shape[1],)):
            raise ValueError(f"Expected symbols of shape {shape} or its flattened equivalent")
        if upstream_transmit is None or self._dense is not None:
            return self.matrix @ symbols.ravel()
        grid = _apply_grid(symbols.reshape(*shape, 1), self._factors)[..., 0]
        samples = _finite(upstream_transmit(grid), "upstream samples")
        if samples.shape != (self._g0.shape[0],):
            raise ValueError("The upstream callback must return one flat sample frame")
        if self._samples is not None:
            samples = samples * self._samples
        return self._scale * samples


def prepare_candidate(family, g0, structure, blocks, parameters=None):
    """Prepare a T0–T8 operation from keyword-like physical coefficients."""
    family = str(family).upper()
    keys = {
        "T0": (), "T1": ("coefficients", "deployed"), "T2": ("phases",), "T3": ("phases",),
        "T4": ("angles", "phases"), "T5": ("angles", "phases", "carrier_phases", "permutation"),
        "T6": ("log_gains", "couplings", "reverse_couplings"),
        "T7": ("cp_offsets", "columns", "coefficients", "replacements", "available_bins"),
        "T8": ("direction", "step", "matrix"),
    }
    if family not in keys:
        raise ValueError(f"Unknown transmitter family {family}")
    parameters = {} if parameters is None else parameters
    if not isinstance(parameters, Mapping) or set(parameters) - set(keys[family]):
        raise ValueError(f"{family} accepts only parameters {keys[family]}")
    if not isinstance(blocks, Integral) or isinstance(blocks, bool) or blocks < 1:
        raise ValueError("blocks must be a positive integer")
    width, length = len(structure.active), structure.length
    g0 = _finite(g0, "g0")
    if g0.shape != _shape((blocks * length, blocks * width)) or not np.any(g0):
        raise ValueError("g0 must be nonzero with the supplied sample and payload dimensions")

    factors, samples, scale, dense = (), None, 1.0, None
    if family == "T1":
        deployed = parameters.get("deployed", False)
        if not isinstance(deployed, (bool, np.bool_)) or (deployed and "coefficients" in parameters):
            raise ValueError("Use deployed=True or explicit coefficients")
        coefficients = _finite(DEPLOYED_WINDOW if deployed else parameters.get("coefficients", ()),
                               "coefficients", real=True)
        if coefficients.ndim != 1 or coefficients.size > 4 or np.any(np.abs(coefficients) > 0.15):
            raise ValueError("Use a prefix of up to four cosine coefficients within ±0.15")
        if coefficients.size <= (length - 1) // 2:
            window = tx_window(length, coefficients)
        else:
            # The original four modes remain defined on short grids, where they alias.
            centers = (np.arange(length) + 0.5) / length
            modes = np.arange(1, coefficients.size + 1)
            window = np.exp(np.cos(2 * np.pi * centers[:, None] * modes) @ coefficients)
            window /= np.sqrt(np.mean(window**2))
        samples = np.tile(window, blocks)
        scale = np.linalg.norm(g0.ravel()) / np.linalg.norm(samples * np.linalg.norm(g0, axis=1))
    elif family == "T2":
        phases = _by_block(parameters.get("phases", np.zeros(length)), blocks, length, "phases")
        samples = np.exp(1j * phases.ravel())
    elif family == "T3":
        phases = _by_block(parameters.get("phases", np.zeros(width)), blocks, width, "phases")
        factors = (("diag", np.exp(1j * phases)),)
    elif family in ("T4", "T5"):
        factors = tuple(_givens_factors(parameters.get("angles", ()), parameters.get("phases"), width))
        if family == "T5":
            phases = _by_block(parameters.get("carrier_phases", np.zeros(width)), blocks, width, "carrier_phases")
            factors = (("diag", np.exp(1j * phases)),) + factors
            if "permutation" in parameters:
                factors += (("permute", _permutation(parameters["permutation"], width)),)
    elif family == "T6":
        log_gains = _by_block(parameters.get("log_gains", np.zeros(width)), blocks, width, "log_gains")
        upper = _by_block(parameters.get("couplings", np.zeros(width - 1)), blocks, width - 1,
                          "couplings", real=False)
        lower = _by_block(parameters.get("reverse_couplings", np.zeros(width - 1)), blocks, width - 1,
                          "reverse_couplings", real=False)
        with np.errstate(over="ignore", under="ignore"):
            gains = np.exp(log_gains)
        if not np.all(np.isfinite(gains) & (gains > 0)):
            raise ValueError("log_gains must exponentiate to finite positive float64 gains")
        factors = (("band", (gains, upper, lower)),)
        _, target = _unit_fro(g0)
        _, raw_norm = _unit_fro(_finite(_right_transform(g0, factors, blocks, width), "raw synthesis"))
        scale = target / raw_norm
        if not np.isfinite(scale) or scale == 0:
            raise ValueError("Carrier preconditioner exceeds the representable normalization range")
    elif family == "T7":
        if "available_bins" in parameters and "replacements" not in parameters:
            raise ValueError("available_bins requires replacements")
        dense = normalize_candidate(_t7_matrix(g0, structure, blocks, parameters), g0)
    elif family == "T8":
        if "matrix" in parameters and len(parameters) != 1:
            raise ValueError("Supply either an absolute matrix or a local direction and step")
        if "step" in parameters and "direction" not in parameters:
            raise ValueError("step requires a direction")
        raw = parameters.get("matrix", g0)
        if "direction" in parameters:
            direction = _finite(parameters["direction"], "direction")
            step = _finite(parameters.get("step", 1), "step", real=True)
            if direction.shape != g0.shape or step.ndim != 0:
                raise ValueError("Expected a direction matching G0 and one real scalar step")
            raw = g0 + step * direction
        dense = normalize_candidate(raw, g0)
    return PreparedCandidate(family, g0, blocks, width, factors, samples, scale, dense)


def build_candidate(family, g0, structure, blocks, parameters=None):
    """Return the energy-matched matrix for one candidate."""
    return prepare_candidate(family, g0, structure, blocks, parameters).matrix


# Properties are universal guarantees for the indicated family on flat upstream CP G0.
_PROPERTIES = {
    "T0": ("fixed CP synthesis", "identity", True, True, True, True),
    "T1": ("positive sample diagonal", "left N×N nonunitary", False, False, False, True),
    "T2": ("unit-modulus sample diagonal", "left N×N unitary", False, False, False, True),
    "T3": ("block-diagonal carrier phases", "right d×d unitary", True, True, True, True),
    "T4": ("alternating disjoint adjacent complex rotations", "right d×d unitary", True, True, True, True),
    "T5": ("block-local product of phases, rotations and permutation", "right d×d unitary", True, True, True, True),
    "T6": ("block-diagonal tridiagonal carrier allocation", "right d×d nonunitary family", False, False, True, True),
    "T7": ("bounded CP-local edits or low-rank inactive-bin substitution", "additive N×d edit", False, False, False, True),
    "T8": ("unrestricted complex synthesis", "ambient N×d", False, False, False, False),
}


def transmitter_metadata(family, structure, blocks, parameters=None):
    """Describe a family and parameterization without running spectrum or link metrics."""
    family = str(family).upper()
    structure_name, action, covariance, subspace, cp, local = _PROPERTIES[family]
    parameters = {} if parameters is None else parameters
    layers = len(parameters.get("angles", ()))
    width, length = len(structure.active), structure.length
    samples, payload = blocks * length, blocks * width
    execution = {
        "T0": "G0 callback", "T1": "G0 callback + O(N)", "T2": "G0 callback + O(N)",
        "T3": "G0 callback + O(d)", "T4": "G0 callback + O(layers*d)",
        "T5": "G0 callback + O((1+layers)*d)", "T6": "G0 callback + O(d)",
        "T7": "dense O(N*d)", "T8": "dense O(N*d)",
    }
    extra_storage = {
        "T0": 0, "T1": samples, "T2": samples, "T3": payload,
        "T4": 3 * sum(map(len, parameters.get("angles", ()))),
        "T5": payload + width * ("permutation" in parameters) + 3 * sum(map(len, parameters.get("angles", ()))),
        "T6": blocks * (3 * width - 2), "T7": samples * payload, "T8": samples * payload,
    }
    degrees = sum(np.size(parameters[key]) for key in ("coefficients", "carrier_phases", "log_gains")
                  if key in parameters)
    if family in ("T4", "T5"):
        degrees += sum(map(len, parameters.get("angles", ())))
        if parameters.get("phases") is not None:
            degrees += sum(map(len, parameters["phases"]))
    elif "phases" in parameters:
        degrees += np.size(parameters["phases"])
    if family == "T6":
        degrees += 2 * sum(np.size(parameters[key]) for key in ("couplings", "reverse_couplings") if key in parameters)
    if family == "T7" and "coefficients" in parameters:
        degrees *= 2
    if family == "T8":
        degrees = 2 * samples * payload
    return {
        "family": family, "physical_meaning": FAMILIES[family], "structure": structure_name,
        "action": action, "shape": (samples, payload), "layers": layers,
        "real_parameter_dimensions": degrees,
        "discrete_parameters": tuple(key for key in ("deployed", "permutation", "cp_offsets", "columns",
                                                      "replacements", "available_bins") if key in parameters),
        "guarantees_covariance": covariance, "guarantees_subspace": subspace,
        "guarantees_cp_copy": cp, "guarantees_block_local": local,
        "extra_storage_scalar_slots": extra_storage[family],
        "factored_execution_cost": execution[family], "dense_execution_cost": "O(N*d)",
        "factor_preparation_cost": {"T0": "O(N*d) input validation", "T1": "O(N*d) row energies",
                                    "T6": "O(N*d) normalization pass"}.get(family, "O(N*d) input validation"),
        "dense_generation_cost": "O((1+layers)*N*d)" if family in ("T4", "T5") else "O(N*d)",
    }


def audit_candidate(matrix, g0, structure, blocks):
    """Return numerical energy, covariance, rank, CP and block support diagnostics."""
    g0 = _finite(g0, "g0")
    matrix = _finite(matrix, "matrix")
    length, width, cp = structure.length, len(structure.active), structure.cp
    if matrix.shape != g0.shape or matrix.shape != (blocks * length, blocks * width):
        raise ValueError("Expected candidate and G0 matrices matching the block grid")
    target = np.linalg.norm(g0, "fro")
    if target == 0:
        raise ValueError("g0 must have nonzero energy")
    covariance = g0 @ g0.conj().T
    residual = matrix @ matrix.conj().T - covariance
    basis, singular_values, _ = np.linalg.svd(g0, full_matrices=False)
    tolerance = singular_values[0] * max(g0.shape) * np.finfo(float).eps
    rank0 = np.count_nonzero(singular_values > tolerance)
    basis = basis[:, :rank0]
    outside = matrix - basis @ (basis.conj().T @ matrix)
    grid = matrix.reshape(blocks, length, blocks, width)
    cp_mismatch = grid[:, :cp] - grid[:, -cp:] if cp else grid[:, :0]
    cross_block = (np.arange(blocks)[:, None] != np.arange(blocks)[None, :])[:, None, :, None]
    return {
        "relative_energy_error": float(abs(np.linalg.norm(matrix, "fro") ** 2 / target**2 - 1)),
        "relative_covariance_change": float(np.linalg.norm(residual, "fro") / np.linalg.norm(covariance, "fro")),
        "relative_outside_G0_subspace": float(np.linalg.norm(outside, "fro") / target),
        "rank": int(np.linalg.matrix_rank(matrix)), "g0_rank": int(rank0),
        "relative_cp_mismatch": float(np.linalg.norm(cp_mismatch.ravel()) / target),
        "relative_cross_block": float(np.linalg.norm(np.where(cross_block, grid, 0).ravel()) / target),
    }


@dataclass(frozen=True)
class Candidate:
    id: str
    name: str
    family: str
    matrix: np.ndarray
    parameters: dict
    metadata: dict


def _bank_parameters(family, index, rng, structure, blocks, shape):
    width, length = len(structure.active), structure.length
    amplitude = (0.10, 0.25, 0.45, 0.65)[index % 4]
    if family == "T1":
        return {"deployed": True} if index == 0 else {"coefficients": rng.uniform(-0.12, 0.12, 4)}
    if family in ("T2", "T3"):
        return {"phases": rng.uniform(-amplitude, amplitude, (blocks, length if family == "T2" else width))}
    if family in ("T4", "T5"):
        count = 1 + index % 3
        widths = [(width - layer % 2) // 2 for layer in range(count)]
        parameters = {"angles": tuple(rng.uniform(-amplitude, amplitude, k) for k in widths),
                      "phases": tuple(rng.uniform(-np.pi, np.pi, k) for k in widths)}
        if family == "T5":
            parameters["carrier_phases"] = rng.uniform(-amplitude, amplitude, width)
            if index % 2:
                parameters["permutation"] = rng.permutation(width)
        return parameters
    if family == "T6":
        local = amplitude / 3 * (rng.uniform(-1, 1, width - 1) + 1j * rng.uniform(-1, 1, width - 1))
        return {"log_gains": rng.uniform(-amplitude, amplitude, width), "couplings": local,
                "reverse_couplings": -0.5 * local.conj()}
    if family == "T7":
        active = tuple(structure.active)
        vacant = [bin_ for bin_ in range(min(active), max(active) + 1) if bin_ and bin_ not in active]
        if vacant and (index % 2 or not structure.cp):
            dest = vacant[(index // 2) % len(vacant)]
            return {"replacements": {min(active, key=lambda source: abs(source - dest)): dest}}
        if structure.cp:
            return {"cp_offsets": [int(rng.integers(structure.cp))], "columns": [int(rng.integers(width))],
                    "coefficients": [amplitude / 3 * np.exp(1j * rng.uniform(-np.pi, np.pi))]}
    if family == "T8":
        if index % 3 == 0:
            direction = canonical_direction(int(rng.integers(2 * np.prod(shape))), shape)
        else:
            direction = _unit_fro(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))[0]
        return {"direction": direction, "step": amplitude}
    return {}


def candidate_bank(g0, structure, blocks, entropy=0, per_family=8):
    """Return T0 once, then deterministic parameter records and matrices for T1–T8."""
    if not isinstance(per_family, Integral) or isinstance(per_family, bool) or per_family < 1:
        raise ValueError("per_family must be a positive integer")
    base = prepare_candidate("T0", g0, structure, blocks).matrix
    candidates = []
    for (number, family), seed in zip(enumerate(FAMILIES), np.random.SeedSequence(entropy).spawn(len(FAMILIES))):
        rng = np.random.default_rng(seed)
        for index in range(1 if number == 0 else per_family):
            parameters = _bank_parameters(family, index, rng, structure, blocks, base.shape)
            candidate_id = f"{family}-{index:02d}"
            name = f"{FAMILIES[family]} {index + 1}" if number else FAMILIES[family]
            if parameters.get("deployed"):
                name = "Deployed cosine window cos1_neg_010"
            metadata = transmitter_metadata(family, structure, blocks, parameters)
            matrix = build_candidate(family, base, structure, blocks, parameters)
            candidates.append(Candidate(candidate_id, name, family, matrix, parameters, metadata))
    return tuple(candidates)
