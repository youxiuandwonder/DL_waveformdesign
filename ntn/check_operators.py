"""Verify the physical operator dictionary and write a reproducible audit."""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal, assert_raises

from .link import load_upstream
from .operators import rx_shift_basis, rx_shift_offsets, tx_cosine_basis, tx_window


ACTIVE = (-4, -3, -2, -1, 1, 2, 3, 4)
BLOCKS = 4
N = 16
CP = 4
TOL = 2e-13


def residual(actual, expected):
    return float(np.max(np.abs(actual - expected)))


def audit_transmit(upstream, rng):
    structure = upstream.Structure(n=N, cp=CP, active=ACTIVE)
    length = structure.length
    basis = tx_cosine_basis(length)
    modes = basis.shape[1]
    assert basis.shape == (length, 9)
    assert_array_equal(tx_window(length, []), np.ones(length))
    assert_array_equal(tx_window(length, np.zeros(modes), 3), np.ones(3 * length))
    assert_allclose(basis, basis[::-1], atol=TOL)
    assert_allclose(basis.sum(axis=0), 0, atol=TOL)
    gram_residual = residual(basis.T @ basis, length / 2 * np.eye(modes))
    assert gram_residual <= TOL

    tx_atoms = []
    for mode, samples in enumerate(basis.T, 1):
        adjoint_residual = residual(samples, samples.conj())
        unitarity_residual = residual(samples ** 2, np.ones(length))
        assert adjoint_residual == 0 and unitarity_residual > TOL
        tx_atoms.append({
            "mode": mode,
            "physical_meaning": f"CP-inclusive log-amplitude cosine harmonic {mode}",
            "structure": "real Hermitian diagonal generator",
            "unitary": False,
            "adjoint_residual_max_abs": adjoint_residual,
            "gram_minus_identity_max_abs": unitarity_residual,
            "native_execution": {"class": "diagonal", "per_block_work": "O(L)"},
        })

    dimension = BLOCKS * len(ACTIVE)
    frames = np.eye(dimension).reshape(dimension, BLOCKS, len(ACTIVE))
    joint = np.array([0.10, -0.05, 0.03, 0.02])
    registered_cases = [*list(0.12 * np.eye(4)), joint]
    comparison = {}
    for factor in (1, 2, 4, 8):
        def synthesize(pulse):
            if factor == 1:
                return np.stack([upstream.transmit(frame, structure, pulse) for frame in frames])
            return np.stack([upstream.transmit_oversampled(frame, structure, pulse, factor) for frame in frames])

        flat = synthesize(upstream.Pulse())
        assert_allclose(np.sum(np.abs(flat[:, ::factor]) ** 2), dimension, atol=TOL, rtol=0)
        worst_upstream_residual = 0.0
        worst_decimation_residual = 0.0
        worst_energy_residual = 0.0
        for coefficients in registered_cases + [rng.uniform(-0.2, 0.2, modes), np.zeros(modes)]:
            window = tx_window(length, coefficients, factor)
            assert np.all(window > 0)
            decimation = residual(window[::factor], tx_window(length, coefficients))
            assert decimation <= TOL
            assert_allclose(np.sum(window[::factor] ** 2), length, atol=TOL, rtol=0)
            scaled = flat * np.tile(window, BLOCKS)
            expected_energy = np.sum(np.abs(scaled[:, ::factor]) ** 2)
            assert_allclose(expected_energy, dimension, atol=TOL, rtol=0)
            worst_decimation_residual = max(worst_decimation_residual, decimation)
            worst_energy_residual = max(worst_energy_residual, abs(float(expected_energy) - dimension))
            if len(coefficients) == 4:
                reference = synthesize(upstream.Pulse(tuple(coefficients)))
                error = residual(scaled, reference)
                assert error <= TOL
                worst_upstream_residual = max(worst_upstream_residual, error)
        comparison[str(factor)] = {
            "upstream_synthesis_max_abs": worst_upstream_residual,
            "decimation_max_abs": worst_decimation_residual,
            "base_grid_expected_frame_energy_abs_error": worst_energy_residual,
        }

    return {
        "shape": list(basis.shape),
        "reflection_even_zero_mean_dimension": (length + 1) // 2 - 1,
        "direction_gram_residual_max_abs": gram_residual,
        "expected_energy_per_block": len(ACTIVE),
        "expected_energy_per_frame": dimension,
        "registration_cases": "four individual modes at 0.12 and one joint vector (0.10, -0.05, 0.03, 0.02)",
        "factor_checks": comparison,
        "atoms": tx_atoms,
    }


def check_receive_grid(blocks, active, rng):
    atoms = rx_shift_basis(blocks, active)
    offsets = rx_shift_offsets(blocks, active)
    bins = len(active)
    dimension = blocks * bins
    assert atoms.shape == ((2 * blocks - 1) * (2 * bins - 1), dimension, dimension)
    assert_array_equal(atoms.sum(axis=0), np.ones((dimension, dimension)))
    assert_array_equal(atoms[0], np.eye(dimension))
    # Independent source coordinate check on arbitrary complex grid data.
    grid = rng.standard_normal((blocks, bins)) + 1j * rng.standard_normal((blocks, bins))
    for atom, (dt, df) in zip(atoms, offsets):
        expected = np.zeros_like(grid)
        for row_t, row_f in np.ndindex(grid.shape):
            col_t, col_f = row_t + dt, row_f + df
            if 0 <= col_t < blocks and 0 <= col_f < bins:
                expected[row_t, row_f] = grid[col_t, col_f]
        assert_array_equal(atom @ grid.ravel(), expected.ravel())
        assert_array_equal(atom @ atom.T, np.diag(np.count_nonzero(atom, axis=1)))
        assert_array_equal(atom.T @ atom, np.diag(np.count_nonzero(atom, axis=0)))
        assert np.count_nonzero(atom) == (blocks - abs(dt)) * (bins - abs(df))
        assert np.all((atom == 0) | (atom == 1))
    return atoms, offsets


def audit_receive(rng):
    atoms, offsets = check_receive_grid(BLOCKS, ACTIVE, rng)
    assert offsets[:9] == (
        (0, 0), (0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1),
    )
    count, dimension, _ = atoms.shape
    nonzero_counts = np.count_nonzero(atoms, axis=(1, 2))
    flattened = atoms.reshape(count, -1)
    dictionary_gram_residual = residual(flattened @ flattened.T, np.diag(nonzero_counts))
    assert dictionary_gram_residual == 0

    target = rng.standard_normal((dimension, dimension)) + 1j * rng.standard_normal((dimension, dimension))
    coefficients = np.einsum("rc,krc->kr", target, atoms)
    reconstructed = np.einsum("kr,krc->rc", coefficients, atoms)
    coverage_residual = residual(reconstructed, target)
    assert coverage_residual == 0

    x, y = target[:2]
    identity = np.eye(dimension)
    atom_reports = []
    for k, (atom, (dt, df), rank) in enumerate(zip(atoms, offsets, nonzero_counts)):
        adjoint_index = offsets.index((-dt, -df))
        adjoint_residual = residual(atom.T, atoms[adjoint_index])
        inner_product_residual = abs(np.vdot(atom @ x, y) - np.vdot(x, atom.T @ y))
        gram_residual = residual(atom.T @ atom, identity)
        is_identity = dt == df == 0
        assert adjoint_residual == 0 and inner_product_residual <= TOL
        assert gram_residual == (0 if is_identity else 1)
        if is_identity:
            meaning = "retain the same block and active-bin index"
        elif dt == 0:
            meaning = "read a within-block active-bin neighbor for ICI correction"
        elif df == 0:
            meaning = "read the same active bin from a different block for ISI correction"
        else:
            meaning = "read a different active bin from a different block for frequency-selective ISI correction"
        atom_reports.append({
            "index": k,
            "source_minus_output_offset": [dt, df],
            "physical_meaning": meaning,
            "structure": "identity permutation" if is_identity else "partial isometry with coordinate projections",
            "rank": int(rank),
            "unitary": is_identity,
            "adjoint_atom_index": adjoint_index,
            "adjoint_residual_max_abs": adjoint_residual,
            "inner_product_adjoint_abs_error": float(inner_product_residual),
            "gram_minus_identity_max_abs": gram_residual,
            "native_execution": {
                "class": "diagonal" if is_identity else "sparse",
                "supported_readouts": int(rank),
                "work_with_dense_output": "O(d)",
            },
        })
    return {
        "shape": list(atoms.shape),
        "every_output_input_pair_covered_exactly_once": True,
        "arbitrary_complex_operator_reconstruction_max_abs": coverage_residual,
        "dictionary_gram_residual_max_abs": dictionary_gram_residual,
        "reference_dense_matrix_vector_work": "O(d^2)",
        "atoms": atom_reports,
    }


def audit_global_phase():
    phase = 0.73
    dimension = BLOCKS * len(ACTIVE)
    identity = np.eye(dimension)
    operator = np.exp(1j * phase) * identity
    gram_residual = residual(operator.conj().T @ operator, identity)
    assert gram_residual <= TOL
    return {
        "physical_meaning": "rotate all complex samples or symbols by the same phase",
        "structure": "scalar unit-modulus diagonal",
        "phase_radians": phase,
        "unitary": True,
        "gram_minus_identity_max_abs": gram_residual,
        "native_execution": {"class": "diagonal", "work": "O(vector length)"},
    }


def check_other_grids(rng):
    for length in (1, 2, 7, 8):
        modes = (length - 1) // 2
        basis = tx_cosine_basis(length)
        assert basis.shape == (length, modes)
        assert_allclose(basis, basis[::-1], atol=TOL)
        assert_allclose(basis.T @ basis, length / 2 * np.eye(modes), atol=TOL)
        coefficients = rng.uniform(-0.2, 0.2, modes)
        assert_allclose(tx_window(length, coefficients, 3)[::3], tx_window(length, coefficients), atol=TOL)
    for blocks, active in ((1, (1,)), (1, (3, -2, 1)), (5, (2,)), (2, (4, -5, 1))):
        check_receive_grid(blocks, active, rng)
    assert_raises(ValueError, tx_cosine_basis, 0)
    assert_raises(ValueError, tx_cosine_basis, 20, 1.5)
    assert_raises(ValueError, tx_window, 20, [0] * 10)
    assert_raises(ValueError, tx_window, 20, [1j])
    assert_raises(ValueError, tx_window, 20, [np.nan])
    assert_raises(ValueError, rx_shift_basis, 2, ())
    assert_raises(ValueError, rx_shift_basis, 2, (1, 1))
    assert_raises(ValueError, rx_shift_basis, 2, (1.5,))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--waveform-design-root", help="Root of the pinned waveformDesign source")
    parser.add_argument("--out", type=Path, default=Path("results/ntn-operator-audit.json"))
    args = parser.parse_args()
    upstream = load_upstream(args.waveform_design_root)
    rng = np.random.default_rng(1604)
    check_other_grids(rng)
    report = {
        "frame": {"n": N, "cp": CP, "active": list(ACTIVE), "blocks": BLOCKS},
        "upstream_revision": upstream.revision,
        "absolute_tolerance": TOL,
        "tx": audit_transmit(upstream, rng),
        "rx": audit_receive(rng),
        "global_phase_control": audit_global_phase(),
        "alternate_grids_and_input_validation_passed": True,
        "passed": True,
    }
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Operator audit passed. Wrote {args.out}")


if __name__ == "__main__":
    main()
