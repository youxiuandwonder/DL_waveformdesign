"""Algebraic checks for the shared V2 transmit candidate menu."""

from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from ntn.link import load_upstream
from ntn_v2.transmitters import (
    DEPLOYED_WINDOW, FAMILIES, audit_candidate, build_candidate, candidate_bank, canonical_direction,
    normalize_candidate, pack_dense, prepare_candidate, unpack_dense,
)


def setup_grid(n=12, cp=3, active=(-3, -1, 1, 3), blocks=2):
    structure = SimpleNamespace(n=n, cp=cp, active=active, length=n + cp)
    time = np.arange(-cp, n)
    single = np.exp(2j * np.pi * np.outer(time, active) / n) / np.sqrt(n + cp)
    return structure, np.kron(np.eye(blocks), single)


class TransmitterTests(unittest.TestCase):
    def setUp(self):
        self.blocks = 2
        self.structure, self.g0 = setup_grid(blocks=self.blocks)

    def test_bank_shape_energy_and_reproducibility(self):
        bank = candidate_bank(self.g0, self.structure, self.blocks, entropy=831, per_family=5)
        other = candidate_bank(self.g0, self.structure, self.blocks, entropy=831, per_family=5)
        changed = candidate_bank(self.g0, self.structure, self.blocks, entropy=832, per_family=5)
        self.assertEqual(len(bank), 41)
        self.assertEqual(len({entry.id for entry in bank}), len(bank))
        self.assertEqual(tuple(dict.fromkeys(entry.family for entry in bank)), tuple(FAMILIES))
        energy = np.sum(np.abs(self.g0)**2)
        for entry, repeated in zip(bank, other):
            with self.subTest(candidate=entry.id):
                self.assertEqual(entry.id, repeated.id)
                self.assertEqual(entry.name, repeated.name)
                self.assertEqual(entry.metadata, repeated.metadata)
                self.assertEqual(entry.matrix.shape, self.g0.shape)
                assert_array_equal(entry.matrix, repeated.matrix)
                assert_allclose(np.sum(np.abs(entry.matrix)**2), energy, rtol=4e-15)
        self.assertEqual(bank[1].parameters, {"deployed": True})
        self.assertTrue(any(not np.array_equal(left.matrix, right.matrix) for left, right in zip(bank, changed)))

    def test_callback_uses_grid_factors_without_dense_matrix(self):
        bank = candidate_bank(self.g0, self.structure, self.blocks, entropy=3, per_family=3)
        rng = np.random.default_rng(33)
        grid = rng.normal(size=(2, 4)) + 1j * rng.normal(size=(2, 4))

        def upstream(transformed):
            self.assertEqual(transformed.shape, grid.shape)
            return self.g0 @ transformed.ravel()

        for entry in bank:
            prepared = prepare_candidate(entry.family, self.g0, self.structure, self.blocks, entry.parameters)
            if entry.family in {"T7", "T8"}:
                assert_allclose(prepared.apply(grid), entry.matrix @ grid.ravel(), atol=2e-15)
                continue
            self.assertNotIn("matrix", prepared.__dict__)
            assert_allclose(prepared.apply(grid, upstream), entry.matrix @ grid.ravel(), atol=2e-15)
            self.assertNotIn("matrix", prepared.__dict__)
            assert_allclose(prepared.apply(grid.ravel()), entry.matrix @ grid.ravel(), atol=2e-15)

    def test_right_unitary_controls(self):
        bank = candidate_bank(self.g0, self.structure, self.blocks, per_family=4)
        width = self.g0.shape[1]
        self.assertGreater(np.linalg.norm(self.g0.conj().T @ self.g0 - np.eye(width)), 0.1)
        inverse = np.linalg.pinv(self.g0)
        for entry in bank:
            if entry.family in {"T3", "T4", "T5"}:
                with self.subTest(candidate=entry.id):
                    operation = inverse @ entry.matrix
                    assert_allclose(operation.conj().T @ operation, np.eye(width), atol=3e-15)
                    report = audit_candidate(entry.matrix, self.g0, self.structure, self.blocks)
                    for key in ("relative_covariance_change", "relative_outside_G0_subspace",
                                "relative_cp_mismatch", "relative_cross_block"):
                        self.assertLess(report[key], 2e-15)

    def test_complex_givens_and_permutation_order(self):
        theta, phase = 0.37, -0.61
        carrier_phases = np.array([0.2, -0.11, 0.16, -0.18])
        permutation = np.array([2, 0, 3, 1])
        rotation = np.eye(4, dtype=complex)
        s = np.sin(theta) * np.exp(1j * phase)
        rotation[:2, :2] = [[np.cos(theta), s], [-s.conjugate(), np.cos(theta)]]
        expected = np.eye(4)[permutation] @ rotation @ np.diag(np.exp(1j * carrier_phases))
        parameters = {"angles": [[theta, 0]], "phases": [[phase, 0]], "carrier_phases": carrier_phases,
                      "permutation": permutation}
        matrix = build_candidate("T5", self.g0, self.structure, self.blocks, parameters)
        assert_allclose(matrix, self.g0 @ np.kron(np.eye(2), expected), atol=2e-15)

    def test_covariance_cp_and_subspace_negative_controls(self):
        parameters = {
            "T1": {"deployed": True},
            "T2": {"phases": np.linspace(-0.5, 0.5, self.structure.length)},
            "T6": {"log_gains": [0.2, -0.3, 0.1, 0.4], "couplings": [0.1j, 0.1, -0.1]},
            "T7": {"cp_offsets": [0], "columns": [1], "coefficients": [0.17j]},
            "T8": {"direction": canonical_direction(self.structure.length * self.g0.shape[1], self.g0.shape),
                   "step": 0.5},
        }
        for family, values in parameters.items():
            with self.subTest(family=family):
                matrix = build_candidate(family, self.g0, self.structure, self.blocks, values)
                report = audit_candidate(matrix, self.g0, self.structure, self.blocks)
                self.assertGreater(report["relative_covariance_change"], 1e-3)
                if family == "T6":
                    self.assertLess(report["relative_cp_mismatch"], 2e-15)
                    self.assertLess(report["relative_outside_G0_subspace"], 2e-15)
                else:
                    self.assertGreater(report["relative_cp_mismatch"], 1e-3)
                    self.assertGreater(report["relative_outside_G0_subspace"], 1e-3)
                if family == "T8":
                    self.assertGreater(report["relative_cross_block"], 1e-3)
                else:
                    self.assertEqual(report["relative_cross_block"], 0)
        # Left phase conjugates covariance and preserves its eigenvalues and sample energies.
        matrix = build_candidate("T2", self.g0, self.structure, self.blocks, parameters["T2"])
        original = self.g0 @ self.g0.conj().T
        changed = matrix @ matrix.conj().T
        assert_allclose(changed.diagonal(), original.diagonal(), atol=2e-15)
        assert_allclose(np.linalg.eigvalsh(changed), np.linalg.eigvalsh(original), atol=2e-15)

    def test_t7_replacements_preserve_cp_and_replace_one_tone_per_block(self):
        matrix = build_candidate("T7", self.g0, self.structure, self.blocks, {"replacements": {-3: -2}})
        report = audit_candidate(matrix, self.g0, self.structure, self.blocks)
        self.assertEqual(report["g0_rank"], report["rank"])
        self.assertGreater(report["relative_outside_G0_subspace"], 1e-2)
        self.assertLess(report["relative_cp_mismatch"], 2e-15)
        self.assertEqual(report["relative_cross_block"], 0)
        self.assertEqual(np.linalg.matrix_rank(matrix - self.g0, tol=1e-10), self.blocks)
        spectrum = np.fft.fft(matrix[self.structure.cp:self.structure.length, 0])
        self.assertEqual(np.argmax(np.abs(spectrum)), self.structure.n - 2)
        with self.assertRaises(ValueError):
            build_candidate("T7", self.g0, self.structure, self.blocks, {"replacements": {-3: -4}})
        build_candidate("T7", self.g0, self.structure, self.blocks,
                        {"replacements": {-3: -4}, "available_bins": [-4]})

    def test_dense_canonical_coordinates_and_normalization(self):
        shape = self.g0.shape
        rng = np.random.default_rng(8)
        coordinates = rng.normal(size=2 * np.prod(shape))
        matrix = unpack_dense(coordinates, shape)
        assert_array_equal(pack_dense(matrix), coordinates)
        for index in range(coordinates.size):
            basis = pack_dense(canonical_direction(index, shape))
            self.assertEqual(basis[index], 1)
            self.assertEqual(np.count_nonzero(basis), 1)
        step = -0.03
        absolute = normalize_candidate(self.g0 + step * matrix, self.g0)
        assert_allclose(build_candidate("T8", self.g0, self.structure, self.blocks,
                                        {"matrix": self.g0 + step * matrix}), absolute, atol=1e-15)
        assert_allclose(build_candidate("T8", self.g0, self.structure, self.blocks,
                                        {"direction": matrix, "step": step}), absolute, atol=1e-15)
        assert_allclose(normalize_candidate(1e200 * matrix, self.g0), normalize_candidate(matrix, self.g0), atol=1e-15)
        subnormal = np.nextafter(0.0, 1.0)
        assert_array_equal(normalize_candidate([[1j * subnormal]], [[1.0]]), [[1j]])

    def test_input_validation(self):
        invalid = {"T0": {"extra": True}, "T1": {"coefficients": [0.16]}, "T2": {"phases": [0]},
                   "T3": {"phases": np.zeros((1, 4))}, "T4": {"angles": [[0.2]]},
                   "T5": {"permutation": [0, 0, 2, 3]}, "T6": {"log_gains": [1000] * 4},
                   "T7": {"cp_offsets": [0], "columns": [0], "coefficients": [0.3]},
                   "T8": {"matrix": np.zeros_like(self.g0)}}
        for family, values in invalid.items():
            with self.subTest(family=family), self.assertRaises(ValueError):
                build_candidate(family, self.g0, self.structure, self.blocks, values)

    def test_pinned_upstream_window_and_callback(self):
        try:
            upstream = load_upstream()
        except FileNotFoundError as error:
            self.skipTest(str(error))
        for n, cp, active in [(16, 4, (-4, -2, 1, 4)), (5, 1, (-2, 1))]:
            structure = upstream.Structure(n=n, cp=cp, active=active)
            width = len(active)

            def synthesis(coefficients):
                columns = upstream.transmit(np.eye(width), structure, upstream.Pulse(coefficients))
                return np.kron(np.eye(self.blocks), columns.reshape(width, structure.length).T)

            g0 = synthesis((0.0,) * 4)
            window = (0.06, -0.04, 0.09, -0.13)
            assert_allclose(build_candidate("T1", g0, structure, self.blocks, {"deployed": True}),
                            synthesis(DEPLOYED_WINDOW), atol=1e-15)
            prepared = prepare_candidate("T1", g0, structure, self.blocks, {"coefficients": window})
            assert_allclose(prepared.matrix, synthesis(window), atol=1e-15)
            grid = np.arange(self.blocks * width).reshape(self.blocks, width) * (1 + 1j)
            callback = lambda grid: upstream.transmit(grid, structure, upstream.Pulse())
            assert_allclose(prepared.apply(grid, callback), upstream.transmit(grid, structure, upstream.Pulse(window)),
                            atol=4e-15)
            for entry in candidate_bank(g0, structure, self.blocks, per_family=2):
                if entry.family in {"T7", "T8"}:
                    continue
                prepared = prepare_candidate(entry.family, g0, structure, self.blocks, entry.parameters)
                assert_allclose(prepared.apply(grid, callback), entry.matrix @ grid.ravel(), atol=4e-15)
                self.assertNotIn("matrix", prepared.__dict__)


if __name__ == "__main__":
    unittest.main()
