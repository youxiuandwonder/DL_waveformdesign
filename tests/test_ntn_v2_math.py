import json
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose

from ntn_v2.math_checks import (
    CONFIG, adjoint, classical, error_covariance, gaussian_info, invariance, lmmse,
    noise_covariances, paired_ser, physical_matrices, receiver_masks, uncertainty,
    unitary_choices, waterfill,
)


class MathChecksTest(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(CONFIG.read_bytes())
        self.config["retained_observation_indices"] = [0, 2, 3]
        self.g0 = np.diag([1.0, 0.8, 1.3, 0.7]).astype(complex)
        self.h = np.array([[1, 0.2j, 0, 0], [0.1, 0.7, 0, 0.3],
                           [0, 0.2j, 0.4, 0], [0.3, 0, 0, 1.4j]])
        self.r = np.eye(4, dtype=complex)
        self.noise = noise_covariances(self.config, 4)

    def test_explicit_rectangular_ofdm_and_signed_lag_alignment(self):
        structure = SimpleNamespace(n=2, cp=1, length=3, active=(-1,))
        taps = np.arange(10).reshape(5, 2) + 1j
        channel = SimpleNamespace(taps=taps, first_lag=-1)
        link = SimpleNamespace(structure=structure, blocks=1, sample_count=3, channel=channel)
        g0, h, r = physical_matrices(link)
        assert_allclose(g0.ravel(), np.array([-1, 1, -1]) / np.sqrt(3), atol=1e-14)
        assert_allclose(r.ravel(), np.array([0, 1, -1]) * np.sqrt(3) / 2, atol=1e-14)
        assert_allclose(h, [[3 + 1j, 2 + 1j, 0], [0, 5 + 1j, 4 + 1j], [0, 0, 7 + 1j]])
        assert_allclose(r @ g0, [[1]], atol=1e-14)

    def test_reduced_observations_and_structural_mask(self):
        masks = receiver_masks(SimpleNamespace(active=(-2, -1)), blocks=2, distance=1)
        unitaries = unitary_choices(self.config, 4)
        result = invariance(self.config, self.g0, self.h, self.r, self.noise, unitaries, masks)
        for noise in result["noise"].values():
            for view in ("full", "fixed_reduced"):
                for entry in noise[view].values():
                    self.assertLess(entry["posterior_unitary_similarity_max_error"], 1e-12)
                    self.assertLess(entry["lmmse_eigenvalues_max_abs_delta"], 1e-12)
                    self.assertLess(entry["gaussian_information_abs_delta"], 1e-12)
            identity = noise["full"]["identity"]["negative_controls"]
            transformed = noise["full"]["dft"]["negative_controls"]
            for label in ("local", "diagonal", "nonwhite_input"):
                self.assertGreater(abs(identity[label]["mean_lmmse"] - transformed[label]["mean_lmmse"]), 1e-3)
        spectrum = result["noise"]["colored"]["fixed_reduced"]["identity"]["lmmse_eigenvalues"]
        self.assertAlmostEqual(spectrum[-1], 1.0)

    def test_complex_colored_lmmse_and_mask_normal_equations(self):
        a = self.r @ self.h @ self.g0
        noise = self.noise["colored"]
        prior = np.diag([0.2, 0.4, 1.4, 2.0])
        cross = prior @ adjoint(a)
        observation = a @ cross + noise
        full = lmmse(a, noise, prior)
        assert_allclose(full @ observation, cross, atol=1e-13)
        assert_allclose(error_covariance(a, noise, full, prior), prior - full @ adjoint(cross), atol=1e-13)
        self.assertAlmostEqual(gaussian_info(a, noise, prior),
                               (np.linalg.slogdet(observation)[1] - np.linalg.slogdet(noise)[1]) / np.log(2))
        mask = receiver_masks(SimpleNamespace(active=(-2, -1)), blocks=2, distance=1)["local"]
        local = lmmse(a, noise, prior, mask)
        assert_allclose(local[~mask], 0)
        assert_allclose((local @ observation - cross)[mask], 0, atol=1e-13)

    def test_waterfill_drops_weak_modes_and_respects_sample_energy(self):
        power, level = waterfill(np.array([0.0, 4.0, 1.0, 0.1]), 2.0)
        assert_allclose(power, [0, 1.375, 0.625, 0])
        self.assertAlmostEqual(level, 1.625)
        control = classical(self.g0, self.h, self.r, self.noise["colored"], 4.0)
        self.assertAlmostEqual(control["physical_energy"], 4.0)
        self.assertLess(control["waterfilled_vs_dense_information_error"], 1e-12)
        self.assertLess(control["waterfilled_vs_dense_lmmse_error"], 1e-12)
        self.assertGreaterEqual(control["waterfilled_information_bits"], control["equal_mode_information_bits"])

    def test_robust_risk_and_paired_ser(self):
        control = uncertainty(self.g0, self.h, self.r, self.noise["colored"], 0.25)
        self.assertLess(control["robust_normal_equation_error"], 1e-12)
        self.assertLess(control["analytic_vs_enumerated_mse_error"], 1e-12)
        self.assertGreater(control["expected_mse_gain"], 1e-4)
        baseline = np.array([[True, True], [False, True], [False, False]])
        candidate = np.array([[False, True], [False, False], [True, True]])
        record = paired_ser(baseline, candidate)
        self.assertEqual(record["only_identity_wrong"], 2)
        self.assertEqual(record["only_candidate_wrong"], 2)
        self.assertEqual(record["candidate_minus_identity"], 0)
        self.assertAlmostEqual(record["frame_paired_standard_error"], 0.5)


if __name__ == "__main__":
    unittest.main()
