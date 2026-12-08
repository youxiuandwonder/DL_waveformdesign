"""Checks for supported readouts and the shared V2 pilot link."""

from dataclasses import replace
import unittest

import numpy as np

from ntn.link import load_upstream
from ntn_v2.baselines import fit_lmmse, receiver_support, support_latency
from ntn_v2.observation import observe_frame


class ReceiverTests(unittest.TestCase):
    def test_caps_use_active_order_and_causality(self):
        active = (-7, -3, 2, 7)
        expected = {
            "R0": [5],
            "R1": [4, 5, 6],
            "R2": [4, 5, 6, 7],
            "R3": [0, 1, 2, 4, 5, 6, 8, 9, 10],
            "R4": list(range(12)),
            "R5": list(range(16)),
        }
        for cap, columns in expected.items():
            with self.subTest(cap=cap):
                support = receiver_support(4, active, cap)
                self.assertEqual(support[5].tolist(), columns)
                causal = receiver_support(4, active, cap, causal=True)
                self.assertEqual(causal[5].tolist(), [col for col in columns if col < 8])
                self.assertEqual(support_latency(causal, active), 0)
        self.assertEqual(support_latency(receiver_support(4, active, "R4"), active), 1)
        self.assertEqual(support_latency(receiver_support(4, active, "R5"), active), 3)
        self.assertEqual(receiver_support(4, active, "R3")[0].tolist(), [0, 1, 4, 5])

    def test_supported_complex_normal_equations(self):
        rng = np.random.default_rng(19)
        H = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
        factor = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
        noise = factor @ factor.conj().T + np.eye(6)
        extra = np.diag(np.linspace(0.3, 0.8, 6))
        supports = receiver_support(2, [-3, 2, 3], "R3", causal=True)
        result = fit_lmmse(H, noise, supports, extra)
        total = H @ H.conj().T + noise + extra
        for row, cols in enumerate(supports):
            np.testing.assert_allclose(result[row] @ total[:, cols], H[cols, row].conj(), atol=1e-12)
            self.assertEqual(np.count_nonzero(result[row, np.setdiff1d(np.arange(6), cols)]), 0)
        full = fit_lmmse(H, noise, receiver_support(2, [-3, 2, 3], "R5"))
        np.testing.assert_allclose(full, np.linalg.solve(H @ H.conj().T + noise, H).conj().T)


class ObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.up = load_upstream()

    def test_direct_equals_operator_at_signed_lags(self):
        structure = self.up.Structure(8, 2, (-2, 1, 2))
        pulse = self.up.Pulse((0.1, -0.02, 0.04, 0.0), 0.25)
        pilot = observe_frame(self.up, structure, "CH7", 45, blocks=3, snr_db=10, rx_pulse=pulse)
        tx = pilot.tx_matrix(pulse)
        rng = np.random.default_rng(17)
        x = self.up.qpsk(rng, 3, structure).ravel()
        payload = tx @ x
        noise = rng.normal(size=len(payload)) + 1j * rng.normal(size=len(payload))
        for mode in ("raw", "nominal", "pilot", "ideal", "residual"):
            with self.subTest(mode=mode):
                obs = pilot.with_phase_mode(mode)
                np.testing.assert_allclose(obs.direct_receive(payload, noise),
                                           obs.left_true @ payload + obs.analysis @ noise, atol=1e-12)
                np.testing.assert_allclose(
                    obs.noise_cov, obs.metadata["noise_sample_variance"] * obs.analysis @ obs.analysis.conj().T,
                    atol=1e-12,
                )
                self.assertEqual(obs.metadata["noise_sample_variance"], 0.03)
        self.assertGreaterEqual(np.linalg.eigvalsh(pilot.model_error_cov(tx))[0], -1e-12)

    def test_payload_truth_changes_neither_estimate_nor_robust_covariance(self):
        first = observe_frame(self.up, None, "CH7", 31)
        modified = first.channel.taps.copy()
        # This changes the physical payload alone after the fixed pilot-to-payload guard.
        start = first.metadata["payload_start_sample"] - first.channel.first_lag
        modified[start:] *= 1.8j
        channel = replace(first.channel, taps=modified)
        second = observe_frame(self.up, None, "CH7", 31, channel=channel)
        self.assertEqual(first.estimated_cfo_hz, second.estimated_cfo_hz)
        np.testing.assert_array_equal(first.left_est, second.left_est)
        np.testing.assert_array_equal(first.tap_error_cov, second.tap_error_cov)
        self.assertGreater(np.linalg.norm(first.left_true - second.left_true), 1.0)

    def test_nominal_prior_resolves_repeated_pilot_alias(self):
        obs = observe_frame(self.up, None, "CH4", 40, snr_db=90)
        self.assertEqual(obs.nominal_cfo_hz, 12000.0)
        self.assertAlmostEqual(obs.estimated_cfo_hz, 12180.0, delta=0.02)
        self.assertEqual(obs.metadata["pilot_cfo_capture_interval_hz"], [8250.0, 15750.0])
        self.assertEqual(obs.metadata["frame_samples"], 376)


if __name__ == "__main__":
    unittest.main()
