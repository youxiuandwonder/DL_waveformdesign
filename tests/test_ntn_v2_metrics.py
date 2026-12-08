"""Cross-check the shared V2 design metric and resource checks."""

from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from ntn_v2.e4_search import conditional_qpsk_ser
from ntn_v2.metrics import ResourceGate, conditioned_ser, hard_metrics, paired_interval


class MetricsChecks(unittest.TestCase):
    def test_finite_word_ser_matches_exact_colored_reference(self):
        constellation = np.asarray([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j]) / np.sqrt(2)
        words = np.asarray(list(product(constellation, repeat=2)))
        transfer = np.asarray([[.9, .13j], [-.25+.02j, .8]])
        covariance = np.asarray([[.18, .01+.02j], [.01-.02j, .19]])
        expected = conditional_qpsk_ser(transfer, covariance, constellation)
        self.assertAlmostEqual(conditioned_ser(transfer, covariance, words), expected, places=14)

    def test_ber_and_ser_count_different_events(self):
        data = np.asarray([[(1+1j) / np.sqrt(2), (-1-1j) / np.sqrt(2)]])
        estimated = np.asarray([[(-1+1j) / np.sqrt(2), (-1-1j) / np.sqrt(2)]])
        observed = hard_metrics(estimated, data)
        self.assertEqual(observed["ser"], .5)
        self.assertEqual(observed["ber"], .25)

    def test_resource_splits_keep_energy_constraint(self):
        structure = SimpleNamespace(active=(-1, 1), n=4)
        reference = np.fft.ifft(np.eye(4), axis=0, norm="ortho")[:, [3, 1]]
        settings = {"calibration_seed": 81, "validation_seed": 82, "qpsk_frames": 32,
                    "oversampling": 4, "p99_papr_increase_db": .75,
                    "oob_increase_db": .25, "relative_expected_energy_error": 1e-10}
        gate = ResourceGate(reference, structure, 1, settings)
        self.assertFalse(np.array_equal(gate.rates["calibration"], gate.rates["validation"]))
        for split in ("calibration", "validation"):
            self.assertTrue(gate.check(reference, split)["passed"])
            self.assertFalse(gate.check(1.1 * reference, split)["passed"])

    def test_paired_bootstrap_is_deterministic(self):
        values = [-.02, .01, .04, .05]
        estimates = paired_interval(values, 56, 128)
        self.assertEqual(estimates, paired_interval(values, 56, 128))
        self.assertEqual(estimates["by_channel"], values)


if __name__ == "__main__":
    unittest.main()
