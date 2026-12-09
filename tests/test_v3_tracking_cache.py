import json
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ntn_v3 import channel_study
from ntn_v3.channel_tracking import covariance_action, induced_cov, innovation_control


class TrackingTests(unittest.TestCase):
    def test_kalman_matches_batch_conditioning_and_full_error_covariance(self):
        seed = np.random.default_rng(741999)
        pilots = seed.normal(size=(9, 3)) + 1j*seed.normal(size=(9, 3))
        y = seed.normal(size=9) + 1j*seed.normal(size=9)
        prior = np.array([0.5, 0.2, 0.1])
        t = np.arange(9)*2
        future = t[-1]+np.array([1, 4, 7])
        rho = 0.92
        mean, p, decay, _ = covariance_action(pilots,y,t,future,prior,rho,0.14)
        kalman_mean, kalman_p = innovation_control(pilots,y,t,future,prior,rho,0.14)
        np.testing.assert_allclose(mean,kalman_mean,atol=1e-13)
        np.testing.assert_allclose(p,kalman_p,atol=1e-13)
        rx = seed.normal(size=(3, 2, 3)) + 1j*seed.normal(size=(3, 2, 3))
        calculated = induced_cov(rx,p,decay,prior,future,t[-1],rho)
        expected = np.zeros((3, 3),complex)
        for i, ti in enumerate(future-t[-1]):
            for j, tj in enumerate(future-t[-1]):
                innovation = sum((1-rho*rho)*rho**(ti-u+tj-u) for u in range(1,min(ti,tj)+1))
                state_cov = (rho**(ti+tj))*p + innovation*np.diag(prior)
                expected[i,j] = np.trace(rx[i]@state_cov@rx[j].conj().T)
        np.testing.assert_allclose(calculated,expected,atol=1e-13)
        self.assertGreater(np.linalg.eigvalsh(calculated).min(),0)
        with self.assertRaises(ValueError):
            covariance_action(pilots,y,t,np.array([t[-1]]),prior,rho,0.14)

    def test_cache_detects_missing_case_and_changed_summary_or_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root/"channels"
            output.mkdir()
            (root/"cases").mkdir()
            summary = output/"synthetic-1.json"
            summary.write_text('{"input_sha256":"test","ser":0.2}')
            files = [summary]
            for method in ("nominal_long_ls","repeat_long_ls","oracle_current_lmmse"):
                for suffix in ("npz","json"):
                    case = root/"cases"/f"channel-1-{method}.{suffix}"
                    case.write_text("tracked content")
                    files.append(case)
            ledger = {str(path):sha256(path.read_bytes()).hexdigest() for path in files}
            summary.with_suffix(".ledger").write_text(json.dumps(ledger))
            with patch.object(channel_study,"OUTPUT",output):
                self.assertTrue(channel_study.read_cached(summary,1,"test"))
                files[1].unlink()
                self.assertFalse(channel_study.read_cached(summary,1,"test"))
                files[1].write_text("tracked content")
                summary.write_text('{"input_sha256":"test","ser":0.9}')
                self.assertFalse(channel_study.read_cached(summary,1,"test"))
                summary.write_text('{"input_sha256":"test","ser":0.2}')
                files[2].write_text("modified sidecar")
                self.assertFalse(channel_study.read_cached(summary,1,"test"))


if __name__ == "__main__":
    unittest.main()
