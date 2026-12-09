import unittest

import numpy as np

from ntn_v2.baselines import fit_lmmse, receiver_support
from ntn_v4.optimization_fit import batched_fit, closed_mse, support_groups


class ReceiverProfileTests(unittest.TestCase):
    def test_batched_rx_fit_and_mse_match_independent_per_channel_solves(self):
        rng = np.random.default_rng(322)
        left = rng.normal(size=(3, 6, 8)) + 1j*rng.normal(size=(3, 6, 8))
        tx = rng.normal(size=(8, 6)) + 1j*rng.normal(size=(8, 6))
        observed = left @ tx
        color = rng.normal(size=(3, 6, 6)) + 1j*rng.normal(size=(3, 6, 6))
        covariance = color @ color.conj().swapaxes(-1, -2) + np.eye(6)
        for cap in ("R0", "R1", "R2", "R3", "R4", "R5"):
            support = receiver_support(2, (1, 2, 3), cap)
            groups = support_groups(support)
            b = batched_fit(observed, covariance, groups)
            direct = np.stack([fit_lmmse(h, c, support) for h, c in zip(observed, covariance)])
            np.testing.assert_allclose(b, direct, rtol=1e-13, atol=1e-14)
            costs = [(np.linalg.norm(est @ h - np.eye(6))**2 +
                      np.trace(est @ c @ est.conj().T).real) / 6
                     for est, h, c in zip(direct, observed, covariance)]
            np.testing.assert_allclose(closed_mse(tx, left, covariance, groups), costs, rtol=1e-13)

    def test_full_receiver_trace_invariant_under_right_unitary(self):
        rng = np.random.default_rng(40)
        left = rng.normal(size=(2, 4, 8)) + 1j*rng.normal(size=(2, 4, 8))
        tx = rng.normal(size=(8, 4)) + 1j*rng.normal(size=(8, 4))
        q, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j*rng.normal(size=(4, 4)))
        covariance = np.broadcast_to(np.eye(4), (2,4,4))
        groups = support_groups(receiver_support(2,(1,2),"R5"))
        np.testing.assert_allclose(closed_mse(tx,left,covariance,groups),
                                   closed_mse(tx@q,left,covariance,groups),rtol=1e-13)


if __name__=="__main__":
    unittest.main()
