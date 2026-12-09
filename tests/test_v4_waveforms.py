import unittest

import numpy as np

from ntn_v4.waveforms import afdm_block, afdm_parameters, classic_bank, otfs_isfft


class WaveformTests(unittest.TestCase):
    def test_afdm_prefix_matches_phase_periodicity(self):
        n, cp = 16,4
        c1, c2 = .047,.012
        g=afdm_block(n,cp,[-4,-1,1,4],c1,c2)
        t=np.arange(-cp,0)
        extension=g[n:n+cp]*np.exp(-2j*np.pi*c1*(n*n+2*n*t))[:,None]
        np.testing.assert_allclose(extension,g[:cp],atol=1e-13)
        self.assertFalse(afdm_parameters(n,2.3,8,fractional_guard=2)[2])

    def test_finite_grid_otfs_fft_agrees_with_explicit_isfft(self):
        rng=np.random.default_rng(11)
        x=rng.normal(size=(4,8))+1j*rng.normal(size=(4,8))
        direct=np.fft.ifft(np.fft.fft(x,axis=1,norm="ortho"),axis=0,norm="ortho")
        np.testing.assert_allclose(otfs_isfft(4,8)@x.ravel(),direct.ravel(),atol=1e-13)

    def test_identity_recovery_guard_and_energy_accounting(self):
        waves=classic_bank(16,4,[-4,-3,-2,-1,1,2,3,4],4)
        cp=waves["CP"]
        ref=np.linalg.norm(cp.G)
        for name,w in waves.items():
            with self.subTest(waveform=name):
                recovery=w.A@w.G
                scalar=np.trace(recovery)/len(recovery)
                np.testing.assert_allclose(recovery,scalar*np.eye(len(recovery)),atol=1e-13)
                np.testing.assert_allclose(w.A@w.A.conj().T,np.eye(len(recovery)),atol=1e-13)
                self.assertAlmostEqual(np.linalg.norm(w.G),ref)
                self.assertEqual(w.G.shape[0],64+w.guard_samples)
        self.assertEqual(waves["OTFS-frame-CP"].G.shape[0],68)
