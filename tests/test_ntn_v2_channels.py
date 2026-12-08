"""Channel controls and signed-support integration with the upstream waveform link."""

import unittest

import numpy as np

from ntn.link import TimeDomainLink, load_upstream
from ntn_v2.channels import CHIRP_HZ_PER_S, KINDS, model_channel


class ChannelTests(unittest.TestCase):
    def test_static_controls(self):
        sent = np.arange(1, 81, dtype=np.complex128)
        channels = [model_channel(k, sent.size, 480_000) for k in range(3)]
        np.testing.assert_array_equal(channels[0].apply(sent), sent)
        for channel, last_lag in zip(channels, [0, 2, 8], strict=True):
            self.assertEqual(channel.first_lag, 0)
            self.assertEqual(channel.taps.shape, (sent.size + last_lag, last_lag + 1))
            np.testing.assert_allclose(channel.apply(sent), np.convolve(sent, channel.taps[0]), rtol=1e-15)

    def test_cfo_residual_and_chirp(self):
        count, fs = 4_800, 480_000
        static = model_channel("CH1", count, fs)
        for kind, actual in [("CH3", 12_000), ("CH4", 12_180)]:
            channel = model_channel(kind, count, fs)
            t = np.arange(len(channel.taps)) / fs
            self.assertEqual(channel.parameters["nominal_doppler_hz"], 12_000)
            np.testing.assert_allclose(channel.taps, static.taps * np.exp(2j * np.pi * actual * t[:, None]))
        chirp = model_channel("CH7", count, fs)
        t = (np.arange(len(chirp.taps)) + chirp.first_lag) / fs
        nominal_phase = 2 * np.pi * (12_000 * t + 0.5 * CHIRP_HZ_PER_S * t**2)
        self.assertLess(CHIRP_HZ_PER_S, 0)
        self.assertLess(chirp.first_lag, 0)
        self.assertGreater(abs(chirp.taps[-1, 0]), 1e-9)
        np.testing.assert_allclose(
            np.angle(chirp.taps[:, -chirp.first_lag] * np.exp(-1j * nominal_phase)), 0, atol=1e-5,
        )

    def test_every_channel_matches_link_matrix(self):
        try:
            upstream = load_upstream()
        except FileNotFoundError as exc:
            self.skipTest(str(exc))
        structure = upstream.Structure(n=16, cp=4, active=(-4, -3, -2, -1, 1, 2, 3, 4))
        pulse = upstream.Pulse()
        blocks = 4
        rng = np.random.default_rng(981)
        x = rng.standard_normal(32) + 1j * rng.standard_normal(32)
        for kind in KINDS:
            with self.subTest(kind=kind):
                channel = model_channel(kind, blocks * structure.length, 480_000, seed=71, upstream=upstream)
                link = TimeDomainLink(upstream, structure, pulse, pulse, blocks, channel)
                self.assertEqual(channel.taps.shape[0], link.sample_count + channel.taps.shape[1] - 1)
                np.testing.assert_allclose(link.forward(x), link.effective_matrix() @ x, atol=3e-14)


if __name__ == "__main__":
    unittest.main()
