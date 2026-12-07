"""Adapters for the original waveformDesign time-domain link and OpenNTN worker."""

from dataclasses import dataclass
import importlib
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np


UPSTREAM_COMMIT = "ab6adf60809e98d3a1127de1934c6933075bff45"


def load_upstream(root=None):
    """Load the pinned external waveformDesign checkout without redistributing it."""
    requested = root or os.environ.get("WAVEFORM_DESIGN_ROOT") or Path.home() / "waveformDesign-ntn-source"
    checkout = Path(requested).expanduser().resolve()
    source = checkout / "src"
    if not (source / "waveform_design" / "waveform.py").is_file():
        raise FileNotFoundError(f"Set WAVEFORM_DESIGN_ROOT to the waveformDesign source root: {checkout}")
    marker = checkout / "source-revision.txt"
    if (checkout / ".git").exists():
        revision = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
        changes = subprocess.check_output(
            ["git", "-C", str(checkout), "status", "--porcelain", "--", "src/waveform_design"], text=True
        )
        if changes:
            raise ValueError("The upstream waveformDesign package has local changes")
    elif marker.is_file():
        revision = marker.read_text(encoding="utf-8").strip()
    else:
        raise ValueError("Use the pinned git checkout or a verified source snapshot with source-revision.txt")
    if revision != UPSTREAM_COMMIT:
        raise ValueError(f"waveformDesign must be at {UPSTREAM_COMMIT}; detected {revision}")

    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    modules = {}
    for name in ("waveform", "transmitter", "receiver", "channel", "openntn_channel"):
        module = importlib.import_module(f"waveform_design.{name}")
        if not Path(module.__file__).resolve().is_relative_to(source):
            raise RuntimeError(f"waveform_design.{name} was loaded from a different source")
        modules[name] = module
    waveform, transmitter, receiver, channel, openntn = modules.values()
    return SimpleNamespace(
        root=checkout, revision=revision, Structure=waveform.Structure, Pulse=waveform.Pulse,
        transmit=transmitter.transmit, transmit_oversampled=transmitter.transmit_oversampled,
        qpsk=transmitter.qpsk, receive=receiver.receive, receiver_matrix=receiver.receiver_matrix,
        spectral_metrics=receiver.spectral_metrics, effective_from_taps=receiver.effective_from_taps,
        sample_window=channel.sample_window, OpenNTNChannel=openntn.OpenNTNChannel,
        generate_openntn_channel=openntn.generate_openntn_channel,
    )


def make_openntn(upstream, sample_count, *, seed, sample_rate_hz, model, satellite_doppler_hz,
                 delay_spread_s, terminal_speed_mps, openntn_python=None):
    executable = openntn_python or os.environ.get("OPENNTN_PYTHON")
    return upstream.generate_openntn_channel(
        sample_count, sample_rate_hz=sample_rate_hz, seed=seed, model=model,
        delay_spread_s=delay_spread_s, terminal_speed_mps=terminal_speed_mps,
        backend="openntn21", satellite_doppler_hz=satellite_doppler_hz, python=executable,
    )


@dataclass(frozen=True)
class TimeDomainLink:
    upstream: SimpleNamespace
    structure: object
    tx_pulse: object
    rx_pulse: object
    blocks: int
    channel: object

    def __post_init__(self):
        if not isinstance(self.blocks, int) or self.blocks < 1:
            raise ValueError("blocks must be a positive integer")
        taps = np.asarray(self.channel.taps)
        if taps.ndim != 2 or taps.shape[1] == 0 or taps.shape[0] != self.sample_count + taps.shape[1] - 1:
            raise ValueError("Channel taps must span the complete frame including the propagation tails")
        if not np.all(np.isfinite(taps)) or not -taps.shape[1] < self.channel.first_lag <= 0:
            raise ValueError("Invalid taps or signed first lag")

    @property
    def sample_count(self):
        return self.blocks * self.structure.length

    @property
    def symbol_count(self):
        return self.blocks * len(self.structure.active)

    def tx_matrix(self):
        """Return CP-extended and windowed synthesis from the original transmitter."""
        bins = len(self.structure.active)
        single = self.upstream.transmit(np.eye(bins), self.structure, self.tx_pulse)
        return np.kron(np.eye(self.blocks), single.reshape(bins, self.structure.length).T)

    def rx_matrix(self):
        """Map time samples at the signed frame origin to the symbol grid."""
        single = self.upstream.receiver_matrix(self.structure, self.rx_pulse)
        return np.kron(np.eye(self.blocks), single)

    def channel_matrix(self):
        """Return the signed-lag sample operator on the aligned receive window."""
        n = self.sample_count
        offset = -self.channel.first_lag
        matrix = np.zeros((n, n), dtype=np.complex128)
        rows = np.arange(n)
        for column in range(self.channel.taps.shape[1]):
            tx_indices = rows - (self.channel.first_lag + column)
            valid = (0 <= tx_indices) & (tx_indices < n)
            matrix[rows[valid], tx_indices[valid]] = self.channel.taps[rows[valid] + offset, column]
        return matrix

    def effective_matrix(self):
        """Use the original tap-to-grid builder with the chosen transmit and receive pulses."""
        first_row = -self.channel.first_lag
        return self.upstream.effective_from_taps(
            self.structure, self.tx_pulse, self.blocks,
            self.channel.taps[first_row:first_row + self.sample_count], self.channel.first_lag,
            analysis=self.rx_matrix(),
        )[0]

    def forward(self, symbols, noise=None):
        """Run contiguous time-domain transmit, propagation, aligned AWGN and receive."""
        data = np.asarray(symbols, dtype=np.complex128)
        shape = (self.blocks, len(self.structure.active))
        if data.shape not in ((self.symbol_count,), shape) or not np.all(np.isfinite(data)):
            raise ValueError("Expected a finite flat or block-by-carrier symbol grid")
        sent = self.upstream.transmit(data.reshape(shape), self.structure, self.tx_pulse)
        received = self.upstream.sample_window(
            self.channel.apply(sent), self.channel.first_lag, 0, self.sample_count
        )
        if noise is not None:
            error = np.asarray(noise, dtype=np.complex128)
            if error.shape != (self.sample_count,) or not np.all(np.isfinite(error)):
                raise ValueError("Expected one finite noise sample per aligned time sample")
            received = received + error
        return self.upstream.receive(received, self.blocks, self.structure, self.rx_pulse).ravel()
