"""Validate the reused time-domain link against a multi-symbol matrix and noise model."""

import argparse
import json
from pathlib import Path

import numpy as np

from .link import TimeDomainLink, load_upstream, make_openntn
from .matrix import noise_covariance, partition, probe


TOLERANCE = 1e-10
NOISE_VARIANCE = 0.14
NOISE_TRIALS = 32768
NOISE_TOLERANCE = 0.08
WINDOW = (0.10, -0.05, 0.03, 0.02)


def constant_channel(upstream, count, coefficients):
    coefficients = np.asarray(coefficients, dtype=np.complex128)
    taps = np.tile(coefficients, (count + len(coefficients) - 1, 1))
    return upstream.OpenNTNChannel(taps, 0, np.arange(len(coefficients)), {}, {"synthetic": True})


def difference(got, reference):
    return float(np.linalg.norm(got - reference) / max(1.0, np.linalg.norm(reference)))


def report_link(link, rng):
    matrix = link.effective_matrix()
    receive = link.rx_matrix()
    tx = link.tx_matrix()
    probed = probe(link.forward, link.symbol_count)
    explicit_product = receive @ link.channel_matrix() @ tx
    grid = link.upstream.qpsk(rng, link.blocks, link.structure).ravel()
    raw_noise = np.sqrt(NOISE_VARIANCE / 2) * (
        rng.standard_normal((NOISE_TRIALS, link.sample_count))
        + 1j * rng.standard_normal((NOISE_TRIALS, link.sample_count))
    )
    parts = partition(matrix, link.blocks, len(link.structure.active))
    components = {"desired": parts.desired, "ici": parts.ici, "isi": parts.isi}
    energies = {name: float(np.sum(np.abs(value) ** 2)) for name, value in components.items()}
    noise = noise_covariance(receive, NOISE_VARIANCE, reference_norm=1.0)
    covariance = noise.covariance
    compressed_noise = raw_noise @ receive.T
    sample_covariance = compressed_noise.T @ compressed_noise.conj() / NOISE_TRIALS

    # LMMSE after the original analysis stage; include the covariance of its colored noise.
    equalizer = np.linalg.solve(matrix @ matrix.conj().T + covariance, matrix).conj().T
    effective_equalizer = equalizer @ matrix
    equalized = partition(effective_equalizer, link.blocks, len(link.structure.active))
    equalized_noise = noise_covariance(equalizer @ receive, NOISE_VARIANCE, reference_norm=1.0)
    reference_equalized_noise = equalizer @ covariance @ equalizer.conj().T
    simulated = equalizer @ link.forward(grid, raw_noise[0])
    hard = (np.where(simulated.real >= 0, 1, -1) + 1j * np.where(simulated.imag >= 0, 1, -1)) / np.sqrt(2)
    residuals = {
        "upstream_vs_time_impulses": difference(matrix, probed),
        "upstream_vs_explicit_signed_lag_product": difference(matrix, explicit_product),
        "reconstructed_partition": difference(sum(components.values()), matrix),
        "noisy_forward": difference(link.forward(grid, raw_noise[0]), matrix @ grid + receive @ raw_noise[0]),
        "equalized_noisy_forward": difference(simulated, effective_equalizer @ grid + equalizer @ receive @ raw_noise[0]),
        "equalized_noise_covariance": difference(equalized_noise.covariance, reference_equalized_noise),
        "tx_expected_energy_per_symbol": abs(float(np.sum(np.abs(tx) ** 2)) / link.symbol_count - 1),
    }
    covariance_error = float(np.linalg.norm(sample_covariance - covariance) / np.linalg.norm(covariance))
    return {
        "matrix_shape": list(matrix.shape), "signal_ici_isi_energy": energies,
        "energy_per_output": {name: np.sum(np.abs(part) ** 2, axis=1).tolist() for name, part in components.items()},
        "analysis_noise_variance": np.diag(covariance).real.tolist(),
        "analysis_noise_enhancement_vs_unit_norm": noise.noise_enhancement.tolist(),
        "analysis_noise_offdiagonal_energy": float(np.linalg.norm(covariance - np.diag(np.diag(covariance))) ** 2),
        "equalized_noise_variance": np.diag(equalized_noise.covariance).real.tolist(),
        "equalized_signal_ici_isi_energy": {
            "desired": float(np.linalg.norm(equalized.desired) ** 2),
            "ici": float(np.linalg.norm(equalized.ici) ** 2),
            "isi": float(np.linalg.norm(equalized.isi) ** 2),
        },
        "noise_covariance_relative_error": covariance_error,
        "full_lmmse_frame_symbol_errors_diagnostic": int(np.count_nonzero(hard != grid)),
        "residuals": residuals,
        "passed": max(residuals.values()) <= TOLERANCE and covariance_error <= NOISE_TOLERANCE,
    }


def run(upstream, worker):
    structure = upstream.Structure(n=32, cp=4, active=(-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6))
    blocks = 5
    count = blocks * structure.length
    rng = np.random.default_rng(16801)
    pulses = {"cp_ofdm": upstream.Pulse(), "windowed_ofdm": upstream.Pulse(WINDOW, 0.25)}
    scenarios = {
        "identity": constant_channel(upstream, count, (1.0,)),
        "cp_covered_static": constant_channel(upstream, count, (1.0, 0.10 + 0.20j, 0.25 - 0.05j)),
        "cp_overflow_static": constant_channel(upstream, count, (1.0, 0, 0, 0, 0, 0, 0.4j)),
    }
    parameters = {
        "model": "B", "seed": 16802, "sample_rate_hz": 1.92e6, "satellite_doppler_hz": -29634.972721962,
        "delay_spread_s": 1e-6, "terminal_speed_mps": 20.0,
    }
    channel = make_openntn(upstream, count, openntn_python=worker, **parameters)
    repeated = make_openntn(upstream, count, openntn_python=worker, **parameters)
    replay = (np.array_equal(channel.taps, repeated.taps)
              and np.array_equal(channel.path_delays_s, repeated.path_delays_s)
              and channel.first_lag == repeated.first_lag and channel.source == repeated.source)
    scenarios["openntn_tdl_b"] = channel
    cases = {}
    for name, propagation in scenarios.items():
        cases[name] = {}
        for name_pulse, pulse in pulses.items():
            link = TimeDomainLink(upstream, structure, pulse, pulse, blocks, propagation)
            cases[name][name_pulse] = report_link(link, rng)

    identity_ok = all(
        r["signal_ici_isi_energy"]["ici"] < TOLERANCE and r["signal_ici_isi_energy"]["isi"] < TOLERANCE
        and abs(r["signal_ici_isi_energy"]["desired"] - blocks * len(structure.active)) < TOLERANCE
        for r in cases["identity"].values()
    )
    static = scenarios["cp_covered_static"].taps[0]
    expected = np.exp(-2j * np.pi * np.outer(structure.active, np.arange(len(static))) / structure.n) @ static
    static_link = TimeDomainLink(upstream, structure, pulses["cp_ofdm"], pulses["cp_ofdm"], blocks,
                                 scenarios["cp_covered_static"])
    covered_error = difference(static_link.effective_matrix(), np.diag(np.tile(expected, blocks)))
    stress = cases["openntn_tdl_b"]["cp_ofdm"]["signal_ici_isi_energy"]
    controls = {
        "identity_diagonal": identity_ok,
        "covered_cp_matches_analytic_fft": covered_error <= TOLERANCE,
        "overflow_cp_detects_isi": cases["cp_overflow_static"]["cp_ofdm"]["signal_ici_isi_energy"]["isi"] > 1e-3,
        "openntn_has_nonzero_ici_and_isi": min(stress["ici"], stress["isi"]) > 1e-3,
        "openntn_same_seed_replay": replay,
    }
    return {
        "passed": all(controls.values()) and all(r["passed"] for scenario in cases.values() for r in scenario.values()),
        "upstream_commit": upstream.revision, "structure": {
            "n": structure.n, "cp": structure.cp, "active": list(structure.active), "blocks": blocks,
        },
        "noise_variance_per_complex_time_sample": NOISE_VARIANCE, "noise_trials": NOISE_TRIALS,
        "numerical_tolerance": TOLERANCE, "noise_covariance_relative_tolerance": NOISE_TOLERANCE,
        "openntn": {"parameters": channel.parameters, "source": channel.source,
                    "lag_bounds": [channel.first_lag, channel.first_lag + channel.taps.shape[1] - 1],
                    "tap_shape": list(channel.taps.shape), "path_delays_s": channel.path_delays_s.tolist()},
        "controls": controls, "covered_cp_analytical_fft_error": covered_error,
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-root", type=Path)
    parser.add_argument("--openntn-python", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/ntn-link-validation.json"))
    args = parser.parse_args()
    result = run(load_upstream(args.upstream_root), args.openntn_python)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    text = json.dumps(result, indent=2, allow_nan=False)
    args.output.write_text(text + "\n", encoding="utf-8")
    print(json.dumps({"passed": result["passed"], "controls": result["controls"], "output": str(args.output)}))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
