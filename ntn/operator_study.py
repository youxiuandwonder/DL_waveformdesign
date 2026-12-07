"""Run the preregistered NTN P1 operator reference and held-out SER–K study."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from .learn_dictionaries import fit_dictionaries
from .link import TimeDomainLink, load_upstream, make_openntn
from .operator_opt import fit_receiver, optimize
from .operators import rx_shift_basis, tx_cosine_basis, tx_window
from .resource_scan import (
    ACTIVE, BLOCKS, CP, N, NOISE_VARIANCE, OCCUPIED_EDGE, OOB_LIMIT_DB, OVERSAMPLING,
    PAPR_LIMIT_DB, RESOURCE_FRAMES, RESOURCE_SEED, SAMPLE_COUNT, SAMPLE_RATE_HZ,
    SCENARIOS, SPECTRAL_CONVERGENCE_DB, SYMBOL_COUNT,
)

DEV_SEED = 410000
TEST_SEED = 420000
REPEATS = 3
FRAMES = 192
K_VALUES = (1, 2, 4, 6, 9)
EPSILON = 0.005
MIN_REFERENCE_GAIN = 0.002
MAX_CANONICAL = 0.15
INTEGRATED_ENERGY_RTOL = 0.001


class ResourceScreen:
    """Evaluate all operator candidates on the same paired oversampled frames."""

    def __init__(self, upstream, structure):
        self.length = structure.length
        rng = np.random.default_rng(RESOURCE_SEED)
        frames = [upstream.qpsk(rng, BLOCKS, structure) for _ in range(RESOURCE_FRAMES)]
        self.probes = {}
        for factor in OVERSAMPLING:
            shape = (len(frames), BLOCKS, self.length * factor)
            samples = np.stack([upstream.transmit_oversampled(q, structure, upstream.Pulse(), factor)
                                for q in frames]).reshape(shape)
            frequencies = np.fft.fftfreq(SAMPLE_COUNT * factor, 1 / factor)
            self.probes[factor] = samples, np.abs(frequencies) > OCCUPIED_EDGE
        self.baseline = self.levels(np.zeros(1))
        self.cache = {}

    def levels(self, canonical):
        records = []
        for factor, (samples, mask) in self.probes.items():
            window = tx_window(self.length, canonical, factor)
            values = samples * window
            powers = np.abs(values) ** 2
            spectral = np.abs(np.fft.fft(values.reshape(len(samples), -1), axis=1)) ** 2
            oob = 10 * np.log10(spectral[:, mask].sum() / spectral.sum())
            papr = 10 * np.log10(powers.max(axis=2) / powers.mean(axis=2))
            energy = float(np.mean(window ** 2))
            records.append((float(oob), papr, energy))
        return records

    def measure(self, canonical):
        key = tuple(np.asarray(canonical).round(12))
        if key in self.cache:
            return self.cache[key]
        levels = self.levels(canonical)
        base = tx_window(self.length, canonical)
        high_oob, high_papr, _ = levels[-1]
        base_oob, base_papr, _ = self.baseline[-1]
        record = {
            "max_abs_standard_coefficient": float(np.max(np.abs(canonical), initial=0)),
            "base_energy_relative_error": abs(float(np.mean(base ** 2)) - 1),
            "oversampled_energy_relative_error": max(abs(level[2] - 1) for level in levels),
            "oob_increase_db": high_oob - base_oob,
            "papr_increase_db": float(high_papr.max() - base_papr.max()),
            "oob_convergence_db": abs(high_oob - levels[0][0]),
            "papr_convergence_db": float(np.max(np.abs(high_papr - levels[0][1]))),
        }
        record["passed"] = all((
            record["max_abs_standard_coefficient"] <= MAX_CANONICAL + 1e-10,
            record["base_energy_relative_error"] <= 1e-10,
            record["oversampled_energy_relative_error"] <= INTEGRATED_ENERGY_RTOL,
            record["oob_increase_db"] <= OOB_LIMIT_DB,
            record["papr_increase_db"] <= PAPR_LIMIT_DB,
            record["oob_convergence_db"] <= SPECTRAL_CONVERGENCE_DB,
            record["papr_convergence_db"] <= SPECTRAL_CONVERGENCE_DB,
        ))
        self.cache[key] = record
        return record


def sample_channels(upstream, phase, worker, workers):
    base_seed = {"development": DEV_SEED, "test": TEST_SEED}[phase]
    jobs = [(name, doppler, spread, base_seed + 1000 * index + rep)
            for index, (name, (doppler, spread)) in enumerate(SCENARIOS.items()) for rep in range(REPEATS)]

    def generate(job):
        name, doppler, spread, seed = job
        response = make_openntn(
            upstream, SAMPLE_COUNT, seed=seed, sample_rate_hz=SAMPLE_RATE_HZ, model="A",
            satellite_doppler_hz=doppler, delay_spread_s=spread, terminal_speed_mps=0, openntn_python=worker,
        )
        return name, seed, response

    with ThreadPoolExecutor(max_workers=workers) as pool:
        yield from pool.map(generate, jobs)


def initial_matrices(upstream, structure, channel):
    flat = upstream.Pulse()
    link = TimeDomainLink(upstream, structure, flat, flat, BLOCKS, channel)
    analysis = link.rx_matrix()
    synthesis = link.tx_matrix()
    left = analysis @ link.channel_matrix()
    noise = NOISE_VARIANCE * (analysis @ analysis.conj().T)
    np.testing.assert_allclose(left @ synthesis, link.effective_matrix(), atol=1e-10, rtol=0)
    return left, synthesis, noise, analysis


def score_frames(rx, matrix, symbols, observations):
    decided = (symbols @ matrix.T + observations) @ rx.T
    hard = (np.where(decided.real >= 0, 1, -1) + 1j * np.where(decided.imag >= 0, 1, -1)) / np.sqrt(2)
    errors = int(np.count_nonzero(hard != symbols))
    return {"errors": errors, "symbols": symbols.size, "ser": errors / symbols.size}


def solve(left, synthesis, noise, full_basis, screen, directions, atoms, seed, e4=False):
    def feasible(theta, _window):
        canonical = directions @ theta
        if np.max(np.abs(canonical), initial=0) > MAX_CANONICAL + 1e-10:
            return False
        return screen.measure(canonical)["passed"]

    bound = MAX_CANONICAL if e4 else np.sqrt(full_basis.shape[1]) * MAX_CANONICAL
    result = optimize(
        left, synthesis, noise, full_basis @ directions, BLOCKS, atoms=atoms, feasible=feasible,
        n_random=4 if e4 else 2, seed=seed, bounds=(-bound, bound), maxiter=55, shrink_steps=8,
    )
    canonical = directions @ result.theta
    return result, canonical


def run(upstream, worker, workers, dictionary_output=None):
    structure = upstream.Structure(n=N, cp=CP, active=ACTIVE)
    full = tx_cosine_basis(structure.length)
    identity = np.eye(full.shape[1])
    screen = ResourceScreen(upstream, structure)
    assert screen.measure(np.zeros(full.shape[1]))["passed"]
    fit_tx, fit_rx, dev_records, cases = [], [], [], []
    for family, seed, channel in sample_channels(upstream, "development", worker, workers):
        left, synthesis, noise, _ = initial_matrices(upstream, structure, channel)
        reference, canonical = solve(left, synthesis, noise, full, screen, identity, None, seed, e4=True)
        fit_tx.append(canonical)
        fit_rx.append(reference.rx)
        dev_records.append({"family": family, "seed": seed, "mse": reference.mse,
                            "canonical_coefficients": canonical.tolist(), "traces": reference.trace})
        print(f"P1 development {family} seed {seed}: E4 MSE {reference.mse:.6f}", file=sys.stderr, flush=True)
    dictionaries = fit_dictionaries(np.stack(fit_tx), np.stack(fit_rx), rx_shift_basis(BLOCKS, ACTIVE), max_k=max(K_VALUES))
    if dictionary_output is not None:
        dictionary_output.parent.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for name, pair in dictionaries.items():
            arrays[f"{name}_tx_directions"] = pair.tx_directions
            arrays[f"{name}_rx_atoms"] = pair.rx_atoms
        np.savez_compressed(dictionary_output, **arrays)
    for family, seed, channel in sample_channels(upstream, "test", worker, workers):
        left, synthesis, noise, analysis = initial_matrices(upstream, structure, channel)
        rng = np.random.default_rng(seed + 100000)
        symbols = upstream.qpsk(rng, BLOCKS * FRAMES, structure).reshape(FRAMES, SYMBOL_COUNT)
        raw_noise = np.random.default_rng(seed + 200000).standard_normal((2, FRAMES, SAMPLE_COUNT))
        observations = np.sqrt(NOISE_VARIANCE / 2) * (raw_noise[0] + 1j * raw_noise[1]) @ analysis.T
        cp_matrix = left @ synthesis
        cp_rx, cp_mse = fit_receiver(cp_matrix, noise)
        cp = {**score_frames(cp_rx, cp_matrix, symbols, observations), "mse": cp_mse}
        reference, canonical = solve(left, synthesis, noise, full, screen, identity, None, seed, e4=True)
        e4 = score_frames(reference.rx, reference.effective, symbols, observations)
        e4 = {**e4, "mse": reference.mse, "canonical_coefficients": canonical.tolist(),
              "resources": screen.measure(canonical), "traces": reference.trace}
        methods = {}
        full_refits = []
        for method, pair in dictionaries.items():
            curve = []
            for k in K_VALUES:
                optimum, coeff = solve(left, synthesis, noise, full, screen, pair.tx_directions[:, :k],
                                       pair.rx_atoms[:k], seed, e4=False)
                metrics = score_frames(optimum.rx, optimum.effective, symbols, observations)
                valid_rows = np.linalg.norm(pair.rx_atoms[:k], axis=-1) > 1e-12
                resources = screen.measure(coeff)
                curve.append({
                    **metrics, "k": k, "mse": optimum.mse,
                    "nominal_rx_complex_coefficients": int(np.count_nonzero(valid_rows)),
                    "canonical_coefficients": coeff.tolist(), "resources": resources,
                    "traces": optimum.trace,
                })
                # Every feasible low-dimensional window also belongs to the full TX search space.
                full_rx, full_mse = fit_receiver(optimum.effective, noise)
                full_refits.append({"method": method, "k": k, "mse": full_mse,
                                    **score_frames(full_rx, optimum.effective, symbols, observations),
                                    "canonical_coefficients": coeff.tolist(), "resources": resources})
            methods[method] = {"curve": curve}
        initial = e4
        refined = min(full_refits, key=lambda point: point["mse"])
        if refined["mse"] < e4["mse"] - 1e-12:
            e4 = {**refined, "traces": initial["traces"], "source": "full_rx_refit_at_feasible_dictionary_window"}
        else:
            e4 = {**initial, "source": "independent_multistart"}
        gain = cp["ser"] - e4["ser"]
        for method in methods.values():
            for entry in method["curve"]:
                entry["excess_ser"] = entry["ser"] - e4["ser"]
                entry["retained_gain"] = (cp["ser"] - entry["ser"]) / gain if gain >= MIN_REFERENCE_GAIN else None
            method["k_epsilon"] = next((entry["k"] for entry in method["curve"] if entry["excess_ser"] <= EPSILON), None)
        cases.append({"family": family, "seed": seed, "openntn_parameters": channel.parameters,
                      "openntn_versions": channel.source, "baseline_cp_full_rx": cp, "e4": e4,
                      "e4_independent_multistart": initial, "e4_full_receiver_refits": full_refits,
                      "e4_ser_gain_vs_cp": gain, "dictionaries": methods})
        print(f"P1 holdout {family} seed {seed}: E4 SER {e4['ser']:.6f}", file=sys.stderr, flush=True)
    passed = all(c["e4"]["resources"]["passed"] and all(
        point["resources"]["passed"] and point["mse"] >= c["e4"]["mse"] - 1e-10
        for result in c["dictionaries"].values() for point in result["curve"]
    ) for c in cases)
    qualified = [method for method in dictionaries if all(
        (value := record["dictionaries"][method]["k_epsilon"]) is not None and value <= 2 for record in cases
    )]
    return {"technical_passed": passed, "shared_k2_supported": bool(qualified), "qualified_methods": qualified,
            "upstream_commit": upstream.revision, "epsilon_absolute_ser": EPSILON,
            "minimum_reference_gain": MIN_REFERENCE_GAIN, "k_values": K_VALUES, "frames_per_case": FRAMES,
            "development": dev_records, "test": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-root", type=Path)
    parser.add_argument("--openntn-python", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("results/ntn-operator-study.json"))
    parser.add_argument("--dictionary-output", type=Path, default=Path("results/ntn-operator-dictionaries.npz"))
    args = parser.parse_args()
    if not 1 <= args.workers <= 2:
        parser.error("choose one or two CPU OpenNTN workers")
    report = run(load_upstream(args.upstream_root), args.openntn_python, args.workers, args.dictionary_output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("technical_passed", "shared_k2_supported", "qualified_methods")}))
    if not report["technical_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
