"""Replay staged V4 continuity, structural interventions and window statistics."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.linalg import subspace_angles
from scipy.signal import resample


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def close(actual, expected, message, tol=1e-11):
    if not np.allclose(actual, expected, atol=tol, rtol=0):
        raise ValueError(message)


def count_score(method):
    n, e = method["symbols"], method["symbol_errors"]
    if type(n) is not int or type(e) is not int or not 0 <= e <= n or n <= 0:
        raise ValueError("Symbol counts must be nonnegative integers and fit the denominator")
    return e, n


def count_difference(ref, candidate):
    left, n = count_score(ref)
    right, m = count_score(candidate)
    if n != m:
        raise ValueError("Paired symbol denominators differ")
    return (left - right) / n


def window_effects(data):
    grid, spec = data["grid"], data["protocol"]
    expected = len(grid["delay"]) * len(grid["doppler"])
    training = [i * len(grid["doppler"]) + j
                for i in spec["fit_delay_indices"] for j in spec["fit_doppler_indices"]]
    held = sorted(set(range(expected)) - set(training))
    if data["fit_geometry"]["training_sites"] != training or data["fit_geometry"]["held_out_q"] != held:
        raise ValueError("Archived unseen-q split differs from the protocol")
    groups = {i: [] for i in range(expected)}
    for row in data["seed_rows"]:
        groups[row["cell"]].append(row)
    n = grid["draws"]["evaluation"]
    for i, rows in groups.items():
        begin = grid["seeds"]["evaluation_base"] + 1000 * i
        if [r["seed"] for r in rows] != list(range(begin, begin + n)):
            raise ValueError(f"Wrong independent draw count or order at window q={i}")
    picks = np.random.default_rng(spec["bootstrap_seed"]).integers(
        n, size=(spec["bootstrap_draws"], len(held), n))
    result = {}
    for method, metrics in data["summary"].items():
        obs = [count_score(row["scores"][method]) for i in held for row in groups[i]]
        mean = float(np.mean([error / total for error, total in obs]))
        close(mean, metrics["ser"], f"Window SER mismatch for {method}")
        result[method] = {"ser": mean}
        for ref in ("seen_q", "all_q"):
            effects = np.array([[count_difference(r["scores"]["H0_" + ref], r["scores"][method])
                                 for r in groups[i]] for i in held])
            replicates = np.zeros(spec["bootstrap_draws"])
            for j, values in enumerate(effects):
                replicates += values[picks[:, j]].mean(axis=1) / len(held)
            observed = np.quantile(replicates, [.025, .975])
            recorded = metrics["gain_from_" + ref + "_global"]
            close(observed, recorded["ci95"], f"Window CI mismatch for {method}/{ref}")
            close(effects.mean(), recorded["mean"], f"Window contrast mismatch for {method}/{ref}")
            result[method][ref] = {"gain": float(effects.mean()), "ci95": observed.tolist()}
    return {"cells": expected, "held_out_q": held, "scored_seed_count": expected*n,
            "held_out_seed_count": len(held)*n, "summary": result}


def qpsk(seed, n, d):
    real, imag = 2 * np.random.default_rng(seed).integers(0, 2, size=(2, n, d)) - 1
    return (real + 1j * imag) / np.sqrt(2)


def joined_resources(g, words, grid):
    dim = g.shape[0]
    factor = 4
    burst = (words @ g.T).reshape((-1, 2 * dim))
    enriched = resample(burst, factor * burst.shape[1], axis=1)
    power = np.square(np.abs(enriched)).reshape(len(burst), -1, dim * factor // grid["symbols"])
    block_papr = power.max(axis=2) / power.mean(axis=2)
    spectrum_power = np.square(np.abs(np.fft.fft(enriched, axis=1))).sum(axis=0)
    freq = np.fft.fftfreq(enriched.shape[1], d=1/factor)
    cutoff = (max(abs(x) for x in grid["active_bins"]) + .5) / grid["n_fft"]
    oob = spectrum_power[abs(freq) > cutoff].sum() / spectrum_power.sum()
    return np.array([10*np.log10(np.quantile(block_papr, .99)), 10*np.log10(oob)])


def inspect_continuity(root, data, reader):
    grid, spec = data["grid"], data["protocol"]
    rows, metrics = data["rows"], data["reported"]
    dims = grid["symbols"] * len(grid["active_bins"])
    validation = qpsk(data["validation_seed"], data["validation_count"], dims)
    limits = np.array([spec["resource"]["audit_papr_margin_db"], spec["resource"]["audit_oob_margin_db"]])
    old_resource, repaired_resource, fixed_resource = [], [], []
    original_gains, repaired_gains = [], []
    if data["training_seed"] == data["validation_seed"]:
        raise ValueError("Resource validation seed equals fit seed")
    for row in rows:
        cp, fixed, original, repaired = [reader(root/m["raw"])[0] for name in ("cp", "fixed", "original", "repaired")
                                        for m in (row["methods"][name],)]
        energy = np.vdot(cp["G"], cp["G"])
        for case in (fixed, original, repaired):
            close(np.vdot(case["G"], case["G"]), energy, "Equal-energy budget in continuity pair differs")
        ref = joined_resources(cp["G"], validation, grid)
        fixed_delta, original_delta, repaired_delta = (
            joined_resources(c["G"], validation, grid)-ref for c in (fixed, original, repaired))
        if row["validation_passed"]:
            close(repaired_delta, row["stored_repaired_slack"], "Repaired continuity slack disagrees", tol=1e-10)
        old_resource.append(max(original_delta - limits) <= 0)
        repaired_resource.append(max(repaired_delta - limits) <= 0)
        fixed_resource.append(max(fixed_delta - limits) <= 0)
        m = row["methods"]
        original_gains.append(count_difference(m["fixed"]["counts"], m["original"]["counts"]))
        repaired_gains.append(count_difference(m["fixed"]["counts"], m["repaired"]["counts"]))
    n = len(rows)
    bootstrap = spec["independent_bootstrap"]
    indices = np.random.default_rng(bootstrap["seed"]).integers(n, size=(bootstrap["draws"], n))
    intervals = np.quantile(np.asarray(repaired_gains)[indices].mean(axis=1),
                            [bootstrap["alpha"]/2, 1 - bootstrap["alpha"]/2])
    close(intervals, metrics["Fixed_ser_control"]["interval"], "Repaired paired interval differs")
    close(np.mean(repaired_gains), metrics["Fixed_ser_control"]["mean"], "Repaired paired mean differs")
    original = np.asarray(original_gains)
    return {"same_physical_seed_count": n, "validation_words": len(validation),
            "adjacent_frame_pairs": len(validation)//2, "same_validation_original_count": int(sum(old_resource)),
            "same_validation_repaired_count": int(sum(repaired_resource)),
            "same_validation_fixed_count": int(sum(fixed_resource)),
            "original_gain_with_fixed_fallback_on_this_challenge": float(np.mean(original * old_resource)),
            "repaired_gain_vs_fixed": float(np.mean(repaired_gains)), "repaired_gain_ci95": intervals.tolist(),
            "scope": "Post-audit repair scored on the same native physical realizations. No independent physical claim."}


def inspect_structure(root, data, reader):
    contrast = {}
    for seed, archive in data["focused_cases"].items():
        cp, original, right, cp_space, dense_space = [
            reader(root / archive[key])[0]["G"] for key in ("CP", "T8", "T8_fixed_covariance_rotated",
                                                           "CP_subspace_T8_energy", "T8_subspace_CP_energy")]
        close(cp_space.conj().T@cp_space, original.conj().T@original, "CP-subspace intended T8 spectrum differs")
        close(dense_space.conj().T@dense_space, cp.conj().T@cp, "T8-subspace intended CP spectrum differs")
        close(subspace_angles(cp, cp_space), 0, "CP-subspace intervention changed span")
        close(subspace_angles(original, dense_space), 0, "T8-subspace intervention changed span")
        close(right@right.conj().T, original@original.conj().T, "Right basis intervention changed covariance")
        contrast[seed] = {"matrix_attributes_reproduced": True,
                          "CP_T8_largest_principal_angle_rad": float(subspace_angles(cp, original).max())}
    rows = [r for r in data["compression"]["records"] if r["basis"] == "oracle_pca" and r["requested_kt"] == 8]
    if len(rows) != len({r["seed"] for r in rows}) or len(rows) != data["compression"]["eligible_cases"]:
        raise ValueError("Incomplete held-out projections")
    cp = {r["seed"]: r["methods"]["CP"] for r in data["interventions"]}
    deltas = [count_difference(cp[r["seed"]], r["rank_receivers"]["32"]) for r in rows]
    fallback = [d if r["feasible"] else 0 for d, r in zip(deltas, rows, strict=True)]
    rank = [r["actual_kt"] for r in rows]
    return {"matrix_interventions": contrast, "eligible_cases": len(rows), "available_dimensions": rank,
            "feasible_cases": sum(r["feasible"] for r in rows),
            "dictionary_real_values": sorted({r["dictionary_real_values"] for r in rows}),
            "mean_gain_vs_cp_all_projections": float(np.mean(deltas)),
            "mean_gain_vs_cp_with_cp_fallback": float(np.mean(fallback)),
            "scope": "Opposite-parity basis fit. Projection coefficients use the held-out dense target."}


def replay(root):
    raw = runpy.run_path(str(root/"evidence_replay.py"))["replay"](root)
    reader = runpy.run_path(str(root/"reference"/"independent_reference.py"))["load_case"]
    return {"archive": raw,
            "window": window_effects(read(root/"counts/window_mapping.json")),
            "continuity": inspect_continuity(root, read(root/"counts/resource_continuity.json"), reader),
            "structure": inspect_structure(root, read(root/"diagnostics/operator_structure.json"), reader)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = replay(args.bundle)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{result['archive']['cases_replayed']} raw cases verified")
    for key in ("continuity", "structure"):
        print(key, result[key])


if __name__ == "__main__":
    main()
