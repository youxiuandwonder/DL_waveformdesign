"""Replay claim-indexed V3/V4 evidence with Python, NumPy and SciPy."""

import argparse
from hashlib import file_digest
from itertools import product
import json
from pathlib import Path, PurePosixPath
import runpy

import numpy as np
from scipy.linalg import solve


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_files(root, manifest):
    for relative, checksum in manifest["files"].items():
        path = PurePosixPath(relative)
        require(not path.is_absolute() and ".." not in path.parts and path.as_posix() == relative,
                f"Invalid bundled path: {relative}")
        actual = (root / relative).resolve()
        require(actual.is_relative_to(root), f"Bundle path outside its root: {relative}")
        require(sha(actual) == checksum, f"SHA-256 mismatch: {relative}")


def symbol_counts(row):
    error, total = row["symbol_errors"], row["symbols"]
    require(type(error) is int and type(total) is int and 0 <= error <= total and total > 0,
            "Invalid integer symbol counts")
    return error, total


def replay_counts(path):
    spec = read(path)
    results = {}
    for comparison in spec["comparisons"]:
        rows = comparison["rows"]
        seeds = [row["seed"] for row in rows]
        require(seeds == comparison["expected_seeds"] and len(set(seeds)) == len(seeds), "Wrong physical seeds")
        effects = []
        for row in rows:
            ref, nr = symbol_counts(row["reference"])
            candidate, nc = symbol_counts(row["candidate"])
            require(nr == nc, "Different paired symbol counts")
            effects.append((candidate - ref) / nr)
        samples = np.asarray(effects)
        rng = np.random.default_rng(comparison["bootstrap_seed"])
        draw = rng.integers(len(samples), size=(comparison["bootstrap_draws"], len(samples)))
        outcomes = np.sort(samples[draw].mean(axis=1))
        tail = comparison["ci_tail"]
        bounds = np.interp([tail, 1 - tail], np.linspace(0, 1, len(outcomes)), outcomes)
        mean = float(samples.mean())
        require(np.allclose(bounds, comparison["stored_ci"], rtol=0, atol=1e-12), "Archived confidence interval differs")
        require(abs(mean - comparison["stored_mean"]) <= 1e-12, "Archived mean differs")
        results[comparison["comparison"]] = dict(n_physical_seeds=len(rows), mean=mean, interval=bounds.tolist())
    return results


def full_lmmse(steering, covariance, supports):
    b = np.zeros((steering.shape[1], steering.shape[0]), dtype=steering.dtype)
    observation_covariance = covariance + steering @ steering.conj().T
    for row, columns in enumerate(supports):
        b[row, columns] = solve(observation_covariance[np.ix_(columns, columns)],
                                steering[columns, row], assume_a="pos").conj()
    return b


def historical_ablation(aged, oracle, expected, reference):
    report, terms = reference["reconstruct"](aged)
    hard = reference["decisions"]
    lattice = aged["symbol_index"]
    words = aged["x"]
    diag = terms["K_eff"].diagonal()
    phase = np.array([np.angle(diag[lattice == row].sum()) for row in lattice])
    rotation = {"none": 1, "common": np.exp(-1j * np.angle(diag.sum())),
                "per_symbol": np.exp(-1j * phase)}
    desired = words * diag
    ici = words @ terms["ici"].T
    isi = words @ terms["isi"].T
    noise = terms["noise_out"]
    factorial = {}
    for label, i, j, n in product(rotation, (0, 1), (0, 1), (0, 1)):
        observed = (desired + i * ici + j * isi + n * noise) * rotation[label]
        key = f"{label}:ici{i}:isi{j}:noise{n}"
        count, total = symbol_counts(expected["factorial"][key])
        actual = hard(observed, words)
        require(actual["symbol_errors"] == count and actual["symbols"] == total, f"Legacy intervention differs: {key}")
        factorial[key] = actual["ser"]
    steering = aged["A"] @ aged["H_true"] @ aged["G"]
    covariance = aged["Cn"] * (aged["A"] @ aged["A"].conj().T)
    supports = [np.arange(len(covariance))] * steering.shape[1]
    b = full_lmmse(steering, covariance, supports)
    observed_8 = hard(oracle["x_hat"], words)["ser"]
    observed_9 = hard((aged["y"] @ aged["A"].T) @ b.T, words)["ser"]
    require(observed_8 == expected["controls"]["A8_fresh_joint_oracle"]["ser"], "A8 fresh oracle differs")
    require(observed_9 == expected["controls"]["A9_same_tx_fresh_rx_oracle"]["ser"], "A9 fixed TX fresh RX differs")
    return {"observed_ser": report["decisions"]["ser"], "common_phase_ser": factorial["common:ici1:isi1:noise1"],
            "A8_fresh_joint": observed_8, "A9_same_tx_fresh": observed_9, "verified_factorial": len(factorial)}


def paired_snapshot(root, pair, cases, reference):
    paths = [root / cases[case_id]["raw_arrays"] for case_id in pair["cases"]]
    archived = [reference["load_case"](p)[0] for p in paths]
    for name in pair["shared_arrays"]:
        require(all(np.array_equal(archived[0][name], item[name]) for item in archived[1:]),
                f"{pair['pair_id']} is unpaired for {name}")
    realized = [reference["decisions"](item["x_hat"], item["x"]) for item in archived]
    result = {"cases": pair["cases"], "ser": [item["ser"] for item in realized]}
    if "integer_rows" in pair:
        for saved, actual in zip(pair["integer_rows"], realized, strict=True):
            require(symbol_counts(saved) == symbol_counts(actual), "Case differs from its linked integer row")
    if "historical_ablation" in pair:
        result["interventions"] = historical_ablation(*archived, read(root / pair["historical_ablation"]), reference)
    if pair.get("orthogonality_check"):
        a, b = archived

        def off_diagonal(v):
            gram = v.conj().T @ v
            return np.linalg.norm(gram - np.diag(gram.diagonal())) ** 2

        a_basis, b_basis = (off_diagonal(item["G"]) for item in archived)
        covariance_error = np.linalg.norm(a["G"] @ a["G"].conj().T - b["G"] @ b["G"].conj().T)
        require(covariance_error < 1e-10 and b_basis < a_basis and realized[1]["ser"] > realized[0]["ser"],
                f"{pair['pair_id']} failed its strict-orthogonality counterexample")
        result.update(tx_gram_offdiagonal_before=float(a_basis), tx_gram_offdiagonal_after=float(b_basis),
                      tx_covariance_residual=float(covariance_error))
    return result


def replay(root):
    root = root.resolve(strict=True)
    manifest = read(root / "manifest.json")
    check_files(root, manifest)
    catalog = read(root / "claim_index.json")
    reference = runpy.run_path(str(root / "reference" / "independent_reference.py"))
    cases, pairs, experiments = (catalog[k] for k in ("cases", "paired_cases", "experiments"))
    ordered = sorted(cases.values(), key=lambda case: case["raw_arrays"])
    actual_cases = {p.relative_to(root).as_posix() for p in (root / "cases").rglob("*.npz")}
    require(actual_cases == {r["raw_arrays"] for r in ordered}, "Original matrices differ from the indexed case set")
    peak = 0.0
    for case in ordered:
        checked = reference["verify_case"](root / case["raw_arrays"])
        require(checked["case_id"] == case["case_id"] and checked["verified"], "Case ID differs from archive")
        peak = max(peak, checked["reconstruction_errors"]["x_hat"]["max_abs"])
    results = {name: paired_snapshot(root, pair, cases, reference) for name, pair in pairs.items()}
    for claim in catalog["claims"]:
        for experiment in claim["experiment_ids"]:
            entry = experiments[experiment]
            require(all(pair in pairs for pair in entry["paired_case_ids"]), f"Invalid pair reference for {experiment}")
            if entry["paired_case_ids"]:
                require(entry["independent_verification"] == "verification.json", "Missing independent report link")
    stats = {}
    if (root / "counts" / "native_t4.json").exists():
        mod = runpy.run_path(str(root / "reference" / "independent_statistics.py"))
        stats["native_T4"] = mod["verify_native_confirmation"](read(root / "counts" / "native_t4.json"))
    if (root / "counts" / "native_t5.json").exists():
        mod = runpy.run_path(str(root / "reference" / "phase4_statistics.py"))
        stats["phase4"] = mod["verify"](read(root / "counts" / "native_t5.json"),
                                        read(root / "counts" / "synthetic_fixed.json"))
    for name in ("aging_fixed", "aging_extension", "native_continuity_confirmation"):
        if (root / "counts" / f"{name}.json").exists():
            stats[name] = replay_counts(root / "counts" / f"{name}.json")
    return {"verified": True, "cases_replayed": len(ordered), "pairs_verified": len(results),
            "maximum_absolute_xhat_residual": peak, "paired_cases": results, "statistics": stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = replay(args.bundle)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified {report['cases_replayed']} raw cases and {report['pairs_verified']} matched groups.",
          flush=True)


if __name__ == "__main__":
    main()
