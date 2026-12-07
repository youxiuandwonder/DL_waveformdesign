"""Confirm joint DFT selection and test frozen subspaces on structured channels."""

import json
from pathlib import Path

import numpy as np

from stage_b import CONTROL_TOLERANCE, MINIMUM_GAP, linear_gain, paired_gap, qpsk_ser
from structured_channel import FAMILIES, dft_basis, draw_channels

B_SEEDS = (6101, 6102, 6103, 6104)
C_SEEDS = (6201, 6202, 6203, 6204)
D_SEEDS = (6301, 6302, 6303, 6304)
DEVELOPMENT_BATCHES = (("two_mode", 6001), ("shifted", 6002))
DEVELOPMENT_COUNT = 2048
EVALUATION_COUNT = 1024
SNR_DB = (-4, 0)
MINIMUM_RETENTION = 0.50
LEAKAGE_EPSILON = 0.10
OUTPUT = Path(__file__).resolve().parents[1] / "results" / "stage-bcd-structured.json"


def fit_dictionaries():
    development = np.concatenate([
        draw_channels(seed, family, DEVELOPMENT_COUNT)
        for family, seed in DEVELOPMENT_BATCHES
    ])
    rows = development.reshape(-1, development.shape[-1])
    eigenvalues, eigenvectors = np.linalg.eigh(rows.conj().T @ rows / len(rows))
    pca = eigenvectors[:, ::-1]
    columns = np.arange(pca.shape[1])
    anchors = pca[np.abs(pca).argmax(axis=0), columns]
    pca = pca * (anchors.conj() / np.abs(anchors))
    return {"physical_dft": dft_basis(), "pca": pca}, eigenvalues[::-1]


def evaluate_b():
    cases = []
    for seed in B_SEEDS:
        baseline, joint, alternating, full_rx_error = linear_gain(
            draw_channels(seed, "two_mode", EVALUATION_COUNT)
        )
        for snr in SNR_DB:
            joint_ser = qpsk_ser(joint, snr)
            sequential_gap = paired_gap(qpsk_ser(baseline, snr), joint_ser)
            cases.append({
                "family": "two_mode",
                "seed": seed,
                "snr_db": snr,
                "sequential": sequential_gap,
                "alternating": paired_gap(qpsk_ser(alternating, snr), joint_ser),
                "full_rx_max_gain_discrepancy": full_rx_error,
                "passed": sequential_gap["ci95"][0] >= MINIMUM_GAP
                and full_rx_error <= CONTROL_TOLERANCE,
            })
    return {"passed": all(case["passed"] for case in cases), "cases": cases}


def evaluate_subspaces(families, seeds, dictionaries):
    cases = []
    gain_checks = []
    for family in families:
        for seed in seeds:
            channels = draw_channels(seed, family, EVALUATION_COUNT)
            baseline, _, _, _ = linear_gain(channels)
            row_power = np.sum(np.abs(channels) ** 2, axis=-1)
            e4 = row_power.max(axis=1)
            total_energy = row_power.sum()
            gains = {}
            for method, basis in dictionaries.items():
                beam_power = np.abs(channels @ basis) ** 2
                gains[method] = np.cumsum(beam_power, axis=-1).max(axis=1)
                energy_by_k = np.cumsum(beam_power.sum(axis=(0, 1)))
                leakage = np.clip(1 - energy_by_k / total_energy, 0, 1)
                full_dimension_error = float(np.max(np.abs(gains[method][:, -1] - e4)))
                orthonormality_error = float(np.max(np.abs(
                    basis.conj().T @ basis - np.eye(basis.shape[1])
                )))
                gain_checks.append({
                    "family": family,
                    "seed": seed,
                    "method": method,
                    "full_dimension_e4_max_gain_error": full_dimension_error,
                    "orthonormality_max_error": orthonormality_error,
                    "passed": max(full_dimension_error, orthonormality_error) <= CONTROL_TOLERANCE,
                    "relative_energy_leakage_by_k": leakage.tolist(),
                    "minimum_k_at_leakage_epsilon": next(
                        (k for k, value in enumerate(leakage, start=1) if value <= LEAKAGE_EPSILON),
                        None,
                    ),
                })
            for snr in SNR_DB:
                baseline_ser = qpsk_ser(baseline, snr)
                e4_ser = qpsk_ser(e4, snr)
                e4_improvement = float(np.mean(baseline_ser - e4_ser))
                subspaces = []
                for method, prefix_gains in gains.items():
                    for k, gain in enumerate(prefix_gains.T, start=1):
                        ser = qpsk_ser(gain, snr)
                        improvement = float(np.mean(baseline_ser - ser))
                        retention = improvement / e4_improvement if e4_improvement > 0 else None
                        subspaces.append({
                            "method": method,
                            "k": k,
                            "mean_ser": float(ser.mean()),
                            "improvement_vs_sequential": improvement,
                            "retention": retention,
                            "passed": e4_improvement >= MINIMUM_GAP
                            and retention is not None and retention >= MINIMUM_RETENTION,
                        })
                cases.append({
                    "family": family,
                    "seed": seed,
                    "snr_db": snr,
                    "sequential_ser": float(baseline_ser.mean()),
                    "e4_ser": float(e4_ser.mean()),
                    "e4_improvement_vs_sequential": e4_improvement,
                    "e4_improvement_passed": e4_improvement >= MINIMUM_GAP,
                    "subspaces": subspaces,
                })
    return {
        "technical_checks_passed": all(check["passed"] for check in gain_checks),
        "gain_checks": gain_checks,
        "cases": cases,
    }


def candidate_gate(cases, method, k):
    failures = []
    for case in cases:
        subspace = next(
            item for item in case["subspaces"] if item["method"] == method and item["k"] == k
        )
        if not subspace["passed"]:
            failures.append({
                "family": case["family"],
                "seed": case["seed"],
                "snr_db": case["snr_db"],
                "retention": subspace["retention"],
                "e4_improvement_vs_sequential": case["e4_improvement_vs_sequential"],
            })
    return {"method": method, "k": k, "passed": not failures, "failures": failures}


def main():
    dictionaries, eigenvalues = fit_dictionaries()
    b = evaluate_b()
    c = evaluate_subspaces(("two_mode",), C_SEEDS, dictionaries)
    c["candidates"] = [candidate_gate(c["cases"], method, k) for method in dictionaries for k in (1, 2)]
    c["passed"] = c["technical_checks_passed"] and any(row["passed"] for row in c["candidates"])
    d = evaluate_subspaces(FAMILIES, D_SEEDS, dictionaries)
    d["candidates"] = [candidate_gate(d["cases"], method, 2) for method in dictionaries]
    d["passed"] = d["technical_checks_passed"] and all(row["passed"] for row in d["candidates"])
    d["iid_counterfactual"] = evaluate_subspaces(("iid",), D_SEEDS, dictionaries)
    d["iid_counterfactual"]["k2_diagnostics"] = [
        candidate_gate(d["iid_counterfactual"]["cases"], method, 2) for method in dictionaries
    ]

    report = {
        "passed": b["passed"] and c["passed"] and d["passed"],
        "configuration": {
            "snr_db": list(SNR_DB),
            "evaluation_channels_per_seed_and_family": EVALUATION_COUNT,
            "b_minimum_paired_ci95_lower_bound": MINIMUM_GAP,
            "c_d_minimum_e4_ser_improvement": MINIMUM_GAP,
            "minimum_retention": MINIMUM_RETENTION,
            "gain_check_tolerance": CONTROL_TOLERANCE,
            "leakage_epsilon": LEAKAGE_EPSILON,
            "leakage_definition": "Fraction of total channel row energy outside the fixed prefix",
            "development_batches": [
                {"family": family, "seed": seed, "channels": DEVELOPMENT_COUNT}
                for family, seed in DEVELOPMENT_BATCHES
            ],
            "dft_convention": "Column k has antenna entry exp(-2*pi*i*n*k/4)/2, with n and k starting at zero",
            "shifted_basis_convention": "A positive TX beam ramp multiplies antenna entry n by exp(+i*n*slope); the channel columns carry its conjugate",
            "pca_fit": "Descending eigensystem of mean uncentered channel row outer products",
            "pca_phase_convention": "The largest-magnitude entry of each column is real and positive",
            "pca_development_eigenvalues": eigenvalues.tolist(),
            "frozen_dictionaries": {
                method: {"basis_real": basis.real.tolist(), "basis_imag": basis.imag.tolist()}
                for method, basis in dictionaries.items()
            },
        },
        "B": b,
        "C": c,
        "D": d,
    }
    OUTPUT.parent.mkdir(exist_ok=True)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    OUTPUT.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
