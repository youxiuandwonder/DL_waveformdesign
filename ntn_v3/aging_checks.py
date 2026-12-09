"""Independently check CSI aging interventions and build a QPSK constellation panel."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from audit.counterfactuals import diagnose
from audit.independent_reference import decisions, load_case


CONTROL_NAMES = {
    "A0": "A0_original",
    "A1_common_phase": "A1_common_phase",
    "A2_symbol_phase": "A2_symbol_phase",
    "A3_remove_ici": "A3_remove_ici",
    "A4_remove_isi": "A4_remove_isi",
    "A5_remove_noise": "A5_remove_noise",
    "A6_remove_ici_isi": "A6_remove_interference",
    "A7_symbol_phase_remove_ici_isi": "A7_symbol_phase_remove_interference",
}


def check_controls(out):
    rows = json.loads((out / "legacy.json").read_text())["rows"]
    checks = []
    for row in rows:
        records = row["records"]
        for policy in ("fixed_cp", "selected_window"):
            original = records[f"aged_estimate_{policy}"]
            path = out / "cases" / Path(original["file"]).name
            expected = original["diagnostic"]["controls"]
            controls = diagnose(path)
            observed = {key: controls["ablations"][name]["ser"] for key, name in CONTROL_NAMES.items()}
            aged, _ = load_case(path)
            current_path = out / "cases" / Path(records[f"oracle_{policy}"]["file"]).name
            current, _ = load_case(current_path)
            for shared in ("x", "n", "H_true", "A", "Cn"):
                if not np.array_equal(current[shared], aged[shared]):
                    raise AssertionError(f"{path.name} is unpaired for {shared}")
            observed["A8_fresh_joint_oracle"] = decisions(current["x_hat"], current["x"])["ser"]
            # Independently refit the unstructured R5 receiver for the identical stale transmitter.
            S = aged["A"] @ aged["H_true"] @ aged["G"]
            covariance = S @ S.conj().T + aged["Cn"] * (aged["A"] @ aged["A"].conj().T)
            B = solve(covariance, S, assume_a="pos").conj().T
            independently_estimated = aged["y"] @ (B @ aged["A"]).T
            observed["A9_same_tx_fresh_rx_oracle"] = decisions(independently_estimated, aged["x"])["ser"]
            for key, value in observed.items():
                if value != expected[key]["ser"]:
                    raise AssertionError(f"{path.name} {key}: {value} != {expected[key]['ser']}")
            for outcome in controls["paired_factorial"]:
                phase = "per_symbol" if outcome["correct_symbol_phase"] else "none"
                key = (f"{phase}:ici{int(not outcome['remove_ici'])}:"
                       f"isi{int(not outcome['remove_isi'])}:noise{int(not outcome['remove_noise'])}")
                if outcome["ser"] != original["diagnostic"]["factorial"][key]["ser"]:
                    raise AssertionError(f"{path.name} factorial {key} mismatch")
            summary = {"case": str(path), "paired_controls": observed,
                       "n_factorial_checks": len(controls["paired_factorial"]),
                       "independent_equalizer": "SciPy Hermitian-positive-definite solve on archived old TX"}
            checks.append(summary)
    return checks


def check_fixed(out):
    """Verify payload pairing from archived matrices and re-estimate the main intervals."""
    rows = json.loads((out / "fixed.json").read_text())["rows"]
    report = json.loads((out / "summary.json").read_text())["fixed"]
    protocol = json.loads(Path("research/aging_protocol.json").read_text())
    groups = {}
    n_archives = 0
    names = {"H_true": "H_true_sha256", "A": "A_sha256", "x": "x_sha256", "n": "n_sha256"}
    for row in rows:
        key = (row["kind"], row["seed"])
        expected = groups.setdefault(key, row["invariant_hashes"])
        if expected != row["invariant_hashes"]:
            raise AssertionError(f"Payload pair hashes changed for {key}")
        for method in ("fixed_cp__fresh_static", "fixed_cp__stale_static"):
            artifact = row["results"][method]["artifact"]
            if artifact is None:
                continue
            archived, metadata = load_case(out / "cases" / Path(artifact["file"]).name)
            for name, key in names.items():
                checked = sha256(np.ascontiguousarray(archived[name]).view(np.uint8)).hexdigest()
                if checked != row["invariant_hashes"][key]:
                    raise AssertionError(f"{metadata['case_id']} has an unmatched {name}")
            if metadata["csi"]["use_sample"] != row["payload_start_sample"]:
                raise AssertionError(f"{metadata['case_id']} changed payload time")
            n_archives += 1
    intervals = {}
    label = "serialized_round_trip_feedback"
    for kind_index, kind in enumerate(("CH5", "CH6")):
        sample = []
        for row in rows:
            if row["kind"] == kind and row["pilot_schedule"] == label:
                stale = row["results"]["fixed_cp__stale_static"]["metrics"]["ser"]
                fresh = row["results"]["fixed_cp__fresh_static"]["metrics"]["ser"]
                sample.append(stale - fresh)
        rng = np.random.default_rng(protocol["bootstrap_seed"] + kind_index)
        draws = rng.choice(np.asarray(sample), size=(protocol["bootstrap_draws"], len(sample)), replace=True)
        estimates = [draw.sum() / len(sample) for draw in draws]
        quantiles = np.quantile(estimates, [.025, .975])
        original = report[kind][label]["stale_rx_vs_fresh_fixed_cp"]
        if not np.allclose(quantiles, original["ci95"], rtol=1e-12, atol=1e-12):
            raise AssertionError(f"{kind} paired bootstrap intervals did not reproduce")
        if not np.isclose(sum(sample) / len(sample), original["mean"], rtol=1e-12, atol=1e-12):
            raise AssertionError(f"{kind} paired mean did not reproduce")
        intervals[kind] = {"n_seeds": len(sample), "mean": original["mean"], "ci95": quantiles.tolist()}
    return {"n_rows": len(rows), "n_physical_seed_groups": len(groups),
            "verified_fixed_cp_paired_archives": n_archives, "round_trip": intervals}


def plot_constellations(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    examples = [
        ("CH5", 887101, "one_way_reference"),
        ("CH5", 887102, "one_way_reference"),
        ("CH6", 888103, "serialized_round_trip_feedback"),
    ]
    fig, axes = plt.subplots(len(examples), 3, figsize=(8.5, 8.2), layout="constrained", sharex=True, sharey=True)
    colors = np.array(["#126782", "#ed9224", "#8b4797", "#498b45"])
    for panels, (kind, seed, schedule) in zip(axes, examples):
        stem = f"legacy_{kind}_{seed}_{schedule}"
        saved, _ = load_case(out / "cases" / f"{stem}_aged_estimate_selected_window.npz")
        current, _ = load_case(out / "cases" / f"{stem}_oracle_selected_window.npz")
        x = saved["x"]
        truth = 2 * (x.real >= 0) + (x.imag >= 0)
        common = np.exp(-1j * np.angle(saved["K_eff"].diagonal().sum()))
        for axis, values, label in zip(panels, (saved["x_hat"], saved["x_hat"] * common, current["x_hat"]),
                                       ("Aged receiver", "Common-phase oracle", "Current-CSI oracle")):
            points = values[:64]
            ser = decisions(values, x)["ser"]
            axis.scatter(points.real.ravel(), points.imag.ravel(), c=colors[truth[:64].ravel()],
                         s=7, alpha=.24, edgecolors="none", rasterized=True)
            axis.axhline(0, color="#526077", linewidth=.5)
            axis.axvline(0, color="#526077", linewidth=.5)
            axis.set_title(f"{kind} · {seed}\n{label} · SER {ser:.1%}", fontsize=9)
            axis.set_aspect(1)
            axis.set_xlim(-1.8, 1.8)
            axis.set_ylim(-1.8, 1.8)
    fig.supxlabel("In-phase component")
    fig.supylabel("Quadrature component")
    fig.suptitle("V2 aging replay with paired QPSK words and noise", fontsize=13)
    fig.savefig(out / "constellations.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/ntn_v3/aging"))
    args = parser.parse_args()
    checks = check_controls(args.out)
    fixed = check_fixed(args.out) if (args.out / "fixed.json").exists() else None
    (args.out / "verification_controls.json").write_text(
        json.dumps({"checks": checks, "fixed": fixed, "verified": bool(checks)}, indent=2) + "\n")
    plot_constellations(args.out)
    print(f"{len(checks)} historical policies independently verified and plotted")


if __name__ == "__main__":
    main()

