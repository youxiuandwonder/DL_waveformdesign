"""Independent aggregate and saved raw-pair replay for the V4 receiver maps."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from audit.independent_reference import load_case, reconstruct


DEFAULT = Path("results/ntn_v4")
CAPS = tuple(f"R{k}" for k in range(6))
FREQUENCY_RADIUS = dict(R0=0, R1=1, R2=100, R3=1, R4=100, R5=100)
TIME_RADIUS = dict(R0=0, R1=0, R2=0, R3=1, R4=1, R5=100)
PAIR_FIELDS = ("H_true", "G", "A", "Cn", "x", "n", "y", "raw_taps", "signed_lags")


def json_in(path):
    return json.loads(path.read_text(encoding="utf-8"))


def normal_equation(arrays, cap):
    a, h, g, b = (arrays[k] for k in ("A", "H_true", "G", "B"))
    k = a @ h @ g
    covariance = k @ k.conj().T + arrays["Cn"].item() * a @ a.conj().T
    blocks = arrays["symbol_index"]
    bins = arrays["frequency_index"]
    bin_index = np.searchsorted(np.unique(bins), bins)
    maximum = 0.0
    for i, row in enumerate(b):
        observed = ((abs(blocks - blocks[i]) <= TIME_RADIUS[cap])
                    & (abs(bin_index - bin_index[i]) <= FREQUENCY_RADIUS[cap]))
        if np.any(row[~observed] != 0):
            raise ValueError(f"{cap} has coefficients outside its allowed observations")
        residual = (row @ covariance - k[:, i].conj())[observed]
        scale = max(np.max(abs(k[:, i])), np.finfo(float).tiny)
        maximum = max(maximum, float(np.max(abs(residual)) / scale))
    if maximum > 5e-10:
        raise ValueError(f"{cap} violates a supported normal equation")
    return maximum


def counterfactuals(arrays, result):
    x = arrays["x"]
    n = arrays["n"]
    a = arrays["A"]
    b = arrays["B"]
    k = result["K_eff"]
    blocks = arrays["symbol_index"]
    same_block = blocks[:, None] == blocks
    desired = x * k.diagonal()
    intra = x @ (k * same_block - np.diag(k.diagonal())).T
    inter = x @ (k * ~same_block).T
    propagated_noise = (n @ a.T) @ b.T

    def ser(y):
        sign_error = ((y.real >= 0) != (x.real >= 0)) | ((y.imag >= 0) != (x.imag >= 0))
        return float(sign_error.mean())

    return {
        "observed": ser(desired + intra + inter + propagated_noise),
        "remove_raw_noise": ser(desired + intra + inter),
        "remove_same_symbol_coupling": ser(desired + inter + propagated_noise),
        "remove_cross_symbol_coupling": ser(desired + intra + propagated_noise),
        "remove_all_coupling": ser(desired + propagated_noise),
    }


def replay(entries):
    pair_entries = defaultdict(list)
    maxima = defaultdict(float)
    global_bad = 0
    for entry in entries:
        path = Path(entry["path"])
        grouping = path.stem.rsplit("-", 1)[0]
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError(f"Raw source hash failed for {path}")
        arrays, meta = load_case(path)
        report, objects = reconstruct(arrays)
        for key in ("ser", "ber", "symbols", "symbol_errors", "mse"):
            if not np.isclose(report["decisions"][key], meta["original_metrics"][key], rtol=1e-13, atol=1e-15):
                raise ValueError(f"{entry['case_id']} disagrees with input score {key}")
        for check, bounds in report["reconstruction_errors"].items():
            maxima[check] = max(maxima[check], bounds["max_abs"])
        rx = meta["receiver_support"]
        maxima["normal_equations"] = max(maxima["normal_equations"], normal_equation(arrays, rx))
        pair_entries[grouping].append((arrays, meta, report, objects, path))
    reversals = []
    for group, cases in pair_entries.items():
        if len(cases) != 2:
            raise ValueError(f"Evidence pair is incomplete for {group}")
        local, complete = sorted(cases, key=lambda item: item[1]["receiver_support"])
        for field in PAIR_FIELDS:
            if not np.array_equal(local[0][field], complete[0][field]):
                raise ValueError(f"{group} did not preserve shared {field}")
        if complete[2]["unit_covariance_mse"] > local[2]["unit_covariance_mse"] + 1e-12:
            raise ValueError(f"R5 MSE is larger than matched case in {group}")
        if group.endswith("-reversal"):
            gap = complete[2]["decisions"]["ser"] - local[2]["decisions"]["ser"]
            conditioned = complete[2]["conditioned_awgn_ser"] - local[2]["conditioned_awgn_ser"]
            if gap < .002 - 1e-12:
                global_bad += 1
            reversals.append({
                "experiment_id": group,
                "paired_cases": [str(local[4]), str(complete[4])],
                "local_rx": local[1]["receiver_support"],
                "R5_minus_local_observed_ser": gap,
                "R5_minus_local_conditioned_awgn_ser": conditioned,
                "R5_minus_local_unit_covariance_mse":
                    complete[2]["unit_covariance_mse"] - local[2]["unit_covariance_mse"],
                "phase": {"local": local[2]["phase"]["common"], "R5": complete[2]["phase"]["common"]},
                "local_controls": counterfactuals(local[0], local[3]),
                "R5_controls": counterfactuals(complete[0], complete[3]),
            })
    if global_bad:
        raise ValueError("An archived reversal did not hit the protocol threshold")
    return dict(reconstructed_cases=len(entries), complete_pairs=len(pair_entries),
                maximum_absolute_discrepancies=dict(maxima), reversals=reversals)


def verify_map(seed_file, distortion, headroom):
    raw = json_in(seed_file)
    config = raw["grid"]
    dist_index = {(r["cell"], r["snr_db"], r["split"]): r for r in distortion["rows"]}
    hr_index = {(r["cell"], r["snr_db"], r["split"]): r for r in headroom["rows"]}
    all_seeds = set()
    rows = count = 0
    worst_mse_delta = 0.0
    for cell in raw["cells"]:
        for split, expected in config["draws"].items():
            per_draw = [s for s in cell["seed_rows"] if s["split"] == split]
            seeds = {s["seed"] for s in per_draw}
            transmitted = {row["physical"]["seed"] for row in per_draw}
            if len(seeds) != expected or all_seeds & seeds or len(transmitted) != expected:
                raise ValueError("A split reused a physical seed")
            all_seeds |= seeds
            for snr in config["snr_db"]:
                d = dist_index[cell["cell"], snr, split]
                h = hr_index[cell["cell"], snr, split]
                if d["paired_seed_count"] != expected or h["paired_seed_count"] != expected:
                    raise ValueError("Published cell denominator is inconsistent")
                if not d["computed"] or not h["computed"]:
                    raise ValueError("A calculated entry was marked missing")
                complete = np.array([row["scores"][str(snr)]["R5"]["unit_mse"] for row in per_draw])
                for cap in CAPS:
                    logs = [r["scores"][str(snr)][cap] for r in per_draw]
                    ser_data = np.array([r["symbol_errors"] / r["symbols"] for r in logs])
                    mse_data = np.array([r["unit_mse"] for r in logs])
                    if not np.isclose(np.mean(ser_data), d["receivers"][cap]["metrics"]["ser"]["mean"], atol=1e-13):
                        raise ValueError("Per-seed integer error counts disagree with the distortion map")
                    if not np.isclose(np.mean(mse_data - complete),
                                      h["receive_pair_differences_row_minus_column"][cap]["R5"]["unit_mse"]["mean"],
                                      atol=1e-13):
                        raise ValueError("Per-seed paired differences disagree with the receiver headroom map")
                    worst_mse_delta = min(worst_mse_delta, float(np.min(mse_data - complete)))
                    count += len(logs)
                rows += 1
    if worst_mse_delta < -2e-12:
        raise ValueError("An independent MSE comparison violated the matched-support optimum")
    if set(dist_index) != set(hr_index) or len(dist_index) != rows:
        raise ValueError("Published grid position coverage disagrees")
    return dict(independent_physical_seeds=len(all_seeds), scored_grid_split_cells=rows,
                scored_paired_receiver_records=count, most_negative_narrow_minus_full_mse=worst_mse_delta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    args = parser.parse_args()
    root = args.root
    files = json_in(root / "receiver_map_raw_index.json")
    verified = verify_map(root / "receiver_map_seed_data.json", json_in(root / "map_distortion.json"),
                          json_in(root / "map_receiver_headroom.json"))
    verified.update(replay(files["cases"]))
    out = root / "receiver_map_independent_audit.json"
    out.write_text(json.dumps(verified, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print({k: v for k, v in verified.items() if k != "reversals"}, flush=True)


if __name__ == "__main__":
    main()
