"""CP-OFDM distortion and receiver headroom on all 120 V4 mechanism points."""

import argparse
from collections import Counter
import csv
import hashlib
import itertools
import json
from pathlib import Path
import resource
import subprocess
import time

import numpy as np

from audit.evidence import write_case
from audit.independent_reference import verify_case
from ntn_v2.baselines import fit_lmmse, receiver_support, support_latency
from ntn_v2.metrics import hard_metrics
from ntn_v4.physical_grid import apply_signed_taps, draw, geometry, seed_for, trial

CONFIG = Path("configs/ntn_v4/grid.json")
PROTOCOL = Path("research/v4/receiver_map_protocol.json")
RESULTS = Path("results/ntn_v4")
CAPS = tuple(f"R{k}" for k in range(6))
METRICS = ("unit_mse", "ser", "ber", "diagonal_mismatch", "intra_energy", "inter_energy", "noise_energy")


def json_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def case_prefix(cell, snr):
    return f"grid{cell:02d}-snr{snr:g}"


def orientation(vector):
    return float(np.angle(vector.sum()))


def operator_diagnostics(k, noise_trace, dim, same, blocks):
    diagonal = np.diag(k)
    error = np.linalg.norm(diagonal - 1) ** 2 / dim
    other = abs(k - np.diag(diagonal)) ** 2
    intra = other[same].sum() / dim
    inter = other[~same].sum() / dim
    output_noise = noise_trace / dim
    singular = np.linalg.svd(k, compute_uv=False)
    return {
        "unit_mse": float(error + intra + inter + output_noise),
        "diagonal_mismatch": float(error),
        "intra_energy": float(intra),
        "inter_energy": float(inter),
        "noise_energy": float(output_noise),
        "common_phase_rad": orientation(diagonal),
        "block_phase_rad": [orientation(diagonal[index]) for index in blocks],
        "diagonal_abs_mean": float(abs(diagonal).mean()),
        "effective_condition": float(singular[0] / max(singular[-1], np.finfo(float).eps)),
        "effective_singular_values": singular.tolist(),
    }


def gram_offdiag(gram):
    return float(np.linalg.norm(gram - np.diag(np.diag(gram))) ** 2)


def apply_counts(geom, supports):
    grouping = Counter(tuple(row) for row in supports)
    sizes = list(map(len, supports))
    peak_system = max(sizes)
    return {
        "observed_active_bins_per_output_mean": float(np.mean(sizes)),
        "observed_active_bins_per_output_max": peak_system,
        "application_complex_mac_per_payload": sum(sizes),
        "dense_reference_application_complex_mac_per_payload": geom.dimension ** 2,
        "coef_storage_bytes_complex128_dense_support_only": sum(sizes) * 16,
        "working_matrix_storage_lower_bound_bytes": (peak_system ** 2 + geom.dimension ** 2 + sum(sizes)) * 16,
        "distinct_covariance_systems": len(grouping),
        "fit_system_cubic_size_proxy": float(sum(len(indices) ** 3 for indices in grouping)),
        "fit_rhs_quadratic_size_proxy": float(sum(len(indices) ** 2 * rows for indices, rows in grouping.items())),
        "maximum_lookahead_symbols": support_latency(supports, geom.active),
        "maximum_lookahead_seconds": float(support_latency(supports, geom.active) * (geom.fft + geom.cp) / geom.fs),
    }


def path_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def interval(array, bootstrap_idx, mass):
    resamples = array[bootstrap_idx].mean(axis=1)
    alpha = (1 - mass) / 2
    return [float(np.quantile(resamples, alpha)), float(np.quantile(resamples, 1 - alpha))]


def measure_all(geom, state, seed, snr, words, supports, same, blocks):
    x, noise, sigma2 = trial(geom, seed, snr, words)
    sent = x @ geom.g.T
    y = apply_signed_taps(state.taps, state.lags, sent) + noise
    z = y @ state.a.T
    joint = state.left @ geom.g
    covariance = sigma2 * state.a @ state.a.conj().T
    version = {}
    originals = {}
    for rx in CAPS:
        start = time.perf_counter_ns()
        b = fit_lmmse(joint, covariance, supports[rx])
        fit_ns = time.perf_counter_ns() - start
        start = time.perf_counter_ns()
        xhat = z @ b.T
        apply_ns = time.perf_counter_ns() - start
        score = hard_metrics(xhat, x)
        k = b @ joint
        trace = np.trace(b @ covariance @ b.conj().T).real
        diagnostics = operator_diagnostics(k, trace, geom.dimension, same, blocks)
        version[rx] = {**score, **diagnostics, "fit_ns": fit_ns, "dense_apply_ns_per_word": apply_ns / len(x)}
        originals[rx] = b, xhat, k
    if any(run["unit_mse"] < version["R5"]["unit_mse"] - 2e-12 for run in version.values()):
        raise ArithmeticError(f"Full LMMSE MSE violated support monotonicity for seed {seed}, {snr} dB")
    return version, (x, noise, sigma2, y, originals)


def archive_pair(out, geom, state, pair, trial_arrays, metrics, context, tag):
    x, noise, sigma2, y, originals = trial_arrays
    result = []
    for rx in pair:
        b, xhat, k = originals[rx]
        case = out / f"{tag}-{rx}.npz"
        write_case(
            case,
            {
                **context,
                "case_id": case.stem,
                "receiver_support": rx,
                "seeds": {
                    "channel": int(state.metadata["seed"]),
                    "symbols": state.metadata["experiment_seed"] + 100_000_000,
                    "noise": state.metadata["experiment_seed"] + 200_000_000,
                },
                "csi": "ideal current effective channel and exact common Doppler compensation",
                "resources": {
                    "raw_noise_variance": sigma2,
                    "transmitted_energy": geom.sample_power * geom.sample_count,
                    "payload_samples": geom.sample_count,
                    "payload_symbols": geom.dimension,
                    "n_cp": geom.cp,
                    "n_fft": geom.fft,
                },
                "physical_parameters": state.metadata,
                "original_metrics": metrics[rx],
            },
            H_true=state.h, H_est=state.h, G=geom.g, A=state.a, B=b,
            Cn=np.array(sigma2), x=x, n=noise, y=y, x_hat=xhat, K_eff=k,
            symbol_index=np.repeat(np.arange(geom.blocks), len(geom.active)),
            frequency_index=np.tile(np.asarray(geom.active), geom.blocks),
            time_index=np.arange(geom.sample_count),
            signed_lags=state.lags,
            raw_taps=state.taps,
            tx_gram=geom.g.conj().T @ geom.g,
            post_channel_gram=(state.h @ geom.g).conj().T @ (state.h @ geom.g),
        )
        reconstructed = verify_case(case)
        result.append({
            "case_id": case.stem,
            "path": str(case),
            "pair": list(pair),
            "reason": tag.split("-")[-1],
            "sha256": path_hash(case),
            "max_absolute_error": {k: v["max_abs"] for k, v in reconstructed["reconstruction_errors"].items()},
        })
    return result


def run_cell(config, spec, geom, supports, cell, delay, doppler, output, context):
    cell_path = output / "receiver_map_shards" / f"cell{cell:02d}.json"
    if cell_path.exists():
        cached = json.loads(cell_path.read_text(encoding="utf-8"))
        if cached["fingerprint"] == context["fingerprint"] and all(
            Path(item["path"]).exists() and Path(item["path"]).with_suffix(".json").is_file()
            and path_hash(Path(item["path"])) == item["sha256"] for item in cached["raw_cases"]
        ):
            return cached
    block = np.repeat(np.arange(geom.blocks), len(geom.active))
    blocks = [block == index for index in range(geom.blocks)]
    same = block[:, None] == block
    snrs = config["snr_db"]
    seed_rows = []
    raw = []
    most_reversed = {}
    example_draw = spec["raw_pair_example_draw_index"]
    out = output / "receiver_map_cases"
    for split, count in config["draws"].items():
        for index in range(count):
            seed = seed_for(config, cell, split, index)
            state = draw(geom, delay, doppler, seed)
            propagated = state.h @ geom.g
            effective = state.a @ propagated
            singular = np.linalg.svd(effective, compute_uv=False)
            if not np.allclose(state.h.T, apply_signed_taps(state.taps, state.lags, np.eye(geom.sample_count)),
                               atol=1e-12, rtol=0):
                raise ArithmeticError(f"Signed tap operator disagrees with direct coordinate propagation at {seed}")
            row = {
                "split": split,
                "seed": seed,
                "physical": state.metadata,
                "transfer_singular_values": singular.tolist(),
                "transfer_condition": float(singular[0] / max(singular[-1], np.finfo(float).eps)),
                "post_channel_gram_offdiag_fro2": gram_offdiag(propagated.conj().T @ propagated),
                "post_analysis_gram_offdiag_fro2": gram_offdiag(effective.conj().T @ effective),
                "scores": {},
            }
            for snr in snrs:
                scores, arrays = measure_all(geom, state, seed, snr, spec["words_per_draw"], supports, same, blocks)
                row["scores"][str(snr)] = scores
                if split != "evaluation":
                    continue
                prefix = case_prefix(cell, snr)
                raw_context = {**context, "mechanism_cell": cell, "snr_db": snr}
                if index == example_draw:
                    raw.extend(archive_pair(out, geom, state, ("R0", "R5"), arrays, scores, raw_context,
                                            prefix + "-coverage"))
                worst_narrow = min(CAPS[:-1], key=lambda cap: scores[cap]["ser"])
                excess = scores["R5"]["ser"] - scores[worst_narrow]["ser"]
                if excess >= spec["ser_reversal_threshold"] and (
                    snr not in most_reversed or excess > most_reversed[snr][0]
                ):
                    most_reversed[snr] = excess, seed, worst_narrow, state, arrays, scores
            seed_rows.append(row)
    for snr, (excess, seed, narrower, state, arrays, metrics) in most_reversed.items():
        ctx = {**context, "mechanism_cell": cell, "snr_db": snr, "anomaly_ser_delta": excess}
        raw.extend(archive_pair(out, geom, state, (narrower, "R5"), arrays, metrics, ctx,
                                case_prefix(cell, snr) + f"-seed{seed}-reversal"))
    result = {"cell": cell, "delay_target": delay, "doppler_target": doppler, "seed_rows": seed_rows,
              "raw_cases": raw, "fingerprint": context["fingerprint"]}
    json_atomic(cell_path, result)
    return result


def aggregate(config, spec, cells, complexity, context):
    distortion = []
    receiver = []
    selected_for_optimization = []
    for cell in cells:
        index = cell["cell"]
        for split, count in config["draws"].items():
            rng = np.random.default_rng(np.random.SeedSequence([config["bootstrap"]["seed"], index, count]))
            bootstrap = rng.integers(count, size=(config["bootstrap"]["draws"], count))
            seeds = [row for row in cell["seed_rows"] if row["split"] == split]
            for snr in config["snr_db"]:
                position = {
                    "cell": index, "delay_target": cell["delay_target"], "doppler_target": cell["doppler_target"],
                    "snr_db": snr, "split": split, "paired_seed_count": count, "computed": True, "waveform": "CP-OFDM",
                }
                observations = {rx: [s["scores"][str(snr)][rx] for s in seeds] for rx in CAPS}
                physical = {
                    key: float(np.mean([s["physical"][key] for s in seeds]))
                    for key in ("rho_tau_path_p99", "rho_tau_discrete_p99", "rho_nu_path_rms",
                                "rho_nu_discrete_estimate", "out_of_cp_tap_power_fraction", "rms_path_delay_s")
                }
                timing = {
                    rx: {
                        **complexity[rx],
                        "median_cpu_dense_fit_ns": float(np.median([row["fit_ns"] for row in observations[rx]])),
                        "median_cpu_dense_apply_ns_per_payload": float(np.median(
                            [row["dense_apply_ns_per_word"] for row in observations[rx]]
                        )),
                    } for rx in CAPS
                }
                means = {}
                headroom = {}
                for rx in CAPS:
                    reports = observations[rx]
                    unit_mse = np.array([item["unit_mse"] for item in reports])
                    stats = {}
                    for metric in METRICS:
                        sample = np.array([report[metric] for report in reports])
                        stats[metric] = {
                            "mean": float(sample.mean()), "ci95": interval(sample, bootstrap, spec["bootstrap_level"])
                        }
                    fractions = {}
                    for key in METRICS[3:]:
                        component = np.array([item[key] for item in reports]) / unit_mse
                        fractions[key] = {
                            "mean": float(component.mean()), "ci95": interval(component, bootstrap, spec["bootstrap_level"])
                        }
                    means[rx] = {
                        "metrics": stats,
                        "component_fractions_sum_per_draw": fractions,
                        "mean_abs_common_phase_rad": float(np.mean([abs(item["common_phase_rad"]) for item in reports])),
                        "mean_abs_phase_per_block_rad": np.mean(
                            [np.abs(item["block_phase_rad"]) for item in reports], axis=0
                        ).tolist(),
                        "median_effective_condition": float(np.median([item["effective_condition"] for item in reports])),
                    }
                    headroom[rx] = {}
                    for reference in CAPS:
                        delta = {}
                        for metric in ("unit_mse", "ser", "ber"):
                            sample = np.array([a[metric] - b[metric] for a, b in zip(reports, observations[reference])])
                            delta[metric] = {
                                "mean": float(sample.mean()), "ci95": interval(sample, bootstrap, spec["bootstrap_level"]),
                                "negative_draws": int(np.count_nonzero(sample < 0)),
                            }
                        headroom[rx][reference] = delta
                distortion.append({**position, "receivers": means, "physical_means": physical})
                receiver.append({**position, "reference": "R5", "receive_pair_differences_row_minus_column": headroom,
                                 "timing_and_cost": timing, "physical_means": physical})
                if split == "development":
                    selected_for_optimization.append({
                        **position,
                        "r0_ser": means["R0"]["metrics"]["ser"]["mean"],
                        "mse_headroom_r0_to_r5": headroom["R0"]["R5"]["unit_mse"]["mean"],
                    })
    return distortion, receiver, selected_for_optimization


def plot_maps(config, distortion, headroom, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, TwoSlopeNorm

    delay, doppler, snrs = config["delay"], config["doppler"], config["snr_db"]

    def grid(rows, snr, cap, score):
        values = np.full((len(delay), len(doppler)), np.nan)
        for point in rows:
            if point["split"] == "evaluation" and point["snr_db"] == snr:
                row, column = divmod(point["cell"], len(doppler))
                values[row, column] = score(point, cap)
        return values

    def decorate(axis, z, title, color, norm):
        image = axis.imshow(z, aspect="auto", cmap=color, norm=norm, origin="lower", interpolation="none")
        axis.set_xticks(np.arange(len(doppler)), [str(v) for v in doppler], rotation=30, ha="right")
        axis.set_yticks(np.arange(len(delay)), [str(v) for v in delay])
        axis.set_title(title, fontsize=9)
        return image

    components = METRICS[3:]
    abs_maximum = max(
        point["receivers"][cap]["metrics"][part]["mean"]
        for point in distortion if point["split"] == "evaluation" for cap in CAPS for part in components
    )
    for relative in (False, True):
        field = "component_fractions_sum_per_draw" if relative else "metrics"
        for cap in CAPS:
            fig, axes = plt.subplots(len(snrs), len(components), figsize=(12, 9), layout="constrained")
            fields = [[grid(distortion, snr, cap, lambda r, c: r["receivers"][c][field][component]["mean"])
                       for component in components] for snr in snrs]
            norm = Normalize(vmin=0, vmax=1 if relative else abs_maximum)
            for snr, row, fields_row in zip(snrs, axes, fields):
                for component, z, axis in zip(components, fields_row, row):
                    image = decorate(axis, z, f"{snr} dB · {component.replace('_', ' ')}", "viridis", norm)
            fig.colorbar(image, ax=axes, shrink=.9, label="Fraction of total MSE" if relative else "Energy per symbol")
            fig.suptitle(f"CP-OFDM distortion components · {cap} · held-out mechanism grid")
            fig.supxlabel("RMS path Doppler / subcarrier spacing")
            fig.supylabel("Path delay p99 / CP")
            fig.savefig(out / f"map_distortion_{cap}_{'fraction' if relative else 'absolute'}.png", dpi=140)
            plt.close(fig)

    for metric in ("unit_mse", "ser"):
        fig, axes = plt.subplots(len(snrs), len(CAPS)-1, figsize=(14, 8), layout="constrained")
        fields = [[grid(headroom, snr, cap,
                        lambda r, c: r["receive_pair_differences_row_minus_column"][c]["R5"][metric]["mean"])
                   for cap in CAPS[:-1]] for snr in snrs]
        if metric == "ser":
            fields = [[100 * z for z in row] for row in fields]
            magnitude = max(np.nanmax(abs(z)) for row in fields for z in row)
            norm = TwoSlopeNorm(vmin=-magnitude, vcenter=0, vmax=magnitude)
        else:
            norm = Normalize(vmin=0, vmax=max(np.nanmax(z) for row in fields for z in row))
        for snr, row, fields_row in zip(snrs, axes, fields):
            for cap, axis, z in zip(CAPS, row, fields_row):
                image = decorate(axis, z, f"{snr} dB · {cap} − R5", "RdBu_r" if metric == "ser" else "magma", norm)
        fig.colorbar(image, ax=axes, shrink=.9, label="SER difference (percentage points)" if metric == "ser"
                     else "Unit-covariance MSE difference")
        fig.suptitle("CP-OFDM linear receiver headroom · held-out mechanism grid")
        fig.supxlabel("RMS path Doppler / subcarrier spacing")
        fig.supylabel("Path delay p99 / CP")
        fig.savefig(out / f"map_receiver_headroom_{metric}.png", dpi=145)
        plt.close(fig)


def csv_summary(out, distortion, headroom):
    distortion_path = out / "map_distortion.csv"
    receiver_path = out / "map_receiver_headroom.csv"
    id_fields = ("cell", "split", "delay_target", "doppler_target", "snr_db", "paired_seed_count", "computed")
    with distortion_path.open("w", encoding="utf-8", newline="") as file:
        write = csv.writer(file)
        write.writerow([*id_fields, "receiver", "quantity", "average", "ci_low", "ci_high", "units"])
        for d in distortion:
            for cap, results in d["receivers"].items():
                for field, units in (("metrics", "normalized"), ("component_fractions_sum_per_draw", "fraction")):
                    for metric, value in results[field].items():
                        write.writerow([*(d[k] for k in id_fields), cap, metric, value["mean"], *value["ci95"], units])
    with receiver_path.open("w", encoding="utf-8", newline="") as file:
        write = csv.writer(file)
        write.writerow([*id_fields, "receiver", "reference", "metric", "mean_delta", "ci_low", "ci_high", "negative_draws"])
        for d in headroom:
            for cap, pairs in d["receive_pair_differences_row_minus_column"].items():
                for reference, stats in pairs.items():
                    for metric, value in stats.items():
                        write.writerow([*(d[k] for k in id_fields), cap, reference, metric, value["mean"], *value["ci95"],
                                        value["negative_draws"]])


def select_cases(summary):
    """Add an adverse high-error/low-linear-headroom cell to the four physical corners."""
    endpoints = {(d, v, 10) for d in (0.1, 4) for v in (0, 0.2)}
    candidate = min(
        (row for row in summary if row["r0_ser"] > .25),
        key=lambda row: (row["mse_headroom_r0_to_r5"], -row["r0_ser"]), default=None,
    )
    return {
        "development_only": True,
        "physical_corners": [
            row for row in summary if (row["delay_target"], row["doppler_target"], row["snr_db"]) in endpoints
        ],
        "high_error_low_headroom": candidate,
        "other_layers": ["standard reference", "V3 native CH6 representative"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--plot-only", action="store_true", help="render existing audited numerical maps")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    spec = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if args.plot_only:
        distortion = json.loads((args.out / "map_distortion.json").read_text(encoding="utf-8"))
        receiver = json.loads((args.out / "map_receiver_headroom.json").read_text(encoding="utf-8"))
        if distortion["grid"] != config or receiver["grid"] != config:
            raise ValueError("Cached numerical maps and current grid disagree")
        plot_maps(config, distortion["rows"], receiver["rows"], args.out)
        return
    geom = geometry(config)
    cap_supports = {cap: receiver_support(geom.blocks, geom.active, cap) for cap in CAPS}
    code = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    inputs = (CONFIG, PROTOCOL, Path(__file__), Path("ntn_v4/physical_grid.py"), Path("ntn_v3/channel_study.py"),
              Path("ntn_v2/baselines.py"), Path("ntn_v2/metrics.py"), Path("audit/independent_reference.py"))
    hashes = {str(p): path_hash(p) for p in inputs}
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    context = {
        "experiment": "receiver_map_cp_ideal",
        "generation_command": "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m ntn_v4.receiver_map",
        "code_version": code, "source_and_inputs_sha256": hashes,
        "config_sha256": hashes[str(CONFIG)], "fingerprint": fingerprint,
    }
    coords = list(itertools.product(config["delay"], config["doppler"]))
    cells = []
    for cell, (delay, doppler) in enumerate(coords):
        cells.append(run_cell(config, spec, geom, cap_supports, cell, delay, doppler, args.out, context))
        print(f"receiver map cell {cell+1}/{len(coords)}", flush=True)
    complexity = {rx: apply_counts(geom, support) for rx, support in cap_supports.items()}
    distortion, receiver, development = aggregate(config, spec, cells, complexity, context)
    raw = [evidence for cell in cells for evidence in cell["raw_cases"]]
    identifying = {
        **context,
        "grid": config,
        "computed_mechanism_cells_per_split": len(coords) * len(config["snr_db"]),
        "layer": "Mechanism Grid",
        "axis_convention": "configured continuous path p99/CP and path-power-weighted RMS Doppler/SCS",
        "ci_convention": "per-cell unadjusted percentile intervals over independent paired physical seeds, exploratory",
        "peak_process_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "tx_gram": {
            "off_diagonal_fro2": gram_offdiag(geom.g.conj().T @ geom.g),
            "diagonal": (geom.g.conj().T @ geom.g).diagonal().real.tolist(),
        },
    }
    json_atomic(args.out / "map_distortion.json", {**identifying, "rows": distortion})
    json_atomic(args.out / "map_receiver_headroom.json", {**identifying, "rows": receiver})
    json_atomic(args.out / "receiver_map_seed_data.json", {
        **identifying, "cells": [{k: v for k, v in row.items() if k != "raw_cases"} for row in cells]
    })
    json_atomic(args.out / "receiver_map_raw_index.json", {
        **identifying, "cases": raw,
        "coverage_pairs": sum(row["reason"] == "coverage" for row in raw) // 2,
        "ser_reversal_pairs": sum(row["reason"] == "reversal" for row in raw) // 2,
    })
    json_atomic(args.out / "receiver_map_development_selections.json", select_cases(development))
    csv_summary(args.out, distortion, receiver)
    if not args.no_plots:
        plot_maps(config, distortion, receiver, args.out)


if __name__ == "__main__":
    main()
