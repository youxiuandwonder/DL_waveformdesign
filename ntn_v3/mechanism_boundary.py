"""Frozen boundary sweep on independent synthetic trajectories and paired QPSK probes."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np

from audit.evidence import write_case
from ntn_v2.baselines import fit_lmmse, receiver_support, support_latency
from ntn_v2.metrics import ResourceGate, conditioned_ser, hard_metrics, proper_noise, qpsk
from .channel_study import measure, synthetic
from .optimization_confirmation import closed_bank
from .optimization_continuous import operator_metrics

CONFIG = Path("configs/ntn_v3/mechanism_boundary.json")
OUTPUT = Path("results/ntn_v3/mechanism_boundary")
FAMILIES = ("T4", "T5", "T6")


def grid(config):
    fft, cp, active, blocks = (config[k] for k in ("fft", "cp", "active", "blocks"))
    active = np.asarray(active)
    tx = np.exp(2j * np.pi * np.arange(-cp, fft)[:, None] * active / fft) / np.sqrt(fft + cp)
    rx = np.pad(np.exp(-2j * np.pi * active[:, None] * np.arange(fft) / fft) /
                np.sqrt(fft), ((0, 0), (cp, 0)))
    s = SimpleNamespace(active=tuple(active), n=fft, cp=cp, length=fft + cp)
    return s, np.kron(np.eye(blocks), tx), np.kron(np.eye(blocks), rx)


def lag_matrix(taps, lags):
    size = len(taps)
    columns = np.arange(size)[:, None] - lags[None, :]
    valid = (columns >= 0) & (columns < size)
    rows = np.broadcast_to(np.arange(size)[:, None], columns.shape)
    result = np.zeros((size, size), dtype=np.complex128)
    result[rows[valid], columns[valid]] = taps[valid]
    return result


def draw(cfg, g0, a0, cell, seed):
    scs = cfg["sample_rate_hz"] / cfg["fft"]
    fs = cfg["sample_rate_hz"]
    age, n = cfg["old_end_to_payload_samples"], len(g0)
    old = np.arange(n)
    payload_start = n - 1 + age
    current = np.arange(payload_start, payload_start + n)
    fit_lags = np.arange(cfg["lag_bounds"][0], cfg["lag_bounds"][1] + 1)
    pilot_end = payload_start - cfg["pilot_guard_samples"]
    pilot_start = pilot_end - cfg["recent_pilot_rows"] - fit_lags[-1] + fit_lags[0]
    pilot_indices = np.arange(pilot_start + fit_lags[-1], pilot_end + fit_lags[0])
    taps, lags, meta = synthetic(payload_start + 2 * n, fs, seed, cell[0] * cfg["cp"], cell[1], scs)
    if lags[0] < fit_lags[0] or lags[-1] > fit_lags[-1]:
        raise RuntimeError("pilot support excludes physical taps")
    all_times = np.arange(lags[0], lags[0] + len(taps))
    common_phase = np.exp(-2j * np.pi * (
        meta["common_hz"] * all_times / fs + .5 * meta["drift_hz_per_s"] * (all_times / fs)**2))
    base = taps * common_phase[:, None]
    h = lag_matrix(taps[current - lags[0]], lags)
    old_h = lag_matrix(base[old - lags[0]], lags)
    compensated = a0 * common_phase[current - lags[0]]
    if not np.allclose(compensated @ h, a0 @ lag_matrix(base[current - lags[0]], lags), atol=1e-13):
        raise RuntimeError("common compensation disagrees in time and observation domains")
    pilot_amplitude = np.sqrt(g0.shape[1] / n)
    pilot = qpsk(seed + 610000, 1, pilot_end - pilot_start)[0] * pilot_amplitude
    design = pilot[pilot_indices[:, None] - pilot_start - fit_lags]
    physical = pilot[pilot_indices[:, None] - pilot_start - lags]
    clean = np.sum(physical * base[pilot_indices - lags[0]], axis=1)
    return {
        "seed": seed, "h": h, "a": compensated, "left_true": compensated @ h,
        "old_left": a0 @ old_h, "a0": a0, "fit_lags": fit_lags, "pilot_clean": clean,
        "pilot_left_inverse": np.linalg.pinv(design), "taps": meta,
        "measured": measure(taps, lags, meta, scs, cfg["cp"]),
        "timeline": {
            "old_samples": [0, n-1], "pilot_samples": [int(pilot_start), pilot_end-1],
            "pilot_fit_samples": [int(pilot_indices[0]), int(pilot_indices[-1])],
            "payload_samples": [payload_start, payload_start+n-1], "sample_rate": fs,
            "tx_feedback_model": "TX has exact past operator after a fixed 8 ms delivery time",
            "tx_feedback_cost": "operator exchange and codebook signalling are bounded by an informally assumed side channel",
            "rx_sync_model": "true common Doppler and drift removed; signed-lag LS uses only pre-payload pilot",
        },
    }


def estimated_left(draw_record, sigma2):
    clean = draw_record["pilot_clean"]
    noise = proper_noise(draw_record["seed"] + 620000, 1, len(clean), sigma2)[0]
    estimated = draw_record["pilot_left_inverse"] @ (clean + noise)
    return draw_record["a0"] @ lag_matrix(np.broadcast_to(estimated, (len(draw_record["h"]), len(estimated))),
                                         draw_record["fit_lags"])


def estimate_bank(matrices, design_left, words, covariance, support):
    return [fit_score(matrix, design_left, words, covariance, support) for matrix in matrices]


def fit_score(matrix, left, words, covariance, supports):
    h = left @ matrix
    b = fit_lmmse(h, covariance, supports)
    return conditioned_ser(b @ h, b @ covariance @ b.conj().T, words), b


def geometry(h, b, covariance):
    effective = b @ h
    error = effective - np.eye(len(effective))
    errcov = error @ error.conj().T + b @ covariance @ b.conj().T
    eigen = np.linalg.eigvalsh(errcov)
    noiseless = np.abs(effective) ** 2
    return {
        "error_variance_quantiles": np.quantile(errcov.diagonal().real, [0., .1, .5, .9, 1.]).tolist(),
        "error_covariance_eigenvalues": eigen.tolist(),
        "mean_mse": float(np.mean(errcov.diagonal().real)),
        "error_covariance_off_diagonal_fro2": float(np.linalg.norm(errcov-np.diag(errcov.diagonal()))**2),
        "gaussian_mutual_information_nat_per_frame": float(np.linalg.slogdet(
            np.eye(len(h)) + np.linalg.solve(covariance, h @ h.conj().T))[1]),
        "nearest_one_coordinate_qpsk_separation_squared": float(2 * np.min(np.sum(
            (h.conj() * np.linalg.solve(covariance, h)).real, axis=0))),
        "noise_free_receiver_desired_power": float(np.mean(noiseless.diagonal())),
    }


def seed_pairs(cfg):
    cells = list(itertools.product(cfg["delay_extent_cp"], cfg["rms_path_doppler_over_scs"]))
    return {role: [(i, cell, cfg["starts"][role] + i*100 + j)
                   for i, cell in enumerate(cells) for j in range(cfg["draws"][role])]
            for role in ("development", "exploration")}


def build_analysis(cfg, s, g0, a0, resources, pairs):
    bank, _, closure = closed_bank(g0, s, cfg, resources)
    audit_gate = ResourceGate(g0, s, cfg["blocks"], dict(
        resources, validation_seed=cfg["resource_seed"], qpsk_frames=cfg["resource_words"]))
    audited = [entry for entry in bank if audit_gate.check(entry.matrix, "validation")["passed"]]
    fixed = {}
    for cap in cfg["receivers"]:
        for snr in cfg["snr_db"]:
            for csi in ("oracle", "pilot"):
                fixed[cap, snr, csi] = []
    supports = {cap: receiver_support(cfg["blocks"], s.active, cap.rstrip("c"), causal=cap.endswith("c"))
                for cap in [*cfg["receivers"], "R0"]}
    for _, cell, seed in pairs:
        state = draw(cfg, g0, a0, cell, seed)
        words = qpsk(seed + 660000, cfg["design_words"], g0.shape[1])
        for snr in cfg["snr_db"]:
            sigma2 = np.linalg.norm(g0)**2 / (len(g0) * 10**(snr/10))
            covariance = sigma2 * a0 @ a0.conj().T
            models = {"oracle": state["left_true"], "pilot": estimated_left(state, sigma2)}
            for cap in cfg["receivers"]:
                for csi, left in models.items():
                    series = estimate_bank([m.matrix for m in audited], left, words, covariance, supports[cap])
                    fixed[cap, snr, csi].append([score for score, _ in series])
    rankings = {}
    for key, scores in fixed.items():
        mean = np.mean(scores, axis=0)
        rankings[key] = {"global": int(np.argmin(mean))}
        for family in ("T0", *FAMILIES):
            if any(member.family == family for member in audited):
                rankings[key][family] = min(
                    (i for i, member in enumerate(audited) if member.family == family), key=mean.__getitem__)
    return audited, rankings, supports, audit_gate, closure


def run_test(cfg, s, g0, a0, bank, fixed, supports, gate, pairs):
    tests = []
    notable = {}
    matrices = [member.matrix for member in bank]
    candidates = [i for i, member in enumerate(bank) if member.family in FAMILIES]
    for index, regime, seed in pairs:
        state = draw(cfg, g0, a0, regime, seed)
        design = qpsk(seed + 640000, cfg["design_words"], g0.shape[1])
        words = qpsk(seed + 650000, cfg["score_words"], g0.shape[1])
        for snr in cfg["snr_db"]:
            variance = np.linalg.norm(g0)**2 / (len(g0) * 10**(snr/10))
            noise = proper_noise(seed + 630000, len(words), len(g0), variance)
            covariance = variance * a0 @ a0.conj().T
            left_true, left_observed = state["left_true"], estimated_left(state, variance)
            # SVD and random Haar are right-unitary counterfactuals, with an
            # exact resource gate and CP fallback for their fair SER scores.
            v = np.linalg.svd(left_true @ g0, full_matrices=True)[2].conj().T
            rng = np.random.default_rng(np.random.SeedSequence([seed, 460]))
            q, r = np.linalg.qr(rng.normal(size=v.shape) + 1j*rng.normal(size=v.shape))
            unitaries = {"svd_oracle": g0 @ v, "random_haar": g0 @ (q * np.exp(1j*np.angle(r.diagonal())))}
            unitary_gate = {k: gate.check(g, "validation")["passed"] for k, g in unitaries.items()}
            sequential = estimate_bank(matrices, left_true, design, covariance, supports["R0"])
            for cap in cfg["receivers"]:
                supported = supports[cap]
                oracle = estimate_bank(matrices, left_true, design, covariance, supported)
                old = estimate_bank(matrices, state["old_left"], design, covariance, supported)
                pilot = estimate_bank(matrices, left_observed, design, covariance, supported)
                chosen = {
                    "cp_oracle": (0, "oracle"), "cp_pilot": (0, "pilot"),
                    "fixed_global_oracle": (fixed[cap, snr, "oracle"]["global"], "oracle"),
                    "fixed_global_pilot": (fixed[cap, snr, "pilot"]["global"], "pilot"),
                    "joint_oracle": (min(candidates, key=lambda i: oracle[i][0]), "oracle"),
                    "seq_oracle": (min(candidates, key=lambda i: sequential[i][0]), "oracle"),
                    "joint_old_tx_pilot_rx": (min(candidates, key=lambda i: old[i][0]), "pilot"),
                    "joint_local_shared_pilot": (min(candidates, key=lambda i: pilot[i][0]), "pilot"),
                }
                for family in FAMILIES:
                    members = [i for i in candidates if bank[i].family == family]
                    for csi, book in (("oracle", oracle), ("pilot", pilot)):
                        chosen[f"{family}_fixed_{csi}"] = (fixed[cap, snr, csi][family], csi)
                        chosen[f"{family}_joint_{csi}"] = (min(members, key=lambda i: book[i][0]), csi)
                    chosen[f"{family}_old_tx_pilot_rx"] = (min(members, key=lambda i: old[i][0]), "pilot")
                operators = {k: (matrices[i], (oracle if csi == "oracle" else pilot)[i][1], bank[i].id)
                             for k, (i, csi) in chosen.items()}
                for k, g in unitaries.items():
                    if unitary_gate[k]:
                        b = fit_lmmse(left_true @ g, covariance, supported)
                        operators[k] = (g, b, k)
                    else:
                        operators[k] = operators["cp_oracle"]
                outcomes = {}
                for method, (g, b, code) in operators.items():
                    estimated = (words @ (left_true @ g).T + noise @ state["a"].T) @ b.T
                    outcomes[method] = {**hard_metrics(estimated, words), "candidate": code,
                                        **operator_metrics(state["h"], state["a"], g, b, variance,
                                                           cfg["blocks"], len(s.active))}
                contrasts = {
                    "old_minus_fixed_global": outcomes["fixed_global_pilot"]["ser"] - outcomes["joint_old_tx_pilot_rx"]["ser"],
                    "oracle_minus_fixed_global": outcomes["fixed_global_oracle"]["ser"] - outcomes["joint_oracle"]["ser"],
                    "oracle_minus_CP": outcomes["cp_oracle"]["ser"] - outcomes["joint_oracle"]["ser"],
                    "oracle_joint_minus_sequential": outcomes["seq_oracle"]["ser"] - outcomes["joint_oracle"]["ser"],
                    "pilot_shared_minus_global": outcomes["fixed_global_pilot"]["ser"] - outcomes["joint_local_shared_pilot"]["ser"],
                }
                for family in FAMILIES:
                    contrasts[f"{family}_oracle_minus_CP"] = outcomes["cp_oracle"]["ser"] - outcomes[f"{family}_joint_oracle"]["ser"]
                    contrasts[f"{family}_oracle_minus_fixed"] = outcomes[f"{family}_fixed_oracle"]["ser"] - outcomes[f"{family}_joint_oracle"]["ser"]
                    contrasts[f"{family}_old_minus_global"] = outcomes["fixed_global_pilot"]["ser"] - outcomes[f"{family}_old_tx_pilot_rx"]["ser"]
                row = {"seed": seed, "cell": index, "target": list(regime), "snr_db": snr, "receiver": cap,
                       "lookahead_blocks": support_latency(supported, s.active),
                       "coefficient_budget": sum(map(len, supported)), "measured": state["measured"],
                       "unitary_resource_pass": unitary_gate, "outcomes": outcomes, "contrasts": contrasts}
                if cap == "R5":
                    for method in ("cp_oracle", "T4_joint_oracle", "T5_joint_oracle", "T6_joint_oracle", *unitaries):
                        g, b, _ = operators[method]
                        outcomes[method]["diagnostics"] = geometry(left_true @ g, b, covariance)
                if snr == 15 and cap == "R4c":
                    picked = [("max", lambda x, y: x > y), ("min", lambda x, y: x < y)]
                    for label, comparison in picked:
                        delta = contrasts["old_minus_fixed_global"]
                        if label not in notable or comparison(delta, notable[label][0]):
                            notable[label] = (delta, state, row, words[:256], noise[:256], variance, left_observed,
                                              {k: operators[k] for k in ("fixed_global_pilot", "joint_old_tx_pilot_rx", "joint_oracle")})
                tests.append(row)
        if (seed - cfg["starts"]["exploration"]) % 100 == cfg["draws"]["exploration"] - 1:
            print(f"Boundary {regime}: completed {cfg['draws']['exploration']} draws", flush=True)
    return tests, notable


def summary(cfg, rows):
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    draws = cfg["bootstrap_draws"]
    cells = len(cfg["delay_extent_cp"]) * len(cfg["rms_path_doppler_over_scs"])
    tables = []
    primary = None
    for snr, cap in itertools.product(cfg["snr_db"], cfg["receivers"]):
        groups = [tuple(r for r in rows if r["cell"] == index and r["snr_db"] == snr and r["receiver"] == cap)
                  for index in range(cells)]
        general = {"snr_db": snr, "receiver": cap, "by_physical_cell": [], "equal_weight_pool": {}}
        n = len(groups[0])
        indices = rng.integers(0, n, (cells, draws, n))
        for index, group in enumerate(groups):
            general["by_physical_cell"].append({"targets": group[0]["target"], "comparisons": {}, "n": len(group)})
        for field in groups[0][0]["contrasts"]:
            sample = np.array([[record["contrasts"][field] for record in group] for group in groups])
            means = sample[np.arange(cells)[:, None, None], indices].mean(axis=2)
            interval = lambda d: np.quantile(d, [.025, .975]).tolist()
            pooled = {"mean": float(sample.mean()), "ci95": interval(means.mean(axis=0)),
                      "label": "one pre-specified contrast" if (snr, cap, field) == (15, "R4c", "old_minus_fixed_global")
                      else "exploratory unadjusted"}
            general["equal_weight_pool"][field] = pooled
            if pooled["label"] == "one pre-specified contrast":
                primary = pooled
            for i, cell in enumerate(general["by_physical_cell"]):
                cell["comparisons"][field] = {"mean": float(sample[i].mean()), "ci95": interval(means[i])}
        tables.append(general)
    return primary, tables


def export(cfg, notable, output, digest, version):
    for label, (_, state, row, x, n, variance, left_est, methods) in notable.items():
        for method, (g, b, _) in methods.items():
            h, a = state["h"], state["a"]
            y = x @ (h @ g).T + n
            recovered = y @ a.T @ b.T
            name = f"mechanism-boundary-{label}-{method}"
            width = len(cfg["active"])
            write_case(output / "cases" / f"{name}.npz", {
                "case_id": name, "generation_command": "python -m ntn_v3.mechanism_boundary",
                "code_version": version, "config_sha256": digest, "seeds": {"channel": state["seed"]},
                "csi": {**state["timeline"], "method": method}, "resources": {"bank": "three finite resource ensembles"},
                "original_metrics": hard_metrics(recovered, x),
                "link_diagnostics": operator_metrics(h, a, g, b, variance, cfg["blocks"], width),
            }, H_true=h, left_est=left_est, G=g, A=a, B=b, Cn=np.float64(variance),
                x=x, n=n, y=y, x_hat=recovered, K_eff=b @ a @ h @ g,
                symbol_index=np.repeat(np.arange(cfg["blocks"]), width), frequency_index=np.tile(cfg["active"], cfg["blocks"]),
                time_index=np.arange(state["timeline"]["payload_samples"][0], state["timeline"]["payload_samples"][1] + 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    config_raw = args.config.read_bytes()
    cfg = json.loads(config_raw)
    reference_raw = Path(cfg["grid"]).read_bytes()
    references = json.loads(reference_raw)
    cfg = {**references["c"], **cfg}
    s, g0, a0 = grid(cfg)
    seeds = seed_pairs(cfg)
    bank, rankings, supports, gate, closure = build_analysis(cfg, s, g0, a0, references["resources"], seeds["development"])
    print(f"Development complete: {len(bank)} candidates passed resource screening", flush=True)
    tests, notable = run_test(cfg, s, g0, a0, bank, rankings, supports, gate, seeds["exploration"])
    primary, tables = summary(cfg, tests)
    args.output.mkdir(exist_ok=True, parents=True)
    digest = hashlib.sha256(config_raw).hexdigest()
    code = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() + "+ntn_v3"
    report = {"config_sha256": digest, "c_grid_config_sha256": hashlib.sha256(reference_raw).hexdigest(),
              "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "code_version": code, "config": cfg, "closure": closure,
              "candidate_ids": [member.id for member in bank],
              "fixed_candidates": {str(k): {family: bank[i].id for family, i in v.items()} for k, v in rankings.items()},
              "primary": primary, "tables": tables, "data": tests}
    target = args.output / "results.json"
    target.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    export(cfg, notable, args.output, digest, code)
    print("Primary:", primary)


if __name__ == "__main__":
    main()
