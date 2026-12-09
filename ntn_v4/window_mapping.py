"""Statistical window optimization and conventional mappings on held-out q cells."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import RegularGridInterpolator, RectBivariateSpline
from scipy.optimize import minimize_scalar
from scipy.signal import resample

from audit.evidence import write_case
from audit.independent_reference import verify_case
from ntn_v2.baselines import fit_lmmse, receiver_support
from ntn_v2.metrics import ResourceGate, hard_metrics
from ntn_v4.physical_grid import apply_signed_taps, draw, geometry, seed_for, trial

GRID = Path("configs/ntn_v4/grid.json")
PROTOCOL = Path("research/v4/window_mapping_protocol.json")
DEFAULT = Path("results/ntn_v4")


class WindowFamily:
    def __init__(self, geom, spec):
        self.g0 = geom.g
        self.norm = np.linalg.norm(geom.g)
        samples = np.arange(geom.fft + geom.cp) + .5
        self.taper = np.tile(np.cos(2 * np.pi * samples / (geom.fft + geom.cp)), geom.blocks)
        rules = spec["resource_gate"]
        grid = SimpleNamespace(active=geom.active, n=geom.fft)
        self.gate = ResourceGate(geom.g, grid, geom.blocks, rules)
        self._resource_cache = {}
        self.population_reference = self.population_leakage(self.g0)
        self.sweep = np.linspace(spec["min_window_coefficient"], spec["max_window_coefficient"],
                                 spec["window_grid_points"])
        origin = int(np.argmin(abs(self.sweep)))
        self.sweep[origin] = 0.0
        feasible = np.array([self.measure(a, "calibration")["passed"] for a in self.sweep])
        left = origin
        right = origin
        while left and feasible[left - 1]:
            left -= 1
        while right + 1 < len(feasible) and feasible[right + 1]:
            right += 1
        self.sweep = self.sweep[left:right + 1]
        self.lower, self.upper = float(self.sweep[0]), float(self.sweep[-1])

    def matrix(self, alpha):
        g = self.g0 * np.exp(alpha * self.taper[:, None])
        return g * (self.norm / np.linalg.norm(g))

    def population_leakage(self, g):
        interp = resample(g, len(g) * self.gate.factor, axis=0)
        power = abs(np.fft.fft(interp, axis=0)) ** 2
        return float(10 * np.log10(power[self.gate.out_of_band].sum() / power.sum()))

    def measure(self, alpha, split):
        key = float(alpha), split
        if key not in self._resource_cache:
            g = self.matrix(alpha)
            result = self.gate.check(g, split)
            residual = self.population_leakage(g) - self.population_reference - self.gate.config["oob_increase_db"]
            result["constraint_residuals"]["population_oob_db"] = float(residual)
            result["passed"] = bool(result["passed"] and residual <= 0)
            self._resource_cache[key] = result
        return self._resource_cache[key]

    def fit(self, observations, noise, support, xtol):
        def cost(alpha):
            g = self.matrix(alpha)
            value = 0.
            for left in observations:
                transfer = left @ g
                b = fit_lmmse(transfer, noise, support)
                value += 1 - np.einsum("ij,ji->", b, transfer).real / transfer.shape[1]
            return float(value / len(observations))

        loss = np.array([cost(a) for a in self.sweep])
        best = int(np.argmin(loss))
        alpha = float(self.sweep[best])
        objective = float(loss[best])
        calls = len(loss)
        bracket = self.sweep[max(0, best - 1)], self.sweep[min(len(loss) - 1, best + 1)]
        if bracket[0] < bracket[1]:
            refined = minimize_scalar(cost, method="bounded", bounds=bracket, options={"xatol": xtol})
            calls += refined.nfev
            if refined.success and refined.fun < objective and self.measure(refined.x, "calibration")["passed"]:
                alpha, objective = float(refined.x), float(refined.fun)
        return {"alpha": alpha, "averaged_development_mse": objective, "objective_calls": int(calls)}


def features(values, scales):
    return np.log1p(values / scales)


def map_alphas(config, spec, fit_by_cell, all_points, site_points):
    scales = np.array([spec["feature_scale_delay"], spec["feature_scale_doppler"]])
    all_features = features(np.array(all_points), scales)
    sitex = features(np.array(config["delay"])[spec["fit_delay_indices"]], scales[0])
    sitey = features(np.array(config["doppler"])[spec["fit_doppler_indices"]], scales[1])
    fit = np.array([fit_by_cell[cell]["alpha"] for cell in site_points]).reshape(len(sitex), len(sitey))
    multilinear = RegularGridInterpolator((sitex, sitey), fit, method="linear")
    spline = RectBivariateSpline(sitex, sitey, fit, kx=2, ky=2, s=0)
    closest = RegularGridInterpolator((sitex, sitey), fit, method="nearest")

    def polynomial(features):
        x, y = features.T
        return np.column_stack((np.ones(len(x)), x, y, x * x, x * y, y * y))

    site_feat = all_features[site_points]
    design = polynomial(site_feat)
    penalty = np.diag([0., 1., 1., 1., 1., 1.]) * spec["ridge_coefficient"]
    beta = np.linalg.solve(design.T @ design + penalty, design.T @ fit.ravel())
    return {
        "nearest": closest(all_features),
        "multilinear": multilinear(all_features),
        "tensor_quadratic_spline": spline.ev(*all_features.T),
        "ridge_quadratic": polynomial(all_features) @ beta,
    }


def score_waveform(g, state, x, noise, variance, support):
    a = state.a
    left = a @ state.h
    k = left @ g
    covariance = variance * a @ a.conj().T
    b = fit_lmmse(k, covariance, support)
    y = apply_signed_taps(state.taps, state.lags, x @ g.T) + noise
    estimate = (y @ a.T) @ b.T
    score = hard_metrics(estimate, x)
    score["unit_mse"] = float(1 - np.einsum("ij,ji->", b, k).real / k.shape[1])
    return score, b, y, estimate, b @ k


def aggregate(held_cells, predictions, records, spec):
    table = {}
    rng = np.random.default_rng(spec["bootstrap_seed"])
    count = len(held_cells[0])
    picks = rng.integers(count, size=(spec["bootstrap_draws"], len(held_cells), count))
    candidate_names = records[0]["scores"]

    def paired(method, comparator, metric):
        deltas = np.array([[row["scores"][comparator][metric] - row["scores"][method][metric]
                            for row in cell] for cell in held_cells])
        aggregate_deltas = np.take_along_axis(deltas[None, :, :], picks, axis=2).mean(axis=(1, 2))
        return {
            "mean": float(deltas.mean()),
            "ci95": np.quantile(aggregate_deltas, [.025, .975]).tolist(),
            "aggregate_gain_by_q": deltas.mean(axis=1).tolist(),
        }

    for method in candidate_names:
        values = np.array([row["scores"][method]["ser"] for group in held_cells for row in group])
        mse = np.array([row["scores"][method]["unit_mse"] for group in held_cells for row in group])
        relative_to_global = paired(method, "H0_seen_q", "ser")
        table[method] = {
            "ser": float(values.mean()),
            "unit_mse": float(mse.mean()),
            "gain_from_seen_q_global": relative_to_global,
            "gain_from_all_q_global": paired(method, "H0_all_q", "ser"),
            "gap_to_q_development_optimum": paired("H1_q_oracle_labels", method, "ser"),
            "mse_gain_from_seen_q_global": paired(method, "H0_seen_q", "unit_mse"),
        }
        if method in predictions:
            cell_ids = [cell[0]["cell"] for cell in held_cells]
            coefficients = predictions[method][cell_ids]
            optimal = predictions["H1_q_oracle_labels"][cell_ids]
            table[method]["held_q_alpha_rmse"] = float(np.sqrt(np.mean((coefficients - optimal) ** 2)))
    return table


def export(out, geom, state, alpha_values, family, support, seed, ctx, words, snr):
    x, noise, variance = trial(geom, seed, snr, words)
    entries = {}
    for method, alpha in alpha_values.items():
        g = family.matrix(alpha)
        score, b, y, estimate, transfer = score_waveform(g, state, x, noise, variance, support)
        path = out / "window_mapping_cases" / f"window-{seed}-{method}.npz"
        digest = write_case(
            path,
            {
                **ctx,
                "case_id": path.stem,
                "seeds": {"channel": state.metadata["seed"], "bits": seed + 100_000_000,
                          "noise": seed + 200_000_000},
                "csi": "R1 ideal receiver CSI with true common compensation",
                "resources": {"alpha": alpha, "evaluation": family.measure(alpha, "validation")},
                "original_metrics": score,
                "physical_parameters": state.metadata,
            },
            H_true=state.h, H_est=state.h, G=g, A=state.a, B=b, Cn=np.array(variance), x=x, n=noise, y=y,
            x_hat=estimate, K_eff=transfer, symbol_index=np.repeat(np.arange(geom.blocks), len(geom.active)),
            frequency_index=np.tile(geom.active, geom.blocks), signed_lags=state.lags, raw_taps=state.taps,
        )
        verification = verify_case(path)
        entries[method] = {"path": str(path), "sha256": digest,
                           "equipment_error": verification["reconstruction_errors"]}
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    args = parser.parse_args()
    config = json.loads(GRID.read_text(encoding="utf-8"))
    spec = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    geom = geometry(config)
    family = WindowFamily(geom, spec)
    support = receiver_support(geom.blocks, geom.active, spec["receiver"])
    snr = spec["snr_db"]
    words = spec["words_per_draw"]
    dimensions = len(config["doppler"])
    noise = np.eye(geom.dimension) * geom.sample_power * 10 ** (-snr / 10)
    points = list(itertools.product(config["delay"], config["doppler"]))
    training = [i * dimensions + j for i in spec["fit_delay_indices"] for j in spec["fit_doppler_indices"]]
    development = {}
    optima = {}
    for cell, point in enumerate(points):
        development[cell] = [draw(geom, *point, seed_for(config, cell, "development", index)).left
                             for index in range(config["draws"]["development"])]
        optima[cell] = family.fit(development[cell], noise, support, spec["scalar_tolerance"])
        print(f"window mapping development cell {cell + 1}/{len(points)}", flush=True)
    all_dev = [left for a in development.values() for left in a]
    seen_dev = [left for cell in training for left in development[cell]]
    h0_all = family.fit(all_dev, noise, support, spec["scalar_tolerance"])
    h0_seen = family.fit(seen_dev, noise, support, spec["scalar_tolerance"])
    predictions = map_alphas(config, spec, optima, points, training)
    predictions["H0_all_q"] = np.full(len(points), h0_all["alpha"])
    predictions["H0_seen_q"] = np.full(len(points), h0_seen["alpha"])
    predictions["H1_q_oracle_labels"] = np.array([optima[cell]["alpha"] for cell in range(len(points))])
    predictions["CP"] = np.zeros(len(points))
    safeguards = {}
    for method, chosen in predictions.items():
        limited = np.clip(chosen, family.lower, family.upper)
        rejected = [index for index, value in enumerate(limited)
                    if not family.measure(value, "validation")["passed"]]
        safeguards[method] = {
            "unclipped_coefficients": chosen.tolist(),
            "clipped_cells": np.flatnonzero(limited != chosen).tolist(),
            "independent_validation_failed_CPFallback_cells": rejected,
        }
        limited[rejected] = 0
        predictions[method] = limited

    records = []
    held = []
    evidence = {}
    paths = [GRID, PROTOCOL, Path(__file__), Path("ntn_v4/physical_grid.py")]
    context = {
        "code_version": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "config_sha256": hashlib.sha256(GRID.read_bytes()).hexdigest(),
        "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        "generation_command": "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m ntn_v4.window_mapping",
    }
    for cell, point in enumerate(points):
        group = []
        alphas = {method: float(values[cell]) for method, values in predictions.items()}
        matrices = {method: family.matrix(alpha) for method, alpha in alphas.items()}
        for index in range(config["draws"]["evaluation"]):
            seed = seed_for(config, cell, "evaluation", index)
            state = draw(geom, *point, seed)
            x, raw_noise, variance = trial(geom, seed, snr, words)
            row = {
                "cell": cell, "split": "unseen_q" if cell not in training else "seen_q_unseen_realization",
                "seed": seed, "rho_tau": point[0], "rho_nu": point[1],
                "scores": {method: score_waveform(g, state, x, raw_noise, variance, support)[0]
                           for method, g in matrices.items()},
            }
            group.append(row)
            if index == 0 and cell in (1, 13, 28):
                pair = {k: alphas[k] for k in ("H0_seen_q", "H1_q_oracle_labels", "multilinear", "ridge_quadratic")}
                evidence[cell] = export(args.out, geom, state, pair, family, support, seed, context, words, snr)
        records.extend(group)
        if cell not in training:
            held.append(group)
    payload = {
        **context,
        "receiver": spec["receiver"],
        "snr_db": snr,
        "estimation_target": "Unit-covariance MSE under ideal R1 CSI on disjoint development draws",
        "statistical_scope": "Exploratory on a fixed held-out q grid, paired to each waveform",
        "fit_geometry": {"training_sites": training, "held_out_q": [g[0]["cell"] for g in held],
                         "development_channels_per_q": config["draws"]["development"],
                         "evaluation_channels_per_q": config["draws"]["evaluation"]},
        "calibrated_alpha_interval": [family.lower, family.upper],
        "resource": {
            "config": spec["resource_gate"], "safeguards": safeguards,
            "checks": {name: [family.measure(a, "validation") for a in values] for name, values in predictions.items()},
        },
        "fit": {"H0_seen_q": h0_seen, "H0_all_q": h0_all, "H1_by_q": optima},
        "alphas": {method: a.tolist() for method, a in predictions.items()},
        "summary": aggregate(held, predictions, records, spec),
        "raw_evidence": evidence,
        "seed_rows": records,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    file = args.out / "window_mapping.json"
    temporary = file.with_suffix(".part")
    temporary.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(file)


if __name__ == "__main__":
    main()
