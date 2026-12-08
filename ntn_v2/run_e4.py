"""Run V2-D tiny-grid, per-family E4 best-found feasible references."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from ntn.link import load_upstream
from .baselines import fit_lmmse, receiver_support
from .e4_search import constrained_direct_search
from .metrics import ResourceGate, conditioned_ser, hard_metrics, proper_noise, qpsk
from .run_search import CONFIG, FAMILIES, case_noise, check_prerequisites, frame, grid, left_for
from .transmitters import build_candidate


def complex_coordinates(coordinates):
    real, imaginary = np.split(coordinates, 2)
    return real + 1j * imaginary


def family_parameters(family, g0, structure, vector=None):
    """Describe the tested small-grid feasible family charts in real coordinates."""
    m = len(structure.active)
    first, second = m // 2, (m - 1) // 2
    count = {"T0": 0, "T1": 4, "T2": structure.length, "T3": m, "T4": 2 * (first + second),
             "T5": 2 * (first + second) + m, "T6": m + 4 * (m - 1), "T7": 2, "T8": 2 * g0.size}[family]
    bound = {"T0": 0.0, "T1": .15, "T2": .6, "T3": np.pi, "T4": .8, "T5": .8,
             "T6": .3, "T7": .25 / np.sqrt(2), "T8": np.sqrt(g0.shape[1])}[family]
    origin = np.zeros(count)
    if family == "T8":
        origin = np.concatenate((g0.ravel().real, g0.ravel().imag))
    if vector is None:
        return origin, bound
    if family == "T0":
        return {}
    if family == "T1":
        return {"coefficients": vector}
    if family in ("T2", "T3"):
        return {"phases": vector}
    if family in ("T4", "T5"):
        end = first + second
        params = {"angles": (vector[:first], vector[first:end]),
                  "phases": (vector[end:end + first], vector[end + first:2 * end])}
        if family == "T5":
            params["carrier_phases"] = vector[2 * end:]
        return params
    if family == "T6":
        values = complex_coordinates(vector[m:])
        return {"log_gains": vector[:m], "couplings": values[:m-1], "reverse_couplings": values[m-1:]}
    if family == "T7":
        return {"cp_offsets": (0,), "columns": (0,), "coefficients": complex_coordinates(vector)}
    return {"matrix": complex_coordinates(vector).reshape(g0.shape)}


class Problem:
    def __init__(self, family, g0, structure, blocks, screen, left, covariance, supports, words, objective):
        self.family, self.g0, self.structure, self.blocks, self.screen = family, g0, structure, blocks, screen
        self.left, self.covariance, self.supports, self.words, self.objective = left, covariance, supports, words, objective
        self.start, self.tx_bound = family_parameters(family, g0, structure)
        self.tx_size = len(self.start)
        self.rows = np.repeat(np.arange(len(supports)), [len(row) for row in supports])
        self.columns = np.concatenate(supports)
        self.rx_size = 2 * len(self.columns) if objective == "SER" else 0
        self.resource_cache = {}
        self.model_cache = {}

    def model(self, tx):
        key = tx.tobytes()
        if key not in self.model_cache:
            params = family_parameters(self.family, self.g0, self.structure, tx)
            g = build_candidate(self.family, self.g0, self.structure, self.blocks, params)
            h = self.left @ g
            b = fit_lmmse(h, self.covariance, self.supports)
            self.model_cache[key] = g, h, b
        return self.model_cache[key]

    def evaluate_resources(self, tx):
        key = tx.tobytes()
        if key not in self.resource_cache:
            self.resource_cache[key] = self.screen.check(self.model(tx)[0])
        return self.resource_cache[key]

    def constraints(self, vector):
        residuals = self.evaluate_resources(vector[:self.tx_size])["constraint_residuals"]
        return np.asarray(list(residuals.values()))

    def decode(self, vector):
        g, h, b = self.model(vector[:self.tx_size])
        if self.rx_size:
            b = b.copy()
            scale = np.maximum(np.linalg.norm(b, axis=1), np.finfo(float).tiny)
            b /= scale[:, None]
            b[self.rows, self.columns] += complex_coordinates(vector[self.tx_size:])
        return g, h, b

    def evaluate(self, vector):
        _, h, b = self.decode(vector)
        transfer = b @ h
        noise = b @ self.covariance @ b.conj().T
        if self.objective == "SER":
            return conditioned_ser(transfer, noise, self.words)
        return float((np.linalg.norm(transfer - np.eye(len(h))) ** 2 + np.trace(noise).real) / len(h))

    def solve(self, seed, config):
        zero_rx = np.zeros(self.rx_size)
        start = np.concatenate((self.start, zero_rx))
        if not len(start):
            return start, {"source": "fixed CP with analytical MMSE", "objective": self.evaluate(start),
                           "iterations": 0, "evaluations": 1, "termination": "fixed analytical solution",
                           "trace": [{"kind": "initial", "params": [], "constraints": self.constraints(start).tolist(),
                                      "objective": self.evaluate(start)}]}
        rng = np.random.default_rng(seed)
        perturbation = rng.normal(size=len(start)) * .018
        bounds = np.r_[np.full(self.tx_size, self.tx_bound), np.full(self.rx_size, 2.5)]
        initial = [("flat_tx_analytic_rx", start), ("signed_near_start_1", np.clip(start + perturbation, -bounds, bounds)),
                   ("signed_near_start_2", np.clip(start - perturbation, -bounds, bounds))]
        optimum = constrained_direct_search(
            initial, self.evaluate, self.constraints, bounds=(-bounds, bounds), seed=seed,
            max_iterations=config["iterations"], max_evaluations=config["evaluations_per_problem"],
            initial_step=.10, probes_per_iteration=4,
        )
        if optimum.params is None:
            raise RuntimeError("No admissible E4 reference; baseline should be feasible")
        return optimum.params, optimum.to_dict()


def run(upstream, cfg, worker, trace):
    config = cfg["d"]
    structure, g0 = grid(upstream, config)
    gate = ResourceGate(g0, structure, config["blocks"], cfg["resources"])
    supports = {cap: receiver_support(config["blocks"], structure.active, cap) for cap in config["rx"]}
    results, observations = [], []
    for index, kind in enumerate(config["channels"]):
        for base in config["seeds"]:
            seed = base + 1000 * index
            obs = frame(upstream, structure, config, kind, seed, worker)
            observations.append({"scenario": kind, "channel_seed": seed, "observation": obs.metadata})
            variance, noise_cov = case_noise(g0, obs.analysis, config["snr_db"])
            words = qpsk(seed + 210000, config["design_qpsk_frames"], g0.shape[1])
            test = qpsk(seed + 220000, config["test_qpsk_frames"], g0.shape[1])
            noise = proper_noise(seed + 230000, len(test), len(g0), variance) @ obs.analysis.T
            for csi in config["csi"]:
                for cap in config["rx"]:
                    for family in config.get("families", FAMILIES):
                        for target in ("MSE", "SER"):
                            problem = Problem(family, g0, structure, config["blocks"], gate, left_for(obs, csi),
                                              noise_cov, supports[cap], words, target)
                            vector, evidence = problem.solve(seed + config["search_seed"], config)
                            g, _, b = problem.decode(vector)
                            actual = (test @ (obs.left_true @ g).T + noise) @ b.T
                            case = {"scenario": kind, "seed": seed, "csi": csi, "receiver": cap, "family": family,
                                    "objective": target, "design_value": problem.evaluate(vector),
                                    "tx_parameters": problem.tx_size, "rx_search_parameters": problem.rx_size,
                                    "resource_validation": gate.check(g, "validation"),
                                    "source": evidence["source"], "termination": evidence["termination"],
                                    "iterations": evidence["iterations"], "evaluations": evidence["evaluations"],
                                    **hard_metrics(actual, test)}
                            results.append(case)
                            trace.write(json.dumps({"problem": len(results) - 1, **evidence}, allow_nan=False, separators=(",", ":")) + "\n")
            print(f"V2-D {kind} {seed}: {len(results)} references stored", file=sys.stderr, flush=True)
    return {"upstream_commit": upstream.revision, "observations": observations, "configuration": cfg,
            "references": results, "all_finite": all(np.isfinite(row["design_value"]) for row in results)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--upstream-root", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/ntn_v2/d-e4.json"))
    parser.add_argument("--trace", type=Path, default=Path("results/ntn_v2/d-e4-traces.jsonl.gz"))
    args = parser.parse_args()
    check_prerequisites()
    raw = args.config.read_bytes()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.trace.parent.mkdir(exist_ok=True, parents=True)
    with gzip.open(args.trace, "wt", encoding="utf-8") as stream:
        report = run(load_upstream(args.upstream_root), json.loads(raw), args.worker, stream)
    report["config_sha256"] = hashlib.sha256(raw).hexdigest()
    report["trace_sha256"] = hashlib.sha256(args.trace.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{len(report['references'])} objective-specific E4 references; {args.output}")


if __name__ == "__main__":
    main()
