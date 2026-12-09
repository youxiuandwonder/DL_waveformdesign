"""Refit dense transmitters with a population OOB check after finite-bank overfitting."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.optimize import minimize
import torch

from ntn.link import load_upstream
from ntn_v2.baselines import fit_lmmse, receiver_support
from ntn_v2.metrics import ResourceGate, hard_metrics, proper_noise, qpsk
from ntn_v2.run_search import case_noise, frame, grid, left_for
from .optimization_confirmation import PROTOCOL, RESULTS, WORKER
from .optimization_continuous import (
    Chart, DifferentiableGate, Profile, operator_metrics, screen_candidate, tensor, write_evidence,
)

NEW_RESOURCE_SEED = 957100
NEW_RESOURCE_WORDS = 8192
POPULATION_MARGIN_DB = .05
BUDGETS = (80, 240)


class PopulationGate(DifferentiableGate):
    """OOB power of unit-covariance input from the waveform Gram spectrum."""

    def __init__(self, gate):
        super().__init__(gate)
        self.reference = self.population_oob_db(tensor(gate.g0)).item()

    def population_oob_db(self, g):
        spectrum = torch.fft.fft(g, dim=0)
        n = len(spectrum)
        width = n * self.oversampling
        half = n // 2
        if width != n and n % 2 == 0:
            nyquist = .5 * spectrum[half:half + 1]
            gap = spectrum.new_zeros((width - n - 1, g.shape[1]))
            spectrum = torch.cat((spectrum[:half], nyquist, gap, nyquist, spectrum[half + 1:]))
        elif width != n:
            gap = spectrum.new_zeros((width - n, g.shape[1]))
            spectrum = torch.cat((spectrum[:half + 1], gap, spectrum[half + 1:]))
        power = spectrum.abs().square().sum(dim=1)
        return 10 * torch.log10(power[self.oob].sum() / power.sum())

    def __call__(self, g):
        # Reserve a fixed 0.05 dB margin for finite-frame variation. Validation
        # words from either challenge are absent from the optimization gate.
        target = self.reference + self.gate.config["oob_increase_db"] - POPULATION_MARGIN_DB
        scaled = (self.population_oob_db(g) - target) / .1
        return torch.cat((super().__call__(g), scaled.reshape(1)))


def fit(profile, gate, warm):
    chart = profile.chart
    origin = chart.center
    best, selected = profile.evaluate(origin)["objective"], origin.copy()
    brackets = (1., .995, .99, .98, .96, .93, .9, .8, .7, .6, .5, .4, .3, .2, .1)
    bounds = list(zip(chart.lower, chart.upper))
    histories = []
    for budget in BUDGETS:
        for name, initial in (("CP", origin), ("previous_search", warm)):
            rows = []
            saved = None

            def evaluate(v):
                nonlocal saved
                if saved is None or not np.array_equal(saved[0], v):
                    saved = v.copy(), profile.evaluate(v, grad=True)
                return saved[1]

            def objective(v):
                result = evaluate(v)
                return result["merit"], result["derivative"]

            def record(v, recorded=True):
                nonlocal best, selected
                result = evaluate(v) if recorded else profile.evaluate(v)
                if recorded:
                    rows.append({key: val for key, val in result.items() if key != "derivative"} |
                                {"merit_gradient_l2": float(np.linalg.norm(result["derivative"]))})
                if max(result["resource_slack_0p1dB"]) <= 1e-9 and result["objective"] < best:
                    _, passed = screen_candidate(v, chart, gate)
                    if passed:
                        best, selected = result["objective"], v.copy()

            record(initial)
            search = minimize(objective, initial, jac=True, method="L-BFGS-B", bounds=bounds, callback=record,
                              options={"maxiter": budget, "maxcor": 20, "maxls": 60, "ftol": 1e-13, "gtol": 1e-8})
            for ratio in brackets:
                record(origin + ratio * (search.x - origin), recorded=False)
            histories.append({"start": name, "budget": budget, "iterations": search.nit, "evaluations": search.nfev,
                              "termination": search.message, "trace": rows, "best_feasible_so_far": best})
    return selected, best, histories


def run(protocol, previous_path, output, worker):
    settings = json.loads(protocol.read_text(encoding="utf-8"))
    config_all = json.loads(Path(settings["reference_config"]).read_text(encoding="utf-8"))
    previous = json.loads(previous_path.read_text(encoding="utf-8"))
    config, spec = config_all["c"], settings["optimization"]
    upstream = load_upstream()
    structure, g0 = grid(upstream, config)
    resource_settings = config_all["resources"]
    gate = ResourceGate(g0, structure, config["blocks"], resource_settings)
    population = PopulationGate(gate)
    validation = ResourceGate(g0, structure, config["blocks"], {
        **resource_settings, "validation_seed": NEW_RESOURCE_SEED, "qpsk_frames": NEW_RESOURCE_WORDS,
    })
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    upstream_results_hash = hashlib.sha256(previous_path.read_bytes()).hexdigest()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    metadata = {"source_sha256": source_hash, "input_sha256": upstream_results_hash,
                "challenge_seed": NEW_RESOURCE_SEED, "challenge_words": NEW_RESOURCE_WORDS,
                "population_oob_margin_db": POPULATION_MARGIN_DB, "budgets": BUDGETS,
                "classification": "post hoc revision tested on fresh resource words; finite budget reference"}
    rows = []
    for kind, seed, snr_db, csi, cap in spec["cases"]:
        old = next(item for item in previous["results"] if item["channel_seed"] == seed and item["family"] == "T8")
        obs = frame(upstream, structure, config, kind, seed, worker)
        variance, covariance = case_noise(g0, obs.analysis, snr_db)
        supports = receiver_support(config["blocks"], structure.active, cap)
        chart = Chart("T8", g0, structure, config["blocks"])
        h, a, left = obs._frame.link.channel_matrix(), obs.analysis, left_for(obs, csi)
        problem = Profile(chart, population, left, covariance, supports, spec["penalty"])
        v, value, history = fit(problem, gate, np.array(old["fitted_coordinates"]))
        g = chart(tensor(v)).numpy()
        calibration, passed_calibration = screen_candidate(v, chart, gate)
        assert passed_calibration
        checked = validation.check(g, "validation")
        old_g = chart(tensor(old["fitted_coordinates"])).numpy()
        b = fit_lmmse(left @ g, covariance, supports)
        words = qpsk(seed + 600000, spec["test_words"], g0.shape[1])
        noise = proper_noise(seed + 700000, len(words), len(g0), variance)
        metrics = hard_metrics(((words @ (h @ g).T + noise) @ a.T) @ b.T, words)
        name = f"optimization-repaired-{kind}-{seed}-{cap}-{csi}-T8"
        rows.append({"case_id": name, "previous_design_mse": old["best_objective"], "repaired_design_mse": value,
                     "previous_population_oob_increase_db": float(population.population_oob_db(tensor(old_g))) -
                     population.reference, "repaired_population_oob_increase_db":
                     float(population.population_oob_db(tensor(g))) - population.reference,
                     "stationarity": problem.stationarity(v), "frames": checked,
                     "test_metrics": metrics, **operator_metrics(h, a, g, b, variance, config["blocks"],
                                                                  len(structure.active)), "search": history})
        write_evidence(
            output.parent, name, words, noise, variance, g, a, b, h, obs.left_est, structure, config,
            {"case_id": name, "generation_command": "python -m ntn_v3.optimization_repair",
             "code_version": commit + "+ntn_v3", "config_sha256": source_hash,
             "seeds": {"channel": seed, "words": seed + 600000, "noise": seed + 700000},
             "csi": {"condition": csi, "channel": obs.metadata}, "original_metrics": metrics,
             "resources": {"design": calibration, "new_challenge": checked}},
        )
        print(name, value, checked["passed"], checked["constraint_residuals"], flush=True)
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps({**metadata, "cases": rows}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--previous", type=Path, default=RESULTS / "continuous.json")
    parser.add_argument("--output", type=Path, default=RESULTS / "population-oob-repair.json")
    parser.add_argument("--worker", type=Path, default=WORKER)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.protocol, args.previous, args.output, args.worker)


if __name__ == "__main__":
    main()
