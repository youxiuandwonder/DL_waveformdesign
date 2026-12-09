"""Exploratory conditional-SER optimization with a fixed receive support."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from scipy.optimize import brentq, minimize
from scipy.special import ndtr

from ntn.link import load_upstream
from ntn_v2.baselines import fit_lmmse, receiver_support
from ntn_v2.e4_search import conditional_qpsk_ser
from ntn_v2.metrics import ResourceGate, conditioned_ser, hard_metrics, proper_noise, qpsk
from ntn_v2.run_search import case_noise, frame, grid, left_for
from .optimization_confirmation import RESULTS, WORKER
from .optimization_continuous import (Chart, DifferentiableGate, COMPLEX, operator_metrics,
                                      screen_candidate, tensor, write_evidence)

PROTOCOL = Path("research/optimization_ser_protocol.json")


class SerProblem:
    def __init__(self, chart, left, covariance, supports, words, gate, penalty):
        self.chart, self.left, self.covariance = chart, tensor(left), tensor(covariance)
        self.words = tensor(words)
        self.real_sign, self.imag_sign = self.words.real.sign(), self.words.imag.sign()
        self.gate, self.penalty = gate, penalty
        self.rows = np.repeat(np.arange(len(supports)), list(map(len, supports)))
        self.columns = np.concatenate(supports)
        self.tx_size = len(chart.center)
        size = len(self.rows)
        self.initial_rx = fit_lmmse(left @ chart.g0.numpy(), covariance, supports)
        normalized = self.initial_rx / np.maximum(np.linalg.norm(self.initial_rx, axis=1, keepdims=True), 1e-15)
        initial = normalized[self.rows, self.columns]
        self.origin = np.r_[chart.center, initial.real, initial.imag]
        self.bounds = list(zip(np.r_[chart.lower, np.full(2 * size, -2.)],
                               np.r_[chart.upper, np.full(2 * size, 2.)]))

    def decode(self, v):
        g = self.chart(v[:self.tx_size])
        real, imag = v[self.tx_size:].chunk(2)
        b = v.new_zeros(self.initial_rx.shape, dtype=COMPLEX)
        b[self.rows, self.columns] = torch.complex(real, imag)
        # Marginal SER is invariant to positive row scaling. Normalize the
        # reported B to set this gauge and avoid vanishing noise denominators.
        b = b / torch.clamp_min(torch.linalg.vector_norm(b, dim=1, keepdim=True), 1e-12)
        return g, b

    def score(self, v, gradient=False):
        tv = tensor(v).requires_grad_(gradient)
        g, b = self.decode(tv)
        effective = b @ self.left @ g
        predicted = self.words @ effective.T
        noise = (b @ self.covariance @ b.mH).diagonal().real
        deviation = torch.sqrt(torch.clamp_min(noise / 2, 1e-15))
        real_ok = torch.special.ndtr(predicted.real * self.real_sign / deviation)
        imag_ok = torch.special.ndtr(predicted.imag * self.imag_sign / deviation)
        ser = 1. - (real_ok * imag_ok).mean()
        slack = self.gate(g)
        merit = ser + self.penalty * (slack.relu().square().sum())
        diagnostic = {"conditional_ser": float(ser.detach()), "merit": float(merit.detach()),
                      "resource_slack_0p1dB": slack.detach().numpy().tolist()}
        if gradient:
            derivative, = torch.autograd.grad(merit, tv)
            return diagnostic, derivative.numpy()
        return diagnostic


def fit(problem, gate, budget):
    best, selected, trace = 1., None, []
    origin = problem.origin

    def objective(v):
        info, derivative = problem.score(v, gradient=True)
        return info["merit"], derivative

    def record(v, trace_enabled=True):
        nonlocal best, selected
        info, gradient = problem.score(v, gradient=True)
        if trace_enabled:
            trace.append({**info, "merit_gradient_linf": float(np.linalg.norm(gradient, ord=np.inf))})
        if info["conditional_ser"] < best and max(info["resource_slack_0p1dB"]) <= 1e-9:
            _, valid = screen_candidate(v[:problem.tx_size], problem.chart, gate)
            if valid:
                best, selected = info["conditional_ser"], v.copy()

    record(origin)
    result = minimize(objective, origin, method="L-BFGS-B", bounds=problem.bounds, jac=True, callback=record,
                      options={"maxiter": budget, "maxcor": 15, "ftol": 1e-12, "gtol": 1e-8})
    for scale in (1., .995, .99, .98, .96, .9, .8, .6, .4, .2, 0.):
        candidate = result.x.copy()
        candidate[:problem.tx_size] = origin[:problem.tx_size] + scale * (
            result.x[:problem.tx_size] - origin[:problem.tx_size])
        record(candidate, trace_enabled=False)
    if selected is None:
        raise RuntimeError("CP closure was lost")
    g, b = problem.decode(tensor(selected))
    checked, valid = screen_candidate(selected[:problem.tx_size], problem.chart, gate)
    assert valid
    return g.numpy(), b.numpy(), {"iterations": result.nit, "evaluations": result.nfev,
                                "termination": result.message, "design_conditional_SER": best, "trace": trace,
                                "resource_validation": checked}


def controls():
    """Exact finite QPSK integration and unconstrained energy-only two-mode controls."""
    roots = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j]) / np.sqrt(2)
    transfer = np.array([[.8, .18j], [.21, .61 + .13j]])
    variance = np.array([.17, .14])
    words = np.array([(first, second) for first in roots for second in roots])
    independent = conditional_qpsk_ser(transfer, variance, roots)
    direct = float(np.mean(1 - np.prod(
        ndtr(np.stack(((words @ transfer.T).real * np.sign(words.real),
                       (words @ transfer.T).imag * np.sign(words.imag))) / np.sqrt(variance / 2)), axis=0)))
    if abs(independent - direct) > 1e-12:
        raise RuntimeError("Conditional SER implementation disagrees with exact QPSK enumeration")
    gain = np.array([3.1, .42])
    total_power = 2.

    def power(multiplier):
        return np.maximum((np.sqrt(gain / multiplier) - 1) / gain, 0)

    allocation = power(brentq(lambda multiplier: power(multiplier).sum() - total_power, 1e-5, gain.max()))
    dense_search = np.linspace(0, total_power, 100001)
    mse = lambda p: (1 / (1 + gain * p)).mean(axis=-1)
    exhaustive = float(mse(np.column_stack((dense_search, total_power - dense_search))).min())
    analytic = float(mse(allocation))
    if abs(analytic - exhaustive) > 1e-9:
        raise RuntimeError("Analytic energy-only reference disagrees with the exhaustive grid")
    return {"two_symbol_exact_SER": independent, "two_symbol_population_SER_via_vectorization": direct,
            "two_mode_energy_only_allocation": allocation.tolist(), "two_mode_analytic_MSE": analytic,
            "two_mode_exhaustive_grid_MSE": exhaustive,
            "two_mode_scope": "toy channel with full receive support and only a sum-power constraint"}


def run(protocol, output, worker):
    raw = protocol.read_bytes()
    spec = json.loads(raw)
    config_raw = Path(spec["reference_config"]).read_bytes()
    config_all = json.loads(config_raw)
    config = config_all["c"]
    upstream = load_upstream()
    structure, g0 = grid(upstream, config)
    obs = frame(upstream, structure, config, spec["scenario"], spec["seed"], worker)
    gate = ResourceGate(g0, structure, config["blocks"], config_all["resources"])
    derivative_gate = DifferentiableGate(gate)
    supports = receiver_support(config["blocks"], structure.active, spec["receiver"])
    variance, covariance = case_noise(g0, obs.analysis, spec["snr_db"])
    raw_h, a, left = obs._frame.link.channel_matrix(), obs.analysis, left_for(obs, spec["csi"])
    seed = spec["seed"]
    all_design = qpsk(seed + 800000, max(spec["prefix_sizes"]), g0.shape[1])
    held = qpsk(seed + 900000, spec["held_words"], g0.shape[1])
    noise = proper_noise(seed + 1000000, len(held), len(g0), variance)
    probe = held[:2048].copy()
    probe_noise = noise[:2048].copy()

    def measure(g, b):
        hard = hard_metrics(((held @ (raw_h @ g).T + noise) @ a.T) @ b.T, held)
        held_conditioned = conditioned_ser(b @ a @ raw_h @ g, b @ covariance @ b.conj().T, held)
        return {"hard": hard, "conditioned_SER": held_conditioned,
                "operators": operator_metrics(raw_h, a, g, b, variance, config["blocks"], len(structure.active))}

    hashes = {"protocol_sha256": hashlib.sha256(raw).hexdigest(),
              "reference_config_sha256": hashlib.sha256(config_raw).hexdigest()}
    rows = []
    reference_b = fit_lmmse(left @ g0, covariance, supports)
    baseline = measure(g0, reference_b)
    code = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    comparison = {"scope": "one native channel and oracle CSI; independent assessment QPSK/noise within the channel",
                  "reference": baseline, "protocol": spec, "controls": controls(), **hashes, "cases": rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    for count in spec["prefix_sizes"]:
        for family in spec["families"]:
            chart = Chart(family, g0, structure, config["blocks"])
            problem = SerProblem(chart, left, covariance, supports, all_design[:count], derivative_gate, spec["penalty"])
            g, b, solved = fit(problem, gate, spec["iterations"])
            measured = measure(g, b)
            rows.append({"count": count, "family": family, "parameters": len(problem.origin),
                         **solved, "held_out": measured})
            print(f"SER {family}, {count} words: design {solved['design_conditional_SER']:.6f}, "
                  f"held {measured['conditioned_SER']:.6f}", flush=True)
            if count == spec["prefix_sizes"][-1]:
                name = f"optimization-SER-{spec['scenario']}-{seed}-{family}-{count}"
                original = hard_metrics(((probe @ (raw_h @ g).T + probe_noise) @ a.T) @ b.T, probe)
                write_evidence(output.parent, name, probe, probe_noise, variance, g, a, b, raw_h, obs.left_est,
                               structure, config,
                               {"case_id": name, "generation_command": "python -m ntn_v3.optimization_ser",
                                "code_version": code + "+ntn_v3", "config_sha256": hashes["protocol_sha256"],
                                "seeds": {"channel": seed, "words": seed + 900000, "noise": seed + 1000000},
                                "csi": {"condition": spec["csi"], "channel": obs.metadata},
                                "original_metrics": original, "resources": solved["resource_validation"]})
            temporary = output.with_suffix(".tmp")
            temporary.write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--output", type=Path, default=RESULTS / "ser-objective.json")
    parser.add_argument("--worker", type=Path, default=WORKER)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.protocol, args.output, args.worker)


if __name__ == "__main__":
    main()
