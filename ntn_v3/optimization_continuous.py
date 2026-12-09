"""C-grid continuous transmitter optimization with a support-limited LMMSE profile."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from scipy.optimize import minimize, nnls

from ntn.link import load_upstream
from ntn_v2.baselines import fit_lmmse, receiver_support, support_latency
from ntn_v2.metrics import ResourceGate, conditioned_ser, hard_metrics, proper_noise, qpsk
from ntn_v2.run_e4 import family_parameters
from ntn_v2.run_search import case_noise, frame, grid, left_for
from .optimization_confirmation import PROTOCOL, RESULTS, WORKER

REAL = torch.float64
COMPLEX = torch.complex128


def tensor(value):
    return torch.from_numpy(np.asarray(value).copy())


def complex_coordinates(v):
    real, imaginary = v.chunk(2)
    return torch.complex(real, imaginary)


class Chart:
    """Torch charts with shared within-block parameters and explicit energy normalization."""

    def __init__(self, family, g0, structure, blocks):
        self.family = family
        self.g0 = tensor(g0)
        self.energy_root = torch.linalg.vector_norm(self.g0)
        self.blocks, self.width, self.length = blocks, len(structure.active), structure.length
        m = self.width
        self.center, bound = family_parameters(family if family != "X4" else "T0", g0, structure)
        if family == "X4":
            self.center = np.zeros(2 * (blocks - 1) * m)
            bound = .8
        self.lower, self.upper = np.full(len(self.center), -bound), np.full(len(self.center), bound)
        if family in ("T4", "T5"):
            self.lower[m - 1:2 * (m - 1)] = -np.pi
            self.upper[m - 1:2 * (m - 1)] = np.pi

    @staticmethod
    def rotation(group, angles, phases, left):
        cosine = torch.cos(angles)
        sine = torch.sin(angles) * torch.exp(1j * phases)
        right = left + 1
        updated = group.clone()
        updated[..., left] = cosine * group[..., left] - sine.conj() * group[..., right]
        updated[..., right] = sine * group[..., left] + cosine * group[..., right]
        return updated

    def __call__(self, v):
        f, g, m = self.family, self.g0, self.width
        if f == "T0":
            return g
        if f == "T1":
            centers = (torch.arange(self.length, dtype=REAL) + .5) / self.length
            modes = torch.arange(1, len(v) + 1, dtype=REAL)
            window = torch.exp(torch.cos(2 * torch.pi * centers[:, None] * modes) @ v)
            g = window.repeat(self.blocks)[:, None] * g
        elif f == "T2":
            g = torch.exp(1j * v).repeat(self.blocks)[:, None] * g
        elif f == "T3":
            g = g * torch.exp(1j * v).repeat(self.blocks)
        elif f in ("T4", "T5"):
            grouped = g.reshape(len(g), self.blocks, m)
            end = m - 1
            phases = v[end:2 * end]
            first = m // 2
            grouped = self.rotation(grouped, v[first:end], phases[first:], torch.arange(1, m - 1, 2))
            grouped = self.rotation(grouped, v[:first], phases[:first], torch.arange(0, m - 1, 2))
            if f == "T5":
                grouped = grouped * torch.exp(1j * v[2 * end:])
            g = grouped.reshape_as(g)
        elif f == "T6":
            upper, lower = complex_coordinates(v[m:]).chunk(2)
            mix = torch.diag(torch.exp(v[:m]).to(COMPLEX)) + torch.diag(upper, 1) + torch.diag(lower, -1)
            g = (g.reshape(len(g), self.blocks, m) @ mix).reshape_as(g)
        elif f == "T7":
            g = g.clone()
            base_norm = self.energy_root / np.sqrt(self.blocks)
            block_indices = torch.arange(self.blocks)
            g[block_indices * self.length, block_indices * m] += base_norm * complex_coordinates(v)[0]
        elif f == "T8":
            g = complex_coordinates(v).reshape_as(g)
        elif f == "X4":
            grouped = g.reshape(len(g), self.blocks, m).transpose(-1, -2)
            angles, phases = v.reshape(2, self.blocks - 1, m)
            for left in range(self.blocks - 1):
                grouped = self.rotation(grouped, angles[left], phases[left], left)
            g = grouped.transpose(-1, -2).reshape_as(g)
        return g * (self.energy_root / torch.linalg.vector_norm(g))


class DifferentiableGate:
    """Differentiate the same finite PAPR quantile and OOB checks as ResourceGate."""

    def __init__(self, gate):
        self.gate = gate
        self.words = [tensor(words) for words in gate.rates.values()]
        self.limits = tensor(np.array([
            [reference["papr_db_quantiles_50_95_99"][-1] + gate.config["p99_papr_increase_db"],
             reference["oob_db"] + gate.config["oob_increase_db"]]
            for reference in gate.reference.values()
        ]))
        self.oob = tensor(gate.out_of_band)
        self.oversampling = gate.factor

    def __call__(self, g):
        margins = []
        for words, limits in zip(self.words, self.limits):
            samples = words @ g.T
            n = samples.shape[1]
            width = n * self.oversampling
            half = n // 2
            spectrum = torch.fft.fft(samples)
            if n % 2 == 0 and width != n:
                nyquist = spectrum[:, half:half + 1] * .5
                gap = spectrum.new_zeros((len(words), width - n - 1))
                spectrum = torch.cat((spectrum[:, :half], nyquist, gap, nyquist, spectrum[:, half + 1:]), dim=1)
            elif width != n:
                gap = spectrum.new_zeros((len(words), width - n))
                spectrum = torch.cat((spectrum[:, :half + 1], gap, spectrum[:, half + 1:]), dim=1)
            interpolation = torch.fft.ifft(spectrum) * self.oversampling
            power = interpolation.abs().square().reshape(len(words), self.gate.blocks, -1)
            papr = power.amax(-1) / power.mean(-1)
            papr_db = 10 * torch.log10(torch.quantile(papr, .99))
            spectral_energy = spectrum.abs().square()
            oob_db = 10 * torch.log10(spectral_energy[:, self.oob].sum() / spectral_energy.sum())
            # Scaling means a unit slack is a tenth of a dB.
            margins.append((torch.stack((papr_db, oob_db)) - limits) / .1)
        return torch.cat(margins)


class Profile:
    def __init__(self, chart, gate, left, covariance, supports, penalty):
        self.chart, self.gate = chart, gate
        self.left, self.covariance = tensor(left), tensor(covariance)
        self.supports, self.penalty = supports, penalty
        self.eye = torch.eye(left.shape[0], dtype=COMPLEX)

    def evaluate(self, coordinates, grad=False, constraint_gradient=False):
        v = tensor(coordinates).requires_grad_(grad)
        g = self.chart(v)
        h = self.left @ g
        # The envelope derivative fixes the exact row-constrained minimizer B.
        # This removes the derivative of B because its first variation vanishes
        # on the receiver's allowed support.
        b = tensor(fit_lmmse(h.detach().numpy(), self.covariance.numpy(), self.supports))
        error = b @ h - self.eye
        raw = (error.abs().square().sum() + (b @ self.covariance @ b.mH).trace().real) / len(h)
        slack = self.gate(g)
        merit = raw + self.penalty * torch.relu(slack).square().sum()
        result = {"objective": float(raw.detach()), "merit": float(merit.detach()),
                  "resource_slack_0p1dB": slack.detach().numpy().tolist()}
        if grad and len(coordinates):
            result["derivative"], = torch.autograd.grad(merit, v, retain_graph=constraint_gradient)
            result["derivative"] = result["derivative"].numpy()
            if constraint_gradient:
                result["mse_derivative"], = torch.autograd.grad(raw, v, retain_graph=True)
                result["mse_derivative"] = result["mse_derivative"].numpy()
                result["constraint_derivatives"] = np.array([
                    torch.autograd.grad(value, v, retain_graph=True)[0].numpy() for value in slack
                ])
        return result

    def gradient_check(self, v, seed):
        if not len(v):
            return None
        rng = np.random.default_rng(seed)
        direction = rng.normal(size=len(v))
        direction = direction / np.linalg.norm(direction)
        report = self.evaluate(v, grad=True, constraint_gradient=True)
        checks = []
        for step in (1e-4, 1e-5, 1e-6):
            plus = self.evaluate(v + step * direction)
            minus = self.evaluate(v - step * direction)
            estimated = (plus["objective"] - minus["objective"]) / (2 * step)
            computed = float(report["mse_derivative"] @ direction)
            checks.append({"step": step, "analytic": computed, "central": estimated,
                           "absolute_difference": abs(computed - estimated)})
        if min(row["absolute_difference"] for row in checks) > 1e-7:
            raise RuntimeError("LMMSE profile gradient failed a central-difference check")
        return checks

    def stationarity(self, value):
        info = self.evaluate(value, grad=True, constraint_gradient=True)
        derivative = info["mse_derivative"]
        slacks = np.array(info["resource_slack_0p1dB"])
        active = list(info["constraint_derivatives"][slacks >= -.02])
        low = np.flatnonzero(value - self.chart.lower <= 1e-7)
        up = np.flatnonzero(self.chart.upper - value <= 1e-7)
        for coordinate, orientation in [*((j, -1) for j in low), *((j, 1) for j in up)]:
            axis = np.zeros(len(value))
            axis[coordinate] = orientation
            active.append(axis)
        if active:
            basis = np.array(active).T
            multipliers, stationarity = nnls(basis, -derivative)
            complementarity = float(np.max(np.abs(multipliers[:np.count_nonzero(slacks >= -.02)]
                                                    * slacks[slacks >= -.02]), initial=0.0))
        else:
            stationarity, complementarity = np.linalg.norm(derivative), 0.0
        return {"raw_mse_gradient_l2": float(np.linalg.norm(derivative)),
                "approx_kkt_l2": float(stationarity),
                "approx_kkt_multiplier_slack_max": complementarity,
                "max_positive_resource_violation_db": float(np.maximum(0, slacks.max()) * .1)}


def screen_candidate(value, chart, gate):
    g = chart(tensor(value)).detach().numpy()
    checks = {split: gate.check(g, split) for split in gate.rates}
    return checks, all(result["passed"] for result in checks.values())


def fit(profile, gate, spec, rng):
    chart = profile.chart
    origin = chart.center
    origin_info = profile.evaluate(origin)
    original, passed = screen_candidate(origin, chart, gate)
    if not passed or not np.allclose(chart(tensor(origin)).numpy(), chart.g0.numpy(), atol=1e-13, rtol=1e-13):
        raise RuntimeError(f"{chart.family} chart does not include the feasible CP control")
    slack = np.asarray(origin_info["resource_slack_0p1dB"])
    direct = np.array([[result["constraint_residuals"][metric] for metric in ("p99_papr_db", "oob_db")]
                       for result in original.values()]).ravel()
    if not np.allclose(slack * .1, direct, atol=1e-9, rtol=0.0):
        raise RuntimeError("Differentiable check differs from the V2 resource gate at CP")
    if not len(origin):
        return origin, {"origin_objective": origin_info["objective"], "best_objective": origin_info["objective"],
                        "termination": "fixed analytic LMMSE", "resource_validation": original}
    starts = [origin, *(np.clip(origin + .03 * rng.normal(size=len(origin)), chart.lower, chart.upper)
                        for _ in range(spec["starts"] - 1))]
    gradient = profile.gradient_check(starts[-1], int(rng.integers(0, 2**32)))
    bounds = list(zip(chart.lower, chart.upper))
    selected, best = origin.copy(), origin_info["objective"]
    run_history, budgets = [], []
    for budget in spec["budgets"]:
        for start, initial in enumerate(starts):
            observations = []
            cache = None

            def measured(value):
                nonlocal cache
                if cache is None or not np.array_equal(cache[0], value):
                    cache = value.copy(), profile.evaluate(value, grad=True)
                return cache[1]

            def record(value):
                nonlocal selected, best
                info = measured(value)
                row = {key: val for key, val in info.items() if key != "derivative"}
                row["merit_gradient_l2"] = float(np.linalg.norm(info["derivative"]))
                gradient_mapping = value - np.clip(value - info["derivative"], chart.lower, chart.upper)
                row["box_projected_merit_gradient_linf"] = float(np.linalg.norm(gradient_mapping, ord=np.inf))
                observations.append(row)
                if max(info["resource_slack_0p1dB"]) <= 1e-9 and info["objective"] < best:
                    _, verified = screen_candidate(value, chart, gate)
                    if verified:
                        selected, best = value.copy(), info["objective"]

            def objective(value):
                info = measured(value)
                return info["merit"], info["derivative"]

            record(initial)
            # Check resource gradients beyond the gate origin without relying on PAPR differentiability.
            pending, _ = screen_candidate(initial, chart, gate)
            pending_direct = np.array([[result["constraint_residuals"][metric] for metric in ("p99_papr_db", "oob_db")]
                                       for result in pending.values()]).ravel()
            if not np.allclose(np.array(observations[-1]["resource_slack_0p1dB"]) * .1, pending_direct,
                               atol=1e-9, rtol=0.0):
                raise RuntimeError("Differentiable and V2 resource gate checks differ away from CP")
            result = minimize(objective, initial, method="L-BFGS-B", jac=True, bounds=bounds, callback=record,
                              options={"maxiter": budget, "maxcor": 15, "ftol": 1e-12, "gtol": 1e-8})
            # Penalized minimizers can lie just outside the exact gate. Test
            # deterministic dyadic backoff toward the known feasible CP point.
            for amount in (1., .995, .99, .98, .96, .9, .8, .6, .4, .2):
                candidate = origin + amount * (result.x - origin)
                info = profile.evaluate(candidate)
                if max(info["resource_slack_0p1dB"]) <= 1e-9 and info["objective"] < best:
                    _, verified = screen_candidate(candidate, chart, gate)
                    if verified:
                        selected, best = candidate.copy(), info["objective"]
            run_history.append({"budget": budget, "start": start, "iterations": result.nit,
                                "evaluations": result.nfev, "termination": result.message,
                                "converged": bool(result.success), "trace": observations})
        budgets.append({"max_iterations": budget, "best_feasible_objective": best})
    checks, passed = screen_candidate(selected, chart, gate)
    assert passed
    return selected, {"origin_objective": origin_info["objective"], "best_objective": best, "budgets": budgets,
                      "gradient_check": gradient, "stationarity": profile.stationarity(selected),
                      "resource_validation": checks, "runs": run_history}


def operator_metrics(h, a, g, b, variance, blocks, bins):
    transfer = b @ a @ h @ g
    same_symbol = np.equal.outer(np.repeat(np.arange(blocks), bins), np.repeat(np.arange(blocks), bins))
    diagonal = np.eye(len(transfer), dtype=bool)
    squared = np.abs(transfer)**2
    gram = lambda matrix: float(np.sum(np.abs(matrix.conj().T @ matrix)[~diagonal]**2))
    decomposition = {"desired_energy": float(squared[diagonal].mean()),
                     "diagonal_error": float(np.mean(np.abs(np.diag(transfer) - 1)**2)),
                     "ici": float(squared[same_symbol & ~diagonal].sum() / len(transfer)),
                     "isi": float(squared[~same_symbol].sum() / len(transfer)),
                     "noise": float(variance * np.linalg.norm(b @ a)**2 / len(transfer))}
    decomposition["total_mse"] = sum(decomposition[k] for k in ("diagonal_error", "ici", "isi", "noise"))
    return {"decomposition": decomposition, "tx_gram_off_diagonal": gram(g),
            "physical_gram_off_diagonal": gram(h @ g), "analyzed_gram_off_diagonal": gram(a @ h @ g)}


def write_evidence(output, name, x, noise, variance, g, a, b, h, left_est, structure, config, metadata):
    from audit.evidence import write_case

    y = x @ (h @ g).T + noise
    estimated = y @ a.T @ b.T
    return write_case(output / "cases" / f"{name}.npz", metadata,
                      H_true=h, left_est=left_est, G=g, A=a, B=b, Cn=np.float64(variance),
                      x=x, n=noise, y=y, x_hat=estimated, K_eff=b @ a @ h @ g,
                      symbol_index=np.repeat(np.arange(config["blocks"]), len(structure.active)),
                      frequency_index=np.tile(structure.active, config["blocks"]), time_index=np.arange(len(h)))


def run(protocol_path, output, worker):
    raw = protocol_path.read_bytes()
    spec = json.loads(raw)
    config_raw = Path(spec["reference_config"]).read_bytes()
    config_all = json.loads(config_raw)
    config, spec = config_all["c"], spec["optimization"]
    upstream = load_upstream()
    structure, g0 = grid(upstream, config)
    gate = ResourceGate(g0, structure, config["blocks"], config_all["resources"])
    derivative_gate = DifferentiableGate(gate)
    code = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    metadata = {"protocol": spec, "grid": config, "protocol_sha256": hashlib.sha256(raw).hexdigest(),
                "reference_config_sha256": hashlib.sha256(config_raw).hexdigest(),
                "source_files_sha256": {
                    str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in (Path(__file__), Path(__file__).with_name("optimization_confirmation.py"))
                },
                "upstream_commit": upstream.revision, "code_version": code + "+ntn_v3",
                "search": "exact receiver-profiled MSE; squared resource penalty; best exact-gate feasible control",
                "hardware": "CPU and complex128", "classification": "budget-limited local feasible references"}
    output.parent.mkdir(exist_ok=True, parents=True)
    results = []
    for kind, seed, snr_db, csi, cap in spec["cases"]:
        obs = frame(upstream, structure, config, kind, seed, worker)
        noise_variance, noise_covariance = case_noise(g0, obs.analysis, snr_db)
        supports = receiver_support(config["blocks"], structure.active, cap)
        words = qpsk(seed + 600000, spec["test_words"], g0.shape[1])
        raw_noise = proper_noise(seed + 700000, len(words), len(g0), noise_variance)
        design = qpsk(seed + 500000, max(spec["design_word_counts"]), g0.shape[1])
        h, a, left = obs._frame.link.channel_matrix(), obs.analysis, left_for(obs, csi)
        for number, family in enumerate(spec["families"]):
            chart = Chart(family, g0, structure, config["blocks"])
            profile = Profile(chart, derivative_gate, left, noise_covariance, supports, spec["penalty"])
            fitted, diagnostics = fit(profile, gate, spec, np.random.default_rng([seed, spec["search_seed"], number]))
            g = chart(tensor(fitted)).numpy()
            b = fit_lmmse(left @ g, noise_covariance, supports)
            metrics = hard_metrics((words @ (h @ g).T + raw_noise) @ a.T @ b.T, words)
            ser = {str(count): conditioned_ser(b @ left @ g, b @ noise_covariance @ b.conj().T, design[:count])
                   for count in spec["design_word_counts"]}
            case_id = f"optimization-{kind}-{seed}-{cap}-{csi}-{family}"
            row = {"case_id": case_id, "kind": kind, "channel_seed": seed, "snr_db": snr_db, "csi": csi,
                   "rx": cap, "rx_lookahead_blocks": support_latency(supports, structure.active),
                   "rx_nonzero_coefficient_budget": int(sum(map(len, supports))),
                   "family": family, "tx_real_chart_dimensions": len(fitted), "fitted_coordinates": fitted.tolist(),
                   "design_QPSK_conditional_SER": ser, "test_metrics": metrics,
                   **operator_metrics(h, a, g, b, noise_variance, config["blocks"], len(structure.active)),
                   **diagnostics}
            results.append(row)
            temporary = output.with_suffix(".tmp")
            temporary.write_text(json.dumps({**metadata, "results": results}, allow_nan=False) + "\n", encoding="utf-8")
            temporary.replace(output)
            print(f"{case_id}: {row['origin_objective']:.7f} -> {row['best_objective']:.7f}", flush=True)
            if family in ("T0", "T4", "T8", "X4"):
                write_evidence(
                    output.parent, case_id, words, raw_noise, noise_variance, g, a, b, h, obs.left_est, structure, config,
                    {"case_id": case_id, "generation_command": "python -m ntn_v3.optimization_continuous",
                     "code_version": metadata["code_version"], "config_sha256": metadata["protocol_sha256"],
                     "seeds": {"channel": seed, "words": seed + 600000, "noise": seed + 700000},
                     "csi": {"condition": csi, "channel": obs.metadata}, "original_metrics": metrics,
                     "resources": diagnostics["resource_validation"]},
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--output", type=Path, default=RESULTS / "continuous.json")
    parser.add_argument("--worker", type=Path, default=WORKER)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.protocol, args.output, args.worker)


if __name__ == "__main__":
    main()
