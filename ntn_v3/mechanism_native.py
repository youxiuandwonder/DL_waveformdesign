"""Replicate native T5 joint selection and audit right-unitary mechanisms."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from scipy.optimize import minimize

from ntn.link import load_upstream
from ntn_v2.baselines import fit_lmmse, receiver_support
from ntn_v2.metrics import ResourceGate, conditioned_ser, hard_metrics, proper_noise, qpsk
from ntn_v2.run_search import case_noise, fit_candidates, frame, grid
from .mechanism_boundary import geometry
from .optimization_confirmation import WORKER, closed_bank, paired_statistics
from .optimization_continuous import Chart, DifferentiableGate, tensor, write_evidence

CONFIG = Path("configs/ntn_v3/mechanism_native.json")
OUTPUT = Path("results/ntn_v3/mechanism_native")


def fit_continuous(family, g0, structure, config, resource_gradient, left, covariance, supports, words, seed):
    chart = Chart(family, g0, structure, config["blocks"])
    words_torch = tensor(words)
    left, covariance = tensor(left), tensor(covariance)
    grouped = {}
    for row, support in enumerate(supports):
        grouped.setdefault(tuple(support), []).append(row)
    groups = [(np.array(cols), np.array(rows)) for cols, rows in grouped.items()]
    gate = resource_gradient.gate

    def evaluate(coordinates, want_grad):
        v = tensor(coordinates).requires_grad_(want_grad)
        g = chart(v)
        h = left @ g
        q = covariance + h @ h.mH
        b = h.new_zeros((h.shape[1], h.shape[0]))
        for columns, rows in groups:
            sub = q[columns[:, None], columns]
            rhs = h[columns[:, None], rows]
            b[rows[:, None], columns] = torch.linalg.solve(sub, rhs).mH
        y = words_torch @ (b @ h).T
        dev = torch.sqrt((b @ covariance @ b.mH).diagonal().real / 2)
        re = torch.special.ndtr(y.real * words_torch.real.sign() / dev)
        im = torch.special.ndtr(y.imag * words_torch.imag.sign() / dev)
        conditional = (1 - re * im).mean()
        slacks = resource_gradient(g)
        loss = conditional + 2 * slacks.relu().square().sum()
        if want_grad:
            derivative, = torch.autograd.grad(loss, v)
            return loss.item(), derivative.numpy()
        return conditional.item(), slacks.detach().numpy(), g.detach().numpy(), b.detach().numpy()

    def q_value(result):
        return result[0] if max(result[1]) <= 0 else np.inf

    rng = np.random.default_rng(seed)
    initial = [chart.center, np.clip(chart.center + rng.normal(size=len(chart.center))*.10, chart.lower, chart.upper)]
    best = evaluate(chart.center, False)
    traces = []
    for start in initial:
        trace = []

        def record(coordinates):
            nonlocal best
            result = evaluate(coordinates, False)
            trace.append({"conditional_ser": result[0], "resource_slacks": result[1].tolist()})
            if q_value(result) < q_value(best):
                if all(gate.check(result[2], split)["passed"] for split in gate.rates):
                    best = result

        record(start)
        solved = minimize(evaluate, start, args=(True,), method="L-BFGS-B", jac=True, callback=record,
                          bounds=list(zip(chart.lower, chart.upper)),
                          options={"maxiter": config["continuous_iterations"], "maxls": 40, "gtol": 1e-8})
        for scale in (1., .99, .96, .9, .8, .6, .4, .2):
            record(solved.x * scale)
        traces.append({"iterations": solved.nit, "status": solved.message, "trace": trace})
    return best[0], best[2], best[3], traces


def controls(kind, g0, left, covariance, words, support, gate, seed):
    v = np.linalg.svd(left @ g0, full_matrices=True)[2].conj().T
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=v.shape) + 1j*rng.normal(size=v.shape))
    unitary = {"svd": v, "random_haar": q * np.exp(1j*np.angle(r.diagonal()))}[kind]
    g = g0 @ unitary
    accepted = all(gate.check(g, split)["passed"] for split in gate.rates)
    b = fit_lmmse(left @ g, covariance, support)
    return g, b, accepted, conditioned_ser(b @ left @ g, b @ covariance @ b.conj().T, words)


def analyze_history():
    cases = []
    for filename in ("c-scan.json", "c-repeat-small.json", "c-repeat-wide.json"):
        path = Path("results/ntn_v2") / filename
        payload = json.loads(path.read_text(encoding="utf-8"))
        for cell in payload["summaries"]:
            if cell["scenario"] == "CH6" and cell["snr_db"] == 10.0 and cell["receiver"] in ("R0", "R4", "R5"):
                rows = cell["families"]["T6"]
                cases.append({"source": filename, "rx": cell["receiver"], "csi": cell["csi"], "gains": rows,
                              "note": "historical distinct analysis and not the confirmatory test"})
    return cases


def run(cfg, output, worker, contract_hash):
    reference_raw = Path(cfg["grid"]).read_bytes()
    reference = json.loads(reference_raw)
    grid_cfg, resource_cfg = reference["c"], reference["resources"]
    upstream = load_upstream()
    s, g0 = grid(upstream, grid_cfg)
    bank, checks, closure = closed_bank(g0, s, grid_cfg, resource_cfg)
    gate = ResourceGate(g0, s, grid_cfg["blocks"], {
        **resource_cfg, "validation_seed": cfg["resource_seed"], "qpsk_frames": cfg["resource_words"],
    })
    bank = tuple(member for member in bank if gate.check(member.matrix, "validation")["passed"])
    differentiable = DifferentiableGate(gate)
    cp = next(member.id for member in bank if member.family == "T0")
    families = {family: [m.id for m in bank if m.family == family] for family in ("T4", "T5", "T6")}
    supports = {cap: receiver_support(grid_cfg["blocks"], s.active, cap) for cap in cfg["caps"]}
    code = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() + "+ntn_v3"
    dev = range(cfg["development_start"], cfg["development_start"] + cfg["development_draws"])
    test = range(cfg["confirmation_start"], cfg["confirmation_start"] + cfg["confirmation_draws"])
    scores = {(cap, csi): [] for cap in cfg["caps"] for csi in ("oracle", "pilot")}
    snr = cfg["snr_db"]
    for seed in dev:
        record = frame(upstream, s, grid_cfg, cfg["scenario"], seed, worker)
        _, covariance = case_noise(g0, record.analysis, snr)
        words = qpsk(seed+100000, cfg["development_words"], g0.shape[1])
        for cap, csi in scores:
            left = record.left_true if csi == "oracle" else record.left_est
            fits = fit_candidates(bank, left, covariance, supports[cap], words)
            scores[cap, csi].append({identifier: pair[0] for identifier, pair in fits.items()})
    fixed = {}
    for cell, samples in scores.items():
        ranked = {key: float(np.mean([row[key] for row in samples])) for key in samples[0]}
        fixed[cell] = {family: min(ids, key=ranked.__getitem__) for family, ids in families.items()}
        fixed[cell]["global"] = min(ranked, key=ranked.__getitem__)
        fixed[cell]["unitary"] = min([cp, *families["T4"], *families["T5"]], key=ranked.__getitem__)
    print("Native development complete", len(bank), flush=True)
    lookup = {member.id: member.matrix for member in bank}
    results, interesting = [], {}
    for ordinal, seed in enumerate(test):
        record = frame(upstream, s, grid_cfg, cfg["scenario"], seed, worker)
        h, a = record._frame.link.channel_matrix(), record.analysis
        variance, covariance = case_noise(g0, a, snr)
        assess = qpsk(seed+200000, cfg["test_words"], g0.shape[1])
        noise = proper_noise(seed+300000, len(assess), len(g0), variance)
        design = qpsk(seed+400000, cfg["design_words"], g0.shape[1])
        left_true = record.left_true
        for csi, left in (("oracle", left_true), ("pilot", record.left_est)):
            first = fit_candidates(bank, left, covariance, supports["R0"], design)
            for cap, support in supports.items():
                book = first if cap == "R0" else fit_candidates(bank, left, covariance, support, design)
                selection = {"cp": cp, "fixed_global": fixed[cap, csi]["global"],
                             "fixed_unitary": fixed[cap, csi]["unitary"]}
                for family, ids in families.items():
                    selection[f"{family}_fixed"] = fixed[cap, csi][family]
                    selection[f"{family}_joint"] = min(ids, key=lambda i: book[i][0])
                    selection[f"{family}_sequential"] = min(ids, key=lambda i: first[i][0])
                operators = {label: (lookup[i], book[i][1], {"id": i, "design_ser": book[i][0]})
                             for label, i in selection.items()}
                if csi == "oracle":
                    for kind in ("svd", "random_haar"):
                        g, b, valid, ser = controls(kind, g0, left, covariance, design, support, gate, seed+500000)
                        operators[kind] = g, b, {"passed_resource": valid, "design_ser": ser, "fair_ser_fallback_CP": not valid}
                    if ordinal < cfg["continuous_draws"] and cap in ("R4", "R5"):
                        continuous_cfg = {**grid_cfg, **cfg}
                        fit_words = design[:cfg["continuous_words"]]
                        for family in ("T4", "T5"):
                            ser, g, b, trace = fit_continuous(
                                family, g0, s, continuous_cfg, differentiable, left, covariance,
                                support, fit_words, seed+600000)
                            operators[f"{family}_continuous"] = g, b, {"design_ser": ser, "trace": trace}
                metrics = {}
                for label, (g, b, info) in operators.items():
                    y = assess @ (h @ g).T + noise
                    measured = hard_metrics(y @ a.T @ b.T, assess)
                    metrics[label] = {**measured, **info,
                                      "geometry": geometry(left_true @ g, b, covariance)}
                    if info.get("fair_ser_fallback_CP"):
                        metrics[label]["fair_SER"] = metrics["cp"]["ser"]
                    else:
                        metrics[label]["fair_SER"] = measured["ser"]
                deltas = {f"{family}_{baseline}": metrics[baseline_label]["ser"] - metrics[f"{family}_joint"]["ser"]
                          for family in families for baseline, baseline_label in (
                              ("minus_sequential", f"{family}_sequential"), ("minus_cp", "cp"),
                              ("minus_same_fixed", f"{family}_fixed"), ("minus_global_fixed", "fixed_global"))}
                row = {"seed": seed, "cap": cap, "csi": csi, "metrics": metrics, "contrasts": deltas}
                results.append(row)
                if csi == "oracle" and cap == "R4":
                    delta = deltas["T5_minus_sequential"]
                    for key, better in (("max", lambda x, y: x>y), ("min", lambda x, y: x<y)):
                        if key not in interesting or better(delta, interesting[key][0]):
                            interesting[key] = delta, row, record, operators, assess[:256], noise[:256], variance
        print("Native", seed, "complete", flush=True)
    bootstrap_rng = np.random.default_rng(cfg["bootstrap_seed"])
    indices = bootstrap_rng.integers(0, len(test), (cfg["bootstrap_draws"], len(test)))
    statistics = []
    for csi in ("oracle", "pilot"):
        for cap in supports:
            rows = [row for row in results if row["cap"] == cap and row["csi"] == csi]
            estimates = {}
            for comparison in rows[0]["contrasts"]:
                estimate = paired_statistics([row["contrasts"][comparison] for row in rows],
                                             indices, .05, 1, cfg["minimum_effect_ser"])
                estimate["confirmatory"] = csi == "oracle" and cap == "R4" and comparison == "T5_minus_sequential"
                estimates[comparison] = estimate
            statistics.append({"csi": csi, "cap": cap, "estimates": estimates})
    output.mkdir(parents=True, exist_ok=True)
    report = {"config": cfg, "config_sha256": contract_hash,
              "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "c_grid_sha256": hashlib.sha256(reference_raw).hexdigest(), "git": code, "upstream": upstream.revision,
              "closure": closure, "bank": list(lookup),
              "historical_T6": analyze_history(), "stats": statistics, "results": results}
    (output / "results.json").write_text(json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    for label, (_, row, record, operators, x, n, variance) in interesting.items():
        h, a = record._frame.link.channel_matrix(), record.analysis
        for method in ("T5_joint", "T5_sequential", "cp", "fixed_global"):
            name = f"mechanism-native-R4-oracle-{label}-{method}"
            g, b, info = operators[method]
            measured = hard_metrics(((x @ (h @ g).T + n) @ a.T) @ b.T, x)
            write_evidence(output, name, x, n, variance, g, a, b, h, record.left_est, s, grid_cfg, {
                "case_id": name, "generation_command": "python -m ntn_v3.mechanism_native",
                "config_sha256": contract_hash, "code_version": code, "seeds": {"channel": row["seed"]},
                "csi": {"condition": "oracle", "channel": record.metadata}, "original_metrics": measured,
                "resources": checks[info["id"]],
            })
    print("Primary", statistics[1]["estimates"]["T5_minus_sequential"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--worker", type=Path, default=WORKER)
    args = parser.parse_args()
    config = args.config.read_bytes()
    torch.set_num_threads(1)
    run(json.loads(config), args.output, args.worker, hashlib.sha256(config).hexdigest())


if __name__ == "__main__":
    main()
