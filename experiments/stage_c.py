"""Compare nested transmit beam subspaces with a single selected receive antenna."""

import itertools
import json
from pathlib import Path

import numpy as np
import torch

from stage_b import channel_draw, linear_gain, qpsk_ser

DIMENSION = 4
TRAIN_SEED = 5101
TRAIN_COUNT = 2048
EVAL_SEEDS = (5201, 5202, 5203, 5204)
EVAL_COUNT = 1024
SNR_DB = (-4, 0)
MINIMUM_IMPROVEMENT = 0.002
MINIMUM_RETENTION = 0.50
TOLERANCE = 1e-10
TEMPERATURE = 0.25
TRAIN_STEPS = 200
LEARNING_RATE = 0.025
RESULTS = Path(__file__).resolve().parents[1] / "results"


def projected_selection(channels, basis):
    projected = channels @ basis
    row_power = np.sum(np.abs(projected) ** 2, axis=-1)
    selected_antenna = row_power.argmax(axis=1)
    samples = np.arange(len(channels))
    gain = row_power[samples, selected_antenna]
    return gain, selected_antenna, projected[samples, selected_antenna]


def nested_mean_gain(channels, basis):
    prefix_power = np.cumsum(np.abs(channels @ basis) ** 2, axis=-1)
    return prefix_power.max(axis=1).mean(axis=0)


def train_free_subspace(channels, initial_bases):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    training = torch.from_numpy(channels)

    def objective(basis):
        prefix_power = (training @ basis).abs().square().cumsum(dim=-1)[..., :-1]
        soft_max = TEMPERATURE * (
            torch.logsumexp(prefix_power / TEMPERATURE, dim=1) - np.log(DIMENSION)
        )
        return soft_max.mean()

    starts = []
    best_basis = None
    best_score = -np.inf
    for name, initial_basis in initial_bases.items():
        coordinates = torch.nn.Parameter(torch.from_numpy(initial_basis.copy()))
        optimizer = torch.optim.Adam([coordinates], lr=LEARNING_RATE)
        initial_score = objective(coordinates).item()
        start_best = initial_score
        start_basis = initial_basis.copy()
        for _ in range(TRAIN_STEPS):
            optimizer.zero_grad(set_to_none=True)
            basis = torch.linalg.qr(coordinates).Q
            loss = -objective(basis)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                basis = torch.linalg.qr(coordinates).Q
                score = objective(basis).item()
                if score > start_best:
                    start_best = score
                    start_basis = basis.numpy().copy()
        starts.append({"start": name, "initial_score": initial_score, "best_score": start_best})
        if start_best > best_score:
            best_score = start_best
            best_basis = start_basis
    return best_basis, {
        "objective": "Mean log-mean-exp of projected row gains over channels and K=1,2,3",
        "row_gain_temperature": TEMPERATURE,
        "optimizer": "Adam with complex128 QR projection on one CPU thread",
        "steps_per_start": TRAIN_STEPS,
        "learning_rate": LEARNING_RATE,
        "starts": starts,
        "selected_score": best_score,
    }


def make_bases(training):
    fixed = np.fft.fft(np.eye(DIMENSION), axis=0, norm="ortho")
    _, _, rows = projected_selection(training, np.eye(DIMENSION))
    beam_samples = rows.conj() / np.linalg.norm(rows, axis=1, keepdims=True)
    second_moment = beam_samples.T @ beam_samples.conj() / len(beam_samples)
    eigenvalues, eigenvectors = np.linalg.eigh(second_moment)
    pca = eigenvectors[:, ::-1]

    orders = tuple(itertools.permutations(range(DIMENSION)))
    best_order = max(orders, key=lambda order: nested_mean_gain(training, fixed[:, order])[:-1].mean())
    learned_dft = fixed[:, best_order]
    free, free_training = train_free_subspace(training, {"pca": pca, "learned_dft": learned_dft})
    return {
        "fixed_dft": (fixed, {"column_order": list(range(DIMENSION))}),
        "pca": (pca, {
            "objective": "Uncentered complex PCA of unit-norm matched beams for the strongest antenna",
            "eigenvalues": eigenvalues[::-1].tolist(),
        }),
        "learned_dft": (learned_dft, {
            "objective": "Mean of maximum projected row gain over training channels and K=1,2,3",
            "orders_searched": len(orders),
            "column_order": list(best_order),
        }),
        "free": (free, free_training),
    }


def read_e4():
    with (RESULTS / "stage-e4.json").open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    for key, expected in {
        "stage": "E4",
        "family": "iid",
        "seeds": list(EVAL_SEEDS),
        "channels_per_seed": EVAL_COUNT,
        "snr_db": list(SNR_DB),
    }.items():
        if metadata.get(key) != expected:
            raise ValueError(f"E4 metadata {key} expected {expected!r}, got {metadata.get(key)!r}")
    gains = np.load(RESULTS / "stage-e4-gains.npy", allow_pickle=False)
    if gains.shape != (len(EVAL_SEEDS), EVAL_COUNT) or gains.dtype != np.float64:
        raise ValueError(f"Invalid E4 gain array shape or dtype: {gains.shape}, {gains.dtype}")
    if not np.all(np.isfinite(gains)) or np.any(gains < 0):
        raise ValueError("E4 gains must be finite and nonnegative")
    return metadata["passed"] is True, gains


def gain_and_checks(channels, basis, e4_gain, previous_gain):
    gain, antennas, projected = projected_selection(channels, basis)
    row_norm = np.sqrt(gain)
    coordinates = projected.conj() / np.where(row_norm > 0, row_norm, 1.0)[:, None]
    coordinates[row_norm == 0, 0] = 1.0
    beams = coordinates @ basis.T
    recovered_coordinates = beams @ basis.conj()
    full_projection = recovered_coordinates @ basis.T
    selected_rows = channels[np.arange(len(channels)), antennas]
    beam_gain = np.abs(np.einsum("nt,nt->n", selected_rows, beams)) ** 2

    dimension = basis.shape[1]
    rank = int(np.linalg.matrix_rank(basis))
    errors = {
        "orthonormality_error": float(np.max(np.abs(basis.conj().T @ basis - np.eye(dimension)))),
        "unit_beam_error": float(np.max(np.abs(np.linalg.norm(beams, axis=1) - 1))),
        "beam_subspace_error": float(np.max(np.linalg.norm(beams - full_projection, axis=1))),
        "beam_gain_error": float(np.max(np.abs(beam_gain - gain))),
        "nesting_gain_violation": float(max(0, np.max(previous_gain - gain))),
        "e4_upper_bound_violation": float(max(0, np.max(gain - e4_gain))),
    }
    if dimension == DIMENSION:
        errors["full_dimension_e4_gain_error"] = float(np.max(np.abs(gain - e4_gain)))
    passed = rank == dimension and all(error <= TOLERANCE for error in errors.values())
    return gain, {"passed": passed, "rank": rank, **errors}


def main():
    e4_passed, reference = read_e4()
    training = channel_draw(TRAIN_SEED, "iid", TRAIN_COUNT)
    bases = make_bases(training)
    cases = []
    channel_checks = []
    gate_rows = {(method, dimension): [] for method in bases for dimension in (1, 2)}
    for seed, e4_gain in zip(EVAL_SEEDS, reference, strict=True):
        channels = channel_draw(seed, "iid", EVAL_COUNT)
        baseline_gain, _, _, _ = linear_gain(channels)
        gains = {}
        for method, (basis, _) in bases.items():
            previous_gain = np.zeros(EVAL_COUNT)
            for dimension in range(1, DIMENSION + 1):
                gain, checks = gain_and_checks(channels, basis[:, :dimension], e4_gain, previous_gain)
                gains[method, dimension] = gain
                channel_checks.append({"seed": seed, "method": method, "k": dimension, **checks})
                previous_gain = gain
        for snr in SNR_DB:
            baseline_ser = qpsk_ser(baseline_gain, snr)
            e4_ser = qpsk_ser(e4_gain, snr)
            denominator = float((baseline_ser - e4_ser).mean())
            eligible = denominator >= MINIMUM_IMPROVEMENT
            case = {
                "seed": seed,
                "snr_db": snr,
                "baseline_ser": float(baseline_ser.mean()),
                "e4_ser": float(e4_ser.mean()),
                "baseline_to_e4_improvement": denominator,
                "denominator_margin": denominator - MINIMUM_IMPROVEMENT,
                "denominator_passed": eligible,
                "subspaces": [],
            }
            for (method, dimension), gain in gains.items():
                ser = qpsk_ser(gain, snr)
                improvement = float((baseline_ser - ser).mean())
                retention = improvement / denominator if denominator > 0 else None
                margin = retention - MINIMUM_RETENTION if retention is not None else None
                case["subspaces"].append({
                    "method": method,
                    "k": dimension,
                    "mean_ser": float(ser.mean()),
                    "improvement_vs_baseline": improvement,
                    "retention": retention,
                    "retention_margin": margin,
                })
                if dimension <= 2:
                    gate_rows[method, dimension].append({
                        "seed": seed,
                        "snr_db": snr,
                        "passed": eligible and margin >= 0,
                        "denominator_margin": case["denominator_margin"],
                        "retention_margin": margin,
                    })
            cases.append(case)

    candidates = []
    for (method, dimension), rows in gate_rows.items():
        candidates.append({
            "method": method,
            "k": dimension,
            "passed": all(row["passed"] for row in rows),
            "failures": [row for row in rows if not row["passed"]],
        })
    technical_checks_passed = e4_passed and all(row["passed"] for row in channel_checks)
    research_gate_passed = any(candidate["passed"] for candidate in candidates)
    report = {
        "stage": "C",
        "passed": technical_checks_passed and research_gate_passed,
        "family": "iid",
        "channel_shape": [DIMENSION, DIMENSION],
        "modulation": "QPSK",
        "receive_chains": 1,
        "baseline": "Stage B sequential DFT beam and receive antenna selection",
        "training_seed": TRAIN_SEED,
        "training_channels": TRAIN_COUNT,
        "evaluation_seeds": list(EVAL_SEEDS),
        "evaluation_channels_per_seed": EVAL_COUNT,
        "snr_db": list(SNR_DB),
        "e4_passed": e4_passed,
        "technical_checks_passed": technical_checks_passed,
        "technical_tolerance": TOLERANCE,
        "training": {
            method: {
                **metadata,
                "mean_maximum_projected_gain_by_k": nested_mean_gain(training, basis).tolist(),
                "basis_real": basis.real.tolist(),
                "basis_imag": basis.imag.tolist(),
            }
            for method, (basis, metadata) in bases.items()
        },
        "cases": cases,
        "channel_checks": channel_checks,
        "research_gate": {
            "passed": research_gate_passed,
            "maximum_k": 2,
            "minimum_baseline_to_e4_improvement": MINIMUM_IMPROVEMENT,
            "minimum_retention": MINIMUM_RETENTION,
            "candidates": candidates,
        },
    }
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (RESULTS / "stage-c.json").write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
