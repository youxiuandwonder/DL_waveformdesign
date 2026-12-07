"""Check the full complex transmit beam optimum with one receive antenna."""

import json
from pathlib import Path

import numpy as np

from stage_b import channel_draw, qpsk_ser

FAMILY = "iid"
SEEDS = (5201, 5202, 5203, 5204)
CHANNEL_COUNT = 1024
SNR_DB = (-4, 0)
TOLERANCE = 1e-10
MULTISTART_SEED = 6401
MULTISTART_COUNT = 8
POWER_STEPS = 2
GAINS_PATH = Path("results/stage-e4-gains.npy")


def branch_gains(channels: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """Check the Cauchy bound for each row, including every multistart beam."""
    row_energy = np.sum(np.abs(channels) ** 2, axis=-1)
    row_norm = np.sqrt(row_energy)
    candidate = channels.conj() / np.where(row_norm == 0, 1, row_norm)[..., None]
    candidate[row_norm == 0, 0] = 1
    candidate_gain = np.abs(np.einsum("nrt,nrt->nr", channels, candidate)) ** 2

    # For a fixed receive antenna, apply the rank-one operator h^H h to each
    # independently drawn beam and project the result onto the unit sphere.
    shape = (*channels.shape[:2], MULTISTART_COUNT, channels.shape[-1])
    beams = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    beams /= np.linalg.norm(beams, axis=-1, keepdims=True)
    for _ in range(POWER_STEPS):
        response = np.einsum("nrt,nrst->nrs", channels, beams)
        update = channels.conj()[:, :, None, :] * response[..., None]
        norm = np.linalg.norm(update, axis=-1, keepdims=True)
        beams = np.where(norm == 0, beams, update / np.where(norm == 0, 1, norm))
    multistart_gain = np.abs(np.einsum("nrt,nrst->nrs", channels, beams)) ** 2

    errors = {
        "candidate_gain_max_abs_error": float(np.max(np.abs(candidate_gain - row_energy))),
        "candidate_unit_norm_max_abs_error": float(np.max(
            np.abs(np.linalg.norm(candidate, axis=-1) - 1)
        )),
        "multistart_gain_max_abs_error": float(np.max(
            np.abs(multistart_gain - row_energy[..., None])
        )),
        "multistart_unit_norm_max_abs_error": float(np.max(
            np.abs(np.linalg.norm(beams, axis=-1) - 1)
        )),
    }
    return row_energy, errors


def special_cases(rng: np.random.Generator) -> list[dict]:
    cases = (
        ("zero", np.zeros((4, 4)), (0, 0, 0, 0)),
        ("diagonal", np.diag([1, 3j, -2, 0]), (1, 9, 4, 0)),
        ("tied_orthogonal_rows", np.eye(4), (1, 1, 1, 1)),
        ("complex_rank_one", np.outer([1, 2j, 0, -3], [1, 1j, 0, 0]), (2, 8, 0, 18)),
    )
    results = []
    for name, matrix, expected in cases:
        energies, errors = branch_gains(matrix[None, ...], rng)
        errors["known_row_gain_max_abs_error"] = float(np.max(np.abs(energies[0] - expected)))
        results.append({"case": name, "expected_max_gain": max(expected), **errors})
    return results


def mean_ser(gains: np.ndarray) -> list[dict]:
    return [
        {"snr_db": snr, "mean_qpsk_ser": float(qpsk_ser(gains, snr).mean())}
        for snr in SNR_DB
    ]


def main() -> None:
    rng = np.random.default_rng(MULTISTART_SEED)
    controls = special_cases(rng)
    gains = []
    cases = []
    for seed in SEEDS:
        channels = channel_draw(seed, FAMILY, CHANNEL_COUNT)
        energies, errors = branch_gains(channels, rng)
        maximum = energies.max(axis=1)
        gains.append(maximum)
        cases.append({"seed": seed, "mean_gain": float(maximum.mean()),
                      "ser": mean_ser(maximum), **errors})
    gains = np.stack(gains)
    passed = all(
        np.isfinite(error) and error <= TOLERANCE
        for case in (*controls, *cases)
        for name, error in case.items()
        if name.endswith("_error")
    )
    if passed:
        np.save(GAINS_PATH, gains, allow_pickle=False)
    print(json.dumps({
        "stage": "E4",
        "passed": passed,
        "family": FAMILY,
        "seeds": SEEDS,
        "channels_per_seed": CHANNEL_COUNT,
        "n_tx": 4,
        "n_rx": 4,
        "rx_chains": 1,
        "tx_beam_norm": 1.0,
        "modulation": "QPSK",
        "snr_db": SNR_DB,
        "ser_method": "stage_b.qpsk_ser averaged over the held-out channels",
        "ser": mean_ser(gains),
        "tolerance": TOLERANCE,
        "multistart_seed": MULTISTART_SEED,
        "multistart_count_per_branch": MULTISTART_COUNT,
        "power_steps": POWER_STEPS,
        "gains_path": str(GAINS_PATH) if passed else None,
        "gains_shape": gains.shape,
        "special_cases": controls,
        "cases": cases,
    }, indent=2, allow_nan=False))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
