"""Cross-check Stage B gain selection and conditional QPSK SER."""

import json
import math

import numpy as np

from stage_b import channel_draw, linear_gain, qpsk_ser


CHANNEL_SEEDS = (71501, 71502)
CHANNELS_PER_SEED = 128
GAIN_ATOL = 1e-10
FORMULA_RTOL = 5e-13
SIMULATION_SEED = 71503
SYMBOL_COUNT = 500_000
MISS_PROBABILITY = 1e-8
SER_CASES = (
    (0.0, 0),
    (0.25, 0),
    (1.0, 0),
    (4.0, 0),
    (0.25, 8),
    (1.0, 8),
    (0.04, 16),
    (0.25, 16),
    (1.0, 16),
)
GAIN_LABELS = ("sequential", "joint", "alternating", "full_receive")


def scalar_beam(antenna: int, beam: int) -> complex:
    # The four normalized DFT columns use exactly representable quarter turns.
    return (1, -1j, -1, 1j)[(antenna * beam) % 4] / 2


def scalar_gains(channel: np.ndarray) -> tuple[float, float, float, float]:
    receive_count = len(channel)
    beam_indices = range(4)
    receive_indices = range(receive_count)
    responses = [
        [sum(complex(row[a]) * scalar_beam(a, b) for a in beam_indices) for b in beam_indices]
        for row in channel
    ]
    powers = [[abs(response) ** 2 for response in row] for row in responses]

    totals = [sum(powers[r][b] for r in receive_indices) for b in beam_indices]
    sequential_beam = max(beam_indices, key=totals.__getitem__)
    sequential = max(powers[r][sequential_beam] for r in receive_indices)
    joint = max(powers[r][b] for r in receive_indices for b in beam_indices)

    receive = 0
    visited = set()
    while receive not in visited:
        visited.add(receive)
        beam = max(beam_indices, key=powers[receive].__getitem__)
        next_receive = max(receive_indices, key=lambda r: powers[r][beam])
        if next_receive == receive:
            alternating = powers[receive][beam]
            break
        receive = next_receive
    else:
        raise RuntimeError("Scalar alternating selection revisited a receive antenna")

    full_gains = []
    for b in beam_indices:
        norm = math.sqrt(totals[b])
        combined = sum(
            (responses[r][b] / (norm or 1)).conjugate() * responses[r][b]
            for r in receive_indices
        )
        full_gains.append(abs(combined) ** 2)
    return sequential, joint, alternating, max(full_gains)


def physical_channel(beam_rows: list[list[int]]) -> list[list[complex]]:
    return [
        [sum(row[b] * scalar_beam(a, b).conjugate() for b in range(4)) for a in range(4)]
        for row in beam_rows
    ]


def finite_or_none(value: float) -> float | None:
    return value if math.isfinite(value) else None


def check_gains() -> list[dict]:
    fixtures = [
        ("zero", [[0, 0, 0, 0]] * 4, (0, 0, 0, 0)),
        ("local_optimum", [[3, 0, 0, 0], [0, 4, 0, 0], [3, 0, 0, 0], [0, 0, 0, 0]], (9, 16, 9, 18)),
        ("multi_step", [[1, 2, 0, 0], [0, 3, 5, 0], [0, 0, 4, 0], [0, 0, 0, 1]], (25, 25, 25, 41)),
        ("total_tie", [[3, 0, 0, 0], [4, 0, 0, 0], [0, 5, 0, 0], [0, 0, 0, 0]], (16, 25, 16, 25)),
        ("transmit_tie", [[2, 2, 0, 0], [3, 0, 0, 0], [0, 5, 0, 0], [0, 0, 0, 0]], (25, 25, 9, 29)),
        ("receive_tie", [[1, 0, 0, 0], [3, 0, 0, 0], [3, 5, 0, 0], [0, 0, 0, 0]], (25, 25, 9, 25)),
    ]
    batches = [(name, np.array([physical_channel(rows)]), expected) for name, rows, expected in fixtures]
    batches.extend(
        (f"{family}/{seed}", channel_draw(seed, family, CHANNELS_PER_SEED), None)
        for family in ("iid", "tx_correlated")
        for seed in CHANNEL_SEEDS
    )

    results = []
    for name, channels, expected in batches:
        scalar = np.array([scalar_gains(channel) for channel in channels])
        sequential, joint, alternating, control_error = linear_gain(channels)
        # Stage B exposes the full-receive control error, while gain arrays are public.
        stage_gains = np.column_stack((sequential, joint, alternating))
        errors = np.max(np.abs(stage_gains - scalar[:, :3]), axis=0)
        row = {
            "case": name,
            "channels": len(channels),
            "max_gain_error": dict(zip(GAIN_LABELS[:3], (finite_or_none(float(e)) for e in errors))),
            "stage_full_receive_control_error": finite_or_none(control_error),
        }
        passed = bool(np.all(errors <= GAIN_ATOL) and abs(control_error) <= GAIN_ATOL)
        if expected is not None:
            fixture_error = float(np.max(np.abs(scalar[0] - expected)))
            row["scalar_fixture_error"] = finite_or_none(fixture_error)
            passed = passed and fixture_error <= GAIN_ATOL
        row["passed"] = passed
        results.append(row)
    return results


def check_ser() -> list[dict]:
    streams = np.random.SeedSequence(SIMULATION_SEED).spawn(len(SER_CASES))
    results = []
    for (gain, snr_db), seed in zip(SER_CASES, streams):
        rng = np.random.default_rng(seed)
        noise_power = 10 ** (-snr_db / 10)
        effective_snr = gain / noise_power
        q = 0.5 * math.erfc(math.sqrt(effective_snr / 2))
        theoretical = q + (1 - q) * q
        stage = float(qpsk_ser(np.array([gain]), snr_db)[0])

        signs = 2 * rng.integers(0, 2, size=(2, SYMBOL_COUNT)) - 1
        symbols = (signs[0] + 1j * signs[1]) / math.sqrt(2)
        noise = math.sqrt(noise_power / 2) * (
            rng.standard_normal(SYMBOL_COUNT) + 1j * rng.standard_normal(SYMBOL_COUNT)
        )
        response = math.sqrt(gain) * complex(math.cos(0.713), math.sin(0.713))
        received = response.conjugate() * (response * symbols + noise)
        error_count = int(np.count_nonzero(
            ((received.real >= 0) != (signs[0] > 0))
            | ((received.imag >= 0) != (signs[1] > 0))
        ))
        simulated = error_count / SYMBOL_COUNT

        # Two-sided Bernstein bound, with a union bound across all SER cases.
        log_tail = math.log(2 * len(SER_CASES) / MISS_PROBABILITY)
        variance = theoretical * (1 - theoretical)
        tolerance = math.sqrt(2 * variance * log_tail / SYMBOL_COUNT) + 2 * log_tail / (3 * SYMBOL_COUNT)
        relative_error = abs(stage - theoretical) / theoretical
        simulation_error = abs(simulated - theoretical)
        results.append({
            "gain": gain,
            "snr_db": snr_db,
            "stage_ser": finite_or_none(stage),
            "theoretical_ser": theoretical,
            "simulated_ser": simulated,
            "symbol_errors": error_count,
            "formula_relative_error": finite_or_none(relative_error),
            "simulation_absolute_error": simulation_error,
            "simulation_tolerance": tolerance,
            "passed": relative_error <= FORMULA_RTOL and simulation_error <= tolerance,
        })
    return results


def main() -> None:
    gains = check_gains()
    ser = check_ser()
    passed = all(row["passed"] for row in gains + ser)
    print(json.dumps({
        "passed": passed,
        "gain_absolute_tolerance": GAIN_ATOL,
        "formula_relative_tolerance": FORMULA_RTOL,
        "simulation_familywise_miss_probability": MISS_PROBABILITY,
        "simulation_seed": SIMULATION_SEED,
        "symbols_per_case": SYMBOL_COUNT,
        "gain_checks": gains,
        "ser_checks": ser,
    }, indent=2, allow_nan=False))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
