"""Compare learned inference and direct K=2 optimization under the same Stage F budget."""

from functools import partial
import hashlib
import json

from .stage_f import (
    ANGLE_BITS, BLOCK_LENGTHS, CHANNEL_COUNT, CHECKPOINT, E, FAMILIES, FEEDBACK_BITS_PER_SYMBOL,
    NOISE_SEED_OFFSET, PHASE_BITS, PILOT_SYMBOLS, RESULTS, SEEDS, SNR_DB, SPECTRA,
    benchmark, dft_basis, draw_channels, e_selection, estimated_phase_detection,
    observe_channels, paired_statistics, quantize_coefficients, selected_response,
)
import numpy as np
import torch

from .stage_e import load_model, predict_numpy, projected_teacher


TEACHER = "analytical_k2_quantized"


def teacher_selection(observed, snr_db, basis):
    _, candidates, receive = projected_teacher(observed @ basis)
    coefficients = candidates[np.arange(len(receive)), receive]
    return quantize_coefficients(coefficients) @ basis.T, receive, coefficients


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = load_model(CHECKPOINT)
    basis = dft_basis()[:, :2]
    methods = {
        E: partial(e_selection, predict=partial(predict_numpy, model), basis=basis),
        TEACHER: partial(teacher_selection, basis=basis),
    }
    channel_sets = []
    for family in FAMILIES:
        for seed in SEEDS:
            true = draw_channels(seed, family, CHANNEL_COUNT)
            noise_seed = np.random.SeedSequence([seed + NOISE_SEED_OFFSET, tuple(SPECTRA).index(family)])
            channel_sets.append((family, seed, true, observe_channels(true, noise_seed)))

    timings = benchmark(methods, channel_sets)
    cases = []
    feedback_symbols = (ANGLE_BITS + PHASE_BITS + FEEDBACK_BITS_PER_SYMBOL - 1) // FEEDBACK_BITS_PER_SYMBOL
    for family, seed, true, observed in channel_sets:
        for snr in SNR_DB:
            correct = {}
            for name, select in methods.items():
                beams, receive, _ = select(observed, snr)
                actual = selected_response(true, beams, receive)
                estimated = selected_response(observed, beams, receive)
                ser, _ = estimated_phase_detection(actual, estimated, snr)
                correct[name] = 1 - ser
            blocks = {}
            for length in BLOCK_LENGTHS:
                net = {}
                for name, accuracy in correct.items():
                    available = max(0, length - PILOT_SYMBOLS - feedback_symbols - timings[name]["charged_symbols"])
                    net[name] = 2 * accuracy * available / length
                blocks[str(length)] = {
                    "mean_net_bits_per_use": {name: float(values.mean()) for name, values in net.items()},
                    "learned_minus_teacher": paired_statistics(net[E] - net[TEACHER]),
                }
            cases.append({"family": family, "seed": seed, "snr_db": snr, "blocks": blocks})

    report = {
        "checkpoint_sha256": hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
        "companion_only": True,
        "baseline": "Exact estimated-CSI projected matched beam and antenna choice, quantized like the learned beam",
        "feedback_symbols_per_method": feedback_symbols,
        "pilot_symbols_per_method": PILOT_SYMBOLS,
        "ensemble": "Stage F structured held-out cases; separate single-instance timing run",
        "timings": timings,
        "cases": cases,
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    (RESULTS / "compare-k2-teacher.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
