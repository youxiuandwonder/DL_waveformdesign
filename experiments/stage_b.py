"""Compare joint and sequential discrete beam/receiver selection."""

import argparse
import json

import numpy as np
from scipy.special import ndtr

SEEDS = (3201, 3202, 3203, 3204)
CHANNEL_COUNT = 1024
SNR_DB = (0, 8, 16)
PRIMARY_SNR_DB = (0, 8)
MINIMUM_GAP = 0.002
CONTROL_TOLERANCE = 1e-10
TRANSMIT_SPECTRA = {
    "iid": (1.0, 1.0, 1.0, 1.0),
    "tx_correlated": (2.6, 0.8, 0.4, 0.2),
}


def channel_draw(seed: int, family: str, count: int) -> np.ndarray:
    """Draw channel matrices in the physical antenna coordinates."""
    spectrum = TRANSMIT_SPECTRA[family]
    family_id = tuple(TRANSMIT_SPECTRA).index(family)
    rng = np.random.default_rng(np.random.SeedSequence([seed, family_id]))
    shape = (count, len(spectrum), len(spectrum))
    spatial_noise = (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)
    beams = np.fft.fft(np.eye(len(spectrum)), axis=0, norm="ortho")
    return (spatial_noise * np.sqrt(spectrum)) @ beams.conj().T


def linear_gain(h: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    beams = np.fft.fft(np.eye(h.shape[-1]), axis=0, norm="ortho")
    effective_channels = h @ beams
    power = np.abs(effective_channels) ** 2
    sample = np.arange(len(h))
    total = power.sum(axis=1)
    baseline_beams = total.argmax(axis=1)
    baseline = power[sample, :, baseline_beams].max(axis=1)
    joint = power.max(axis=(1, 2))
    selected = effective_channels[sample, :, baseline_beams]
    norms = np.linalg.norm(selected, axis=1)
    combiner = selected / np.where(norms == 0, 1, norms)[:, None]
    baseline_full = np.abs(np.einsum("nr,nr->n", combiner.conj(), selected)) ** 2
    control_error = np.max(np.abs(baseline_full - total.max(axis=1)))

    receive = np.zeros(len(h), dtype=int)
    for _ in range(h.shape[1] + 1):
        transmit = power[sample, receive, :].argmax(axis=1)
        next_receive = power[sample, :, transmit].argmax(axis=1)
        if np.array_equal(receive, next_receive):
            break
        receive = next_receive
    else:
        raise RuntimeError("Alternating selection did not converge")
    alternating = power[sample, receive, transmit]
    return baseline, joint, alternating, float(control_error)


def qpsk_ser(gain: np.ndarray, snr_db: int) -> np.ndarray:
    bit_error = ndtr(-np.sqrt(gain * 10 ** (snr_db / 10)))
    return bit_error * (2 - bit_error)


def paired_gap(baseline: np.ndarray, joint: np.ndarray) -> dict:
    differences = baseline - joint
    average = float(differences.mean())
    half_width = 1.959963984540054 * differences.std(ddof=1) / np.sqrt(len(differences))
    return {
        "baseline_ser": float(baseline.mean()),
        "joint_ser": float(joint.mean()),
        "mean_gap": average,
        "ci95": [float(average - half_width), float(average + half_width)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-low-snr", action="store_true")
    args = parser.parse_args()
    if args.confirm_low_snr:
        families, seeds, snr_values, primary_snr = ("iid",), (4201, 4202, 4203, 4204), (-4, 0), (-4, 0)
    else:
        families, seeds, snr_values, primary_snr = TRANSMIT_SPECTRA, SEEDS, SNR_DB, PRIMARY_SNR_DB
    rows = []
    for family in families:
        for seed in seeds:
            baseline, joint, alternating, control_error = linear_gain(
                channel_draw(seed, family, CHANNEL_COUNT)
            )
            for snr in snr_values:
                joint_ser = qpsk_ser(joint, snr)
                primary = family == "iid" and snr in primary_snr
                gap = paired_gap(qpsk_ser(baseline, snr), joint_ser)
                rows.append({
                    "family": family,
                    "seed": seed,
                    "snr_db": snr,
                    "primary": primary,
                    "sequential": gap,
                    "alternating": paired_gap(qpsk_ser(alternating, snr), joint_ser),
                    "full_rx_max_gain_discrepancy": control_error,
                })
    passed = all(
        row["full_rx_max_gain_discrepancy"] <= CONTROL_TOLERANCE
        and (not row["primary"] or row["sequential"]["ci95"][0] >= MINIMUM_GAP)
        for row in rows
    )
    print(json.dumps({
        "stage": "B", "passed": passed, "channels_per_seed_and_family": CHANNEL_COUNT,
        "confirm_low_snr": args.confirm_low_snr,
        "minimum_gap": MINIMUM_GAP, "control_tolerance": CONTROL_TOLERANCE,
        "cases": rows,
    }, indent=2, allow_nan=False))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
