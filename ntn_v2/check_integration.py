"""Cross-check generalized transmitters on a reused guarded time-domain link."""

import argparse
import json
from pathlib import Path

import numpy as np

from ntn.link import load_upstream
from ntn.matrix import partition, probe
from .baselines import fit_lmmse, receiver_support
from .metrics import ResourceGate, proper_noise, qpsk
from .run_search import CONFIG, case_noise, check_prerequisites, frame, grid, resource_bank
from .transmitters import audit_candidate


TOLERANCE = 1e-10


def signed_payload_matrix(observation, samples):
    """Form the physical operator by output and input index differences."""
    channel = observation.channel
    start = observation.metadata["payload_start_sample"]
    aligned = np.arange(samples)
    columns = aligned[:, None] - aligned[None, :] - channel.first_lag
    valid = (columns >= 0) & (columns < channel.taps.shape[1])
    tap_rows = (start + aligned - channel.first_lag)[:, None]
    return np.where(valid, channel.taps[tap_rows, np.clip(columns, 0, channel.taps.shape[1] - 1)], 0)


def nonorthogonality(operator):
    gram = operator.conj().T @ operator
    return float(np.linalg.norm(gram - np.diag(gram.diagonal())) ** 2)


def run(upstream, config):
    dimensions = config["c"]
    structure, g0 = grid(upstream, dimensions)
    blocks = dimensions["blocks"]
    allowed, _ = resource_bank(g0, structure, dimensions, config["resources"])
    screen = ResourceGate(g0, structure, blocks, config["resources"])
    first_by_family = {}
    for item in allowed:
        if screen.check(item.matrix, "validation")["passed"]:
            first_by_family.setdefault(item.family, item)
    if len(first_by_family) != 9:
        raise RuntimeError("Expected an independently feasible control for all T0–T8 families")
    recordings = []
    for scenario, seed in (("CH4", 890701), ("CH6", 890702)):
        obs = frame(upstream, structure, dimensions, scenario, seed, None)
        physical = signed_payload_matrix(obs, len(g0))
        _, covariance = case_noise(g0, obs.analysis, 10)
        data = qpsk(seed + 1, 1, g0.shape[1])[0]
        raw_noise = proper_noise(seed + 2, 1, len(g0), obs.metadata["noise_sample_variance"])[0]
        zero = obs.direct_receive(np.zeros(len(g0), dtype=np.complex128))
        supports = receiver_support(blocks, structure.active, "R5")
        for family, candidate in first_by_family.items():
            g = candidate.matrix
            explicit = obs.analysis @ physical @ g
            reference = obs.left_true @ g
            impulsive = probe(lambda x: obs.direct_receive(g @ x) - zero, g.shape[1])
            direct = obs.direct_receive(g @ data, raw_noise)
            b = fit_lmmse(obs.left_est @ g, covariance, supports)
            eff = b @ explicit
            components = partition(eff, blocks, len(structure.active))
            reconstructed = ((components.desired + components.ici + components.isi) @ data
                             + b @ obs.analysis @ raw_noise)
            residuals = {"guarded_zero_payload": float(np.max(np.abs(zero))),
                         "probe_vs_explicit": float(np.max(np.abs(impulsive - explicit))),
                         "production_vs_explicit": float(np.max(np.abs(reference - explicit))),
                         "noisy_direct_vs_components": float(np.max(np.abs(b @ direct - reconstructed)))}
            recordings.append({"scenario": scenario, "seed": seed, "family": family, "candidate": candidate.id,
                               "residuals": residuals, "tx_structure": audit_candidate(g, g0, structure, blocks),
                               "tx_gram_offdiagonal_energy": nonorthogonality(g),
                               "physical_hg_gram_offdiagonal_energy": nonorthogonality(physical @ g),
                               "analyzed_ahg_gram_offdiagonal_energy": nonorthogonality(explicit),
                               "post_receiver_signal_ici_isi_energy": [components.signal_energy, components.ici_energy, components.isi_energy],
                               "physical_channel_metadata": obs.metadata["true"]})
    maximum = max(max(row["residuals"].values()) for row in recordings)
    return {"upstream_commit": upstream.revision, "passed": maximum <= TOLERANCE,
            "max_absolute_error": maximum, "tolerance": TOLERANCE, "cases": recordings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/ntn_v2/c-integration.json"))
    args = parser.parse_args()
    check_prerequisites()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    result = run(load_upstream(args.upstream_root), config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(result['cases'])} generalized link checks; max absolute error {result['max_absolute_error']:.4g}")
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
