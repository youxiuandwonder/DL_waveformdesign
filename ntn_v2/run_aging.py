"""Evaluate real model evolution over physical propagation waiting time."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.constants import c

from ntn.link import load_upstream
from .baselines import fit_lmmse, receiver_support
from .metrics import ResourceGate, conditioned_ser, hard_metrics, normalized_frobenius_difference, proper_noise, qpsk
from .observation import observe_frame
from .run_search import case_noise, check_prerequisites, grid
from .transmitters import build_candidate


def waiting_times(config, rate):
    radius = config["earth_radius_m"]
    altitude = config["height_m"]
    angle = math.radians(config["elevation_deg"])
    projection = radius * math.sin(angle)
    distance = math.sqrt(projection ** 2 + 2 * radius * altitude + altitude ** 2) - projection
    one_way = distance / c
    serialized = 2 * one_way + config["feedback_bits"] / config["feedback_rate_bps"] + config["processing_allowance_us"] * 1e-6
    return distance, {"adjacent_payload": 0, "one_way_reference": math.ceil(rate * one_way),
                      "serialized_round_trip_feedback": math.ceil(rate * serialized)}


def run(upstream, config, resources):
    dims = config["grid"]
    structure, g0 = grid(upstream, dims)
    rate = dims["sample_rate_hz"]
    distance, waits = waiting_times(config, rate)
    gate = ResourceGate(g0, structure, dims["blocks"], resources)
    matrices = [build_candidate("T1", g0, structure, dims["blocks"], {"coefficients": values})
                for values in config["windows"]]
    audits = [{split: gate.check(g, split) for split in ("calibration", "validation")} for g in matrices]
    allowed = [index for index, checks in enumerate(audits) if all(record["passed"] for record in checks.values())]
    if 0 not in allowed:
        raise RuntimeError("CP control failed the fixed resource gates")
    support = receiver_support(dims["blocks"], structure.active, config["receiver"])
    rows = []
    for kind_index, kind in enumerate(config["scenarios"]):
        for base in config["independent_seeds"]:
            seed = base + 1000 * kind_index
            words = qpsk(seed + 1000, config["payload_words"], g0.shape[1])
            design = qpsk(seed + 2000, config["design_words"], g0.shape[1])
            for label, wait in waits.items():
                obs = observe_frame(upstream, structure, kind, seed, blocks=dims["blocks"], sample_rate_hz=rate,
                                    snr_db=config["snr_db"], guard_samples=config["minimum_guard_samples"] + wait)
                variance, covariance = case_noise(g0, obs.analysis, config["snr_db"])
                noise = proper_noise(seed + 3000, len(words), len(g0), variance) @ obs.analysis.T
                pilots = obs.metadata["pilot_samples"]
                charged = len(g0) + pilots + 2 * config["minimum_guard_samples"] + wait
                scores = {}
                for source, left in (("oracle", obs.left_true), ("aged_estimate", obs.left_est)):
                    design_candidates = []
                    for index in allowed:
                        h = left @ matrices[index]
                        b = fit_lmmse(h, covariance, support)
                        design_candidates.append((conditioned_ser(b @ h, b @ covariance @ b.conj().T, design), index, b))
                    for policy, selected in (("fixed_cp", design_candidates[0]),
                                              ("selected_window", min(design_candidates, key=lambda item: item[0]))):
                        _, index, b = selected
                        actual = (words @ (obs.left_true @ matrices[index]).T + noise) @ b.T
                        report = hard_metrics(actual, words)
                        scores[f"{source}_{policy}"] = {
                            **report, "window_index": index,
                            "correct_payload_bits_per_elapsed_sample": 2 * (1 - report["ser"]) * g0.shape[1] / charged,
                        }
                rows.append({"scenario": kind, "seed": seed, "schedule": label, "waiting_samples": wait,
                             "chargeable_frame_samples": charged, "pilot_to_payload_ms": 1000 * (wait + config["minimum_guard_samples"]) / rate,
                             "estimated_left_relative_error": normalized_frobenius_difference(obs.left_est, obs.left_true),
                             "results": scores, "observation": obs.metadata})
    return {"upstream_commit": upstream.revision, "configuration": config, "slant_distance_m": distance,
            "resource_audits": audits, "eligible_window_indices": allowed, "waiting_samples_by_schedule": waits, "cases": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/ntn_v2/aging.json"))
    parser.add_argument("--upstream-root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/ntn_v2/aging.json"))
    args = parser.parse_args()
    check_prerequisites()
    source = args.config.read_bytes()
    resources = json.loads(Path("configs/ntn_v2/cd_search.json").read_text(encoding="utf-8"))["resources"]
    report = run(load_upstream(args.upstream_root), json.loads(source), resources)
    report["config_sha256"] = hashlib.sha256(source).hexdigest()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(report['cases'])} elapsed-time observations; {args.output}")


if __name__ == "__main__":
    main()
