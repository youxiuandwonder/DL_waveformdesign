"""Adversarial resource replay and full-receiver unitary mechanism checks."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ntn_v2.metrics import ResourceGate
from .optimization_confirmation import PROTOCOL, RESULTS, closed_bank

AUDIT_SEED = 956100
AUDIT_WORDS = 8192


def read_case(path):
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in ("G", "H_true", "A", "B", "Cn", "K_eff")}


def relative_change(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), np.finfo(float).tiny))


def mse(case):
    k, b, a, variance = (case[name] for name in ("K_eff", "B", "A", "Cn"))
    return float((np.linalg.norm(k - np.eye(len(k)))**2 + float(variance) * np.linalg.norm(b @ a)**2) / len(k))


def unitary_mechanism(cp, adapted):
    g0, g = cp["G"], adapted["G"]
    transform, *_ = np.linalg.lstsq(g0, g, rcond=None)
    left = cp["A"] @ cp["H_true"]
    k = adapted["K_eff"]
    return {
        "reconstruction_residual": relative_change(g0 @ transform, g),
        "unitary_residual": relative_change(transform.conj().T @ transform, np.eye(transform.shape[0])),
        "tx_covariance_change": relative_change(g @ g.conj().T, g0 @ g0.conj().T),
        "propagated_observation_covariance_change": relative_change(
            (left @ g) @ (left @ g).conj().T, (left @ g0) @ (left @ g0).conj().T),
        "effective_similarity_residual": relative_change(k, transform.conj().T @ cp["K_eff"] @ transform),
        "analytical_MSE_CP": mse(cp),
        "analytical_MSE_adapted": mse(adapted),
    }


def run(root, protocol_path, output):
    spec = json.loads(protocol_path.read_text(encoding="utf-8"))
    config_all = json.loads(Path(spec["reference_config"]).read_text(encoding="utf-8"))
    config = config_all["c"]
    cp_path = sorted((root / "cases").glob("optimization-confirmation-*-CP.npz"))[0]
    g0 = read_case(cp_path)["G"]
    structure = SimpleNamespace(active=tuple(config["active"]), n=config["fft"], cp=config["cp"],
                                length=config["fft"] + config["cp"])
    bank, _, _ = closed_bank(g0, structure, config, config_all["resources"])
    gate = ResourceGate(g0, structure, config["blocks"], {
        **config_all["resources"], "validation_seed": AUDIT_SEED, "qpsk_frames": AUDIT_WORDS,
    })
    resource_bank = {candidate.id: gate.check(candidate.matrix, "validation") for candidate in bank}
    native = json.loads((root / "native-confirmation.json").read_text(encoding="utf-8"))
    fallback = []
    for group in native["statistics"]:
        result = {"snr_db": group["snr_db"], "receiver": group["receiver"], "families": {}}
        for family in ("T4", "T5"):
            selected = [row["selected"][f"{family}_adapt"] for row in group["channels"]]
            passed = [resource_bank[k]["passed"] for k in selected]
            raw = [row["gains"][f"{family}_adapt_vs_CP"] for row in group["channels"]]
            result["families"][family] = {
                "frozen_methods_failing_resource_check": sorted({k for k, ok in zip(selected, passed) if not ok}),
                "failing_channel_count": int(len(passed) - np.count_nonzero(passed)),
                "mean_SER_gain_original": float(np.mean(raw)),
                "mean_SER_gain_fallback_to_CP": float(np.mean(np.where(passed, raw, 0))),
            }
        fallback.append(result)
    evidence = {}
    for path in sorted((root / "cases").glob("optimization-*.npz")):
        case = read_case(path)
        g = case["G"]
        checks = gate.check(g, "validation")
        blocks = config["blocks"]
        grid_shape = g.reshape(blocks, structure.length, blocks, len(structure.active))
        separated = np.arange(blocks)
        logical_future = separated[:, None] < separated[None, :]
        future = np.where(logical_future[:, None, :, None], grid_shape, 0)
        checks["tx_future_payload_energy_fraction_at_block_granularity"] = float(
            np.linalg.norm(future)**2 / np.linalg.norm(g)**2)
        evidence[path.stem] = checks
    controls = {}
    for sample in ("largest", "smallest"):
        prefix = root / "cases" / f"optimization-confirmation-CH6-10-R5-{sample}"
        cp_case = read_case(prefix.with_name(prefix.name + "-CP.npz"))
        for family in ("T4", "T5"):
            adapted = read_case(prefix.with_name(prefix.name + f"-{family}_adapt.npz"))
            controls[f"{sample}-{family}"] = unitary_mechanism(cp_case, adapted)
    report = {
        "scope": "post hoc resource challenge; the gain recomputation does not alter registered test results",
        "audit_seed": AUDIT_SEED, "audit_words": AUDIT_WORDS,
        "resource_gate_frozen_bank": resource_bank, "resource_gate_case_evidence": evidence,
        "counterfactual_CP_fallback": fallback, "oracle_R5_unitary_controls": controls,
    }
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--output", type=Path, default=RESULTS / "adversarial-resource.json")
    args = parser.parse_args()
    run(args.results, args.protocol, args.output)


if __name__ == "__main__":
    main()
