"""Detect archived link anomalies and execute compatible counterfactuals."""

import argparse
import json
from pathlib import Path

import numpy as np

from .counterfactuals import diagnose
from .independent_reference import decisions, load_case, verify_case


PAIR_TYPES = {
    "same_channel_methods": (None, 0),
    "low_dimension_vs_high_freedom": ("LOW_DIMENSION_BEATS_REFERENCE", -1),
    "network_vs_teacher": ("NETWORK_BEATS_TEACHER", -1),
    "full_vs_local_receiver": ("FULL_RECEIVER_LOSES", 1),
    "joint_vs_feasible_baseline": ("JOINT_LOSES_TO_FEASIBLE_BASELINE", 1),
    "different_channels_same_method": ("CROSS_CHANNEL_SER_JUMP", 0),
}
EXPLANATIONS = {
    "ABOVE_RANDOM_BENCHMARK": ["coherent constellation rotation", "non-diagonal distortion or noise"],
    "RESOURCE_VIOLATION": ["infeasible waveform", "resource normalization or extrapolation error"],
    "OPTIMIZER_EXHAUSTED_BUDGET": ["insufficient budget or ill conditioning", "stationary initialization or flat objective"],
    "MSE_IMPROVES_SER_WORSENS": ["error energy sits away from decision axes", "phase rotation moves many symbols across decision axes"],
    "ORTHOGONALITY_IMPROVES_SER_WORSENS": ["phase or gain mismatch on the diagonal", "noise enhancement or redistribution of ICI/ISI"],
    "LOW_DIMENSION_BEATS_REFERENCE": ["high-freedom solve is unfinished", "objective or feasibility differs between method classes"],
    "NETWORK_BEATS_TEACHER": ["regularization improves robustness", "teacher objective differs from finite-alphabet scoring"],
    "FULL_RECEIVER_LOSES": ["receiver optimizes MSE instead of SER", "conditioning or CSI error changes decisions"],
    "JOINT_LOSES_TO_FEASIBLE_BASELINE": ["optimization misses a feasible baseline", "criterion or receiver capability differs"],
    "CROSS_CHANNEL_SER_JUMP": ["physical channel regime changes", "observation error or synchronization changes"],
}


def _record(trigger, candidate, reference=None):
    case, _, metadata, report = candidate
    contexts = [candidate] if reference is None else [candidate, reference]
    return {
        "anomaly_id": f"{trigger}:{metadata['case_id']}" +
                      (f":{reference[2]['case_id']}" if reference else ""),
        "trigger": trigger,
        "scope": "archived cases and their paired words",
        "case": str(case),
        "reference": str(reference[0]) if reference else None,
        "candidate_decisions": report["decisions"],
        "reference_decisions": reference[3]["decisions"] if reference else None,
        "competing_explanations": EXPLANATIONS[trigger],
        "case_counterfactuals": [diagnose(context[0]) for context in contexts],
        "operator_swap": _operator_swap(candidate, reference) if reference else None,
    }


def _operator_swap(candidate, reference):
    # An operator swap supports a within-instance diagnostic only when physical
    # channel, analysis, data and raw noise are identical bit for bit.
    c_arrays, r_arrays = candidate[1], reference[1]
    if any(not np.array_equal(c_arrays[name], r_arrays[name]) for name in ("H_true", "A", "Cn", "x", "n")):
        return {"executed": False, "reason": "different channel, analysis, noise model, or link inputs"}
    a, h, x, n = (c_arrays[name] for name in ("A", "H_true", "x", "n"))
    rows = {}
    directions = {"candidate": c_arrays, "reference": r_arrays}
    for tx, tx_arrays in directions.items():
        observed = (x @ tx_arrays["G"].T @ h.T + n) @ a.T
        for rx, rx_arrays in directions.items():
            rows[f"tx_{tx}_rx_{rx}"] = decisions(observed @ rx_arrays["B"].T, x)
    return {"executed": True, "oracle_operator_swap": True, "results": rows}


def _resource_violations(node):
    if not isinstance(node, dict):
        return []
    residuals = node.get("constraint_residuals", {})
    violations = [{key: value for key, value in residuals.items() if value > 0}]
    for value in node.values():
        violations.extend(_resource_violations(value))
    return [record for record in violations if record]


def analyze(paths, comparisons=(), *, above_random_margin=.01, cross_channel_margin=.20):
    contexts = {}
    records = []
    for path in dict.fromkeys([*paths, *(p for _, candidate, reference in comparisons for p in (candidate, reference))]):
        arrays, metadata = load_case(path)
        context = (path, arrays, metadata, verify_case(path))
        contexts[path] = context
        if context[3]["decisions"]["ser"] > .75 + above_random_margin:
            records.append(_record("ABOVE_RANDOM_BENCHMARK", context))
        violations = _resource_violations(metadata["resources"])
        if violations:
            records.append({**_record("RESOURCE_VIOLATION", context), "resource_violations": violations})
        optimizer = metadata.get("optimizer", {})
        if optimizer.get("stop_reason") in {"iteration_budget", "evaluation_budget", "unchanged_initialization"}:
            records.append({**_record("OPTIMIZER_EXHAUSTED_BUDGET", context), "optimizer": optimizer})
    for label, candidate, reference in comparisons:
        candidate = contexts[candidate]
        reference = contexts[reference]
        cand, ref = candidate[3], reference[3]
        ser_delta = cand["decisions"]["ser"] - ref["decisions"]["ser"]
        if ser_delta > 0 and cand["decisions"]["mse"] < ref["decisions"]["mse"]:
            records.append(_record("MSE_IMPROVES_SER_WORSENS", candidate, reference))
        cand_gram = cand["orthogonality"]["post_channel"]["offdiagonal_fraction"]
        ref_gram = ref["orthogonality"]["post_channel"]["offdiagonal_fraction"]
        if ser_delta > 0 and cand_gram is not None and ref_gram is not None and cand_gram < ref_gram:
            records.append(_record("ORTHOGONALITY_IMPROVES_SER_WORSENS", candidate, reference))
        trigger, direction = PAIR_TYPES[label]
        if trigger and ((direction and ser_delta * direction > 0) or (not direction and abs(ser_delta) >= cross_channel_margin)):
            records.append(_record(trigger, candidate, reference))
    return {
        "cases_checked": len(contexts),
        "pairwise_checks": len(comparisons),
        "thresholds": {"above_random_margin": above_random_margin, "cross_channel_margin": cross_channel_margin},
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", type=Path)
    parser.add_argument("--compare", nargs=3, action="append", metavar=("TYPE", "CANDIDATE", "REFERENCE"), default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    comparisons = []
    for role, candidate, reference in args.compare:
        if role not in PAIR_TYPES:
            parser.error(f"comparison type must be one of {', '.join(PAIR_TYPES)}")
        comparisons.append((role, Path(candidate), Path(reference)))
    if not args.cases and not comparisons:
        parser.error("supply at least one case or comparison")
    results = analyze(args.cases, comparisons)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

