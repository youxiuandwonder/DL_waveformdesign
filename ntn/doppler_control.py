"""Measure how known common Doppler compensation changes the P0 receiver gains."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from .link import TimeDomainLink, load_upstream, make_openntn
from .resource_scan import (
    ACTIVE, BLOCKS, CAPS, CP, N, NUMERIC_TOLERANCE, SAMPLE_COUNT, SAMPLE_RATE_HZ,
    WINDOWS, error_count, lmmse_weights, paired_frames,
)


DOPPLER = 12000
PULSES = ("cp", "cos1_neg_010")
SPREADS = {"short_delay": 0.1e-6, "long_delay": 10e-6}
REPEATS = 4


def run(upstream, worker):
    structure = upstream.Structure(n=N, cp=CP, active=ACTIVE)
    cp = upstream.Pulse()
    phase = np.exp(-2j * np.pi * DOPPLER * np.arange(SAMPLE_COUNT) / SAMPLE_RATE_HZ)
    jobs = [(family, spread, 430000 + 1000 * idx + offset)
            for idx, (family, spread) in enumerate(SPREADS.items()) for offset in range(REPEATS)]

    def evaluate(job):
        family, spread, seed = job
        channel = make_openntn(upstream, SAMPLE_COUNT, seed=seed, sample_rate_hz=SAMPLE_RATE_HZ,
                               model="A", satellite_doppler_hz=DOPPLER, delay_spread_s=spread,
                               terminal_speed_mps=0, openntn_python=worker)
        symbols, noise = paired_frames(upstream, structure, seed + 10000, seed + 20000)
        methods = {}
        maximum_error = 0.0
        for name in PULSES:
            pulse = upstream.Pulse(WINDOWS[name], 0)
            link = TimeDomainLink(upstream, structure, pulse, cp, BLOCKS, channel)
            r, h, g = link.rx_matrix(), link.channel_matrix(), link.tx_matrix()
            signal = upstream.transmit(symbols[0].reshape(BLOCKS, len(ACTIVE)), structure, pulse)
            direct = upstream.sample_window(channel.apply(signal), channel.first_lag, 0, SAMPLE_COUNT) + noise[0]
            method = {}
            for label, rotation in (("original", np.ones_like(phase)), ("nominal_doppler_removed", phase)):
                analysis = r * rotation[None, :]
                effective = analysis @ h @ g
                observed = symbols @ effective.T + noise @ analysis.T
                received = upstream.receive(direct * rotation, BLOCKS, structure, cp).ravel()
                maximum_error = max(maximum_error, float(np.max(np.abs(received - observed[0]))))
                estimators = lmmse_weights(effective, analysis)
                method[label] = {cap: error_count(observed @ estimators[cap].T, symbols) / symbols.size
                                 for cap in CAPS}
            methods[name] = method
        return {"family": family, "seed": seed, "symbol_count": symbols.size, "openntn_parameters": channel.parameters,
                "openntn_source": channel.source, "ser": methods, "maximum_matrix_path_difference": maximum_error}

    with ThreadPoolExecutor(max_workers=2) as pool:
        cases = list(pool.map(evaluate, jobs))
    largest_error = max(case["maximum_matrix_path_difference"] for case in cases)
    summary = {}
    for family in SPREADS:
        summary[family] = {}
        for pulse in PULSES:
            results = [item["ser"][pulse] for item in cases if item["family"] == family]
            summary[family][pulse] = {
                compensation: {cap: float(np.mean([result[compensation][cap] for result in results])) for cap in CAPS}
                for compensation in ("original", "nominal_doppler_removed")
            }
    return {"passed": largest_error <= NUMERIC_TOLERANCE, "maximum_matrix_path_difference": largest_error,
            "upstream_commit": upstream.revision, "summary": summary, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-root", type=Path)
    parser.add_argument("--openntn-python", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/ntn-doppler-control.json"))
    args = parser.parse_args()
    result = run(load_upstream(args.upstream_root), args.openntn_python)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
