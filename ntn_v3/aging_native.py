"""Cache native trajectories for deterministic CSI aging replays."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from ntn.link import load_upstream
from ntn_v2.channels import model_channel
from ntn_v2.run_aging import waiting_times


def trajectory(upstream, cache, kind, seed, count, rate):
    # The upstream pins the simulator and records hashes of its actual implementation.
    path = cache / f"{upstream.revision}_{kind}_{seed}_{count}_{rate}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            return upstream.OpenNTNChannel(
                data["taps"], int(data["first_lag"]), data["path_delays_s"],
                json.loads(str(data["parameters"])), json.loads(str(data["source"])),
            )
    channel = model_channel(kind, count, rate, seed, upstream=upstream)
    with tempfile.NamedTemporaryFile(dir=cache, suffix=".npz", delete=False) as temporary:
        np.savez_compressed(temporary, taps=channel.taps, first_lag=channel.first_lag,
                            path_delays_s=channel.path_delays_s,
                            parameters=json.dumps(channel.parameters), source=json.dumps(channel.source))
    Path(temporary.name).replace(path)
    return channel


def tasks(config, protocol, historical=True, fixed=True):
    dims = config["grid"]
    _, waits = waiting_times(config, dims["sample_rate_hz"])
    payload = dims["blocks"] * (dims["fft"] + dims["cp"])
    guard = config["minimum_guard_samples"]
    old_counts = [256 + payload + 2 * (guard + wait) for wait in waits.values()]
    fixed_count = 256 + payload + 2 * guard + max(waits.values())
    for kind_index, kind in enumerate(("CH5", "CH6")):
        if historical:
            for base in config["independent_seeds"]:
                for count in old_counts:
                    yield kind, base + 1000 * kind_index, count, dims["sample_rate_hz"]
        if fixed:
            for base in protocol["fixed_native_seeds"]:
                seed = base + 1000 * kind_index
                yield kind, seed, fixed_count, dims["sample_rate_hz"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default=Path("results/ntn_v3/aging/cache"), type=Path)
    parser.add_argument("--workers", default=2, type=int)
    parser.add_argument("--mode", choices=("all", "legacy", "fixed"), default="all")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    upstream = load_upstream()
    config = json.loads(Path("configs/ntn_v2/aging.json").read_text())
    protocol = json.loads(Path("research/aging_protocol.json").read_text())
    requests = list(tasks(config, protocol, args.mode != "fixed", args.mode != "legacy"))
    with ThreadPoolExecutor(args.workers) as pool:
        def collect(request):
            channel = trajectory(upstream, args.cache, *request)
            return request, channel.taps.shape
        for request, shape in pool.map(collect, requests):
            print(request, shape, flush=True)


if __name__ == "__main__":
    main()

