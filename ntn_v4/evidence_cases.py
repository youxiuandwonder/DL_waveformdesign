"""Recover unexported fixed-CP and Haar comparison arrays from V3 inputs."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit.evidence import write_case
from audit.independent_reference import decisions, load_case
from ntn_v4.evidence_replay import full_lmmse, require, symbol_counts


BASE = "7f811c67a2397659f29de45003d447b600d811be"


def path_for(row, name, source):
    record = row["results"][name]["artifact"]
    return source / "aging" / "cases" / Path(record["file"]).name if record else None


def recover_fixed_cp(source, destination, rows):
    from ntn.link import load_upstream
    from ntn_v2.baselines import receiver_support
    from ntn_v2.metrics import proper_noise, qpsk
    from ntn_v2.run_search import case_noise, grid
    from ntn_v2.transmitters import build_candidate
    from ntn_v3.aging import digest, pilot_observation, signed_matrix
    from ntn_v3.aging_native import trajectory

    protocol = Path("configs/ntn_v2/aging.json")
    content = protocol.read_bytes()
    config = json.loads(content)
    dims = config["grid"]
    upstream = load_upstream()
    structure, g0 = grid(upstream, dims)
    g = build_candidate("T1", g0, structure, dims["blocks"], {"coefficients": config["windows"][0]})
    rx = np.kron(np.eye(dims["blocks"]), upstream.receiver_matrix(structure, upstream.Pulse()))
    supports = receiver_support(dims["blocks"], structure.active, config["receiver"])
    rate = dims["sample_rate_hz"]
    power = len(structure.active) / structure.length
    by_seed = {(row["kind"], row["seed"], row["pilot_schedule"]): row for row in rows}
    output = {}
    names = ("fixed_cp__fresh_static", "fixed_cp__stale_static")
    for row in rows:
        schedule = row["pilot_schedule"]
        if schedule != "serialized_round_trip_feedback":
            continue
        kind, seed = row["kind"], row["seed"]
        paths = {name: path_for(row, name, source) for name in names}
        missing = [name for name, path in paths.items() if path is None or not path.is_file()]
        if missing:
            start = row["payload_start_sample"]
            count = start + len(g) + config["minimum_guard_samples"]
            channel = trajectory(upstream, source / "aging" / "cache", kind, seed, count, rate)
            h = signed_matrix(channel.taps, channel.first_lag, len(g), start)
            times = np.arange(start, start + len(g))
            a = rx * np.exp(-2j * np.pi * channel.parameters["nominal_doppler_hz"] * times / rate)
            variance, covariance = case_noise(g, a, config["snr_db"])
            x = qpsk(seed + 1000, config["payload_words"], g.shape[1])
            n = proper_noise(seed + 3000, len(x), len(g), variance)
            tag = {"H_true": h, "A": a, "x": x, "n": n}
            mismatch = [key for key, v in tag.items() if digest(v) != row["invariant_hashes"][key + "_sha256"]]
            require(not mismatch, f"Rebuilt fixed-CP raw arrays differ for {kind}/{seed}: {mismatch}")
            pilot_noise = proper_noise(seed + 4000, 1, 256, power * 10 ** (-config["snr_db"] / 10))[0]
            y = (x @ g.T) @ h.T + n
            for name in missing:
                pilot_row = by_seed[kind, seed, "adjacent_payload"] if name == names[0] else row
                pilot = pilot_observation(upstream, channel, rate, pilot_row["pilot_start_sample"],
                                          len(g), rx, pilot_noise, power)
                left = pilot["left_static"]
                b = full_lmmse(left @ g, covariance, supports)
                estimate = (y @ a.T) @ b.T
                recorded = row["results"][name]["metrics"]
                actual = decisions(estimate, x)
                require(symbol_counts(recorded) == symbol_counts(actual), f"Recovered fixed-CP count differs: {kind}/{seed}")
                tail = name.replace("__", "_")
                case_id = f"fixed_{kind}_{seed}_{schedule}_{tail}"
                path = destination / f"{case_id}.npz"
                write_case(path, {"case_id": case_id, "code_version": BASE,
                                  "config_sha256": sha256(content).hexdigest(),
                                  "generation_command": "python -m ntn_v4.evidence_bundle",
                                  "seeds": {"channel": seed, "qpsk": seed + 1000, "raw_noise": seed + 3000},
                                  "csi": {"rx_pilot_start": pilot_row["pilot_start_sample"], "tx": "fixed CP"},
                                  "resources": {"receiver": "R5", "snr_db": config["snr_db"]},
                                  "original_metrics": recorded}, H_true=h, A=a, G=g, B=b, x=x, n=n, y=y,
                           x_hat=estimate, K_eff=b @ a @ h @ g, Cn=np.asarray(variance), left_est=left,
                           symbol_index=np.repeat(np.arange(dims["blocks"]), len(structure.active)),
                           frequency_index=np.tile(structure.active, dims["blocks"]), time_index=times)
                paths[name] = path
        output[kind, seed] = [paths[name] for name in names]
    return output


def recover_haar(source, destination, native):
    """Replay two source-archived native physical channels without a channel generator."""
    report = []
    spec = native["config"]
    for label in ("max", "min"):
        path = source / "mechanism_native" / "cases" / f"mechanism-native-R4-oracle-{label}-cp.npz"
        control, meta = load_case(path)
        seed = meta["seeds"]["channel"]
        x, h, a, g, n, cn = (control[key] for key in ("x", "H_true", "A", "G", "n", "Cn"))
        size = g.shape[1]
        rng = np.random.default_rng(seed + 500000)
        q, r = np.linalg.qr(rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size)))
        u = q * np.exp(1j * np.angle(r.diagonal()))
        require(np.linalg.norm(u.conj().T @ u - np.eye(size)) < 1e-12, "Haar QR failed unitarity")
        cov = cn * (a @ a.conj().T)
        blocks = control["symbol_index"]
        for mode in ("R4", "R5"):
            r4 = [np.flatnonzero(np.abs(blocks - k) <= 1) for k in blocks]
            supports = r4 if mode == "R4" else [np.arange(len(blocks))] * len(blocks)
            records = []
            for label, tx in (("cp", g), ("haar", g @ u)):
                steering = a @ h @ tx
                b = full_lmmse(steering, cov, supports)
                y = (x @ tx.T) @ h.T + n
                estimate = (y @ a.T) @ b.T
                actual = decisions(estimate, x)
                case_id = f"v4-recovered-CH6-{seed}-{mode}-{label}"
                target = destination / f"{case_id}.npz"
                metadata = {"case_id": case_id, "code_version": BASE, "config_sha256": native["config_sha256"],
                            "generation_command": "python -m ntn_v4.evidence_bundle",
                            "seeds": {"channel": seed, "haar_qr": seed + 500000},
                            "csi": {"condition": "oracle", "input_raw_case": meta["case_id"]},
                            "resources": {"rx": mode, "snr_db": spec["snr_db"], "scored_words": len(x)},
                            "original_metrics": actual}
                write_case(target, metadata, H_true=h, A=a, G=tx, B=b, Cn=cn, x=x, n=n, y=y,
                           x_hat=estimate, K_eff=b @ steering, left_est=a @ h,
                           symbol_index=blocks, frequency_index=control["frequency_index"])
                records.append(target)
            report.append((f"CH6-{seed}-{mode}", records))
    return report
