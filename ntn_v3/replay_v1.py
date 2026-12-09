"""Reproduce the four selected V1 cases with the frozen checkpoint."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from audit.evidence import write_case
from ntn import hypernetwork as historic
from ntn.link import TimeDomainLink, load_upstream, make_openntn

ROOT = Path("results/ntn_v3")
LEGACY = Path("results/ntn-hypernetwork.json")
MODEL = Path("results/ntn-hypernetwork.pt")
SEEDS = (622203, 620202, 621205, 621206)
BASE = "4b231a121c24a067447f376256f418644acd9219"


def metrics(pred, data):
    re = np.signbit(pred.real) != np.signbit(data.real)
    im = np.signbit(pred.imag) != np.signbit(data.imag)
    return dict(ser=float((re | im).mean()), ber=float((re.mean() + im.mean()) / 2),
                mse=float(np.mean(abs(pred - data)**2)), symbol_errors=int((re | im).sum()))


def network_coeff(model, scene, estimate, condition):
    inputs = torch.tensor(scene.features(estimate), dtype=torch.float32)[None]
    if condition == "omit_normalization":
        inputs = inputs * model.scale + model.mean
    elif condition == "clip_standardized_4sigma":
        inputs = model.mean + model.scale * ((inputs - model.mean) / model.scale).clamp(-4, 4)
    logits, result = model(inputs)
    index = int(logits.argmax())
    values = result[0, index].numpy()
    return index, values[..., 0] + 1j * values[..., 1]


def run_seed(up, structure, pulses, pilot, scene, seed, dictionary, model, a, variance):
    h = historic
    ch = make_openntn(up, h.FRAMES * h.STRIDE, seed=seed, sample_rate_hz=h.SAMPLE_RATE_HZ,
                      model="A", satellite_doppler_hz=scene.doppler, delay_spread_s=scene.delay,
                      terminal_speed_mps=0)
    prior, observed, data, _ = h.realize(up, structure, pulses, scene, seed, pilot, None, True)
    noise = h.complex_noise(np.random.default_rng(seed + 30_000), (h.FRAMES, h.SAMPLE_COUNT))
    covariance = variance * a @ a.conj().T
    rows = []
    worst = None
    for j, estimate in enumerate(prior):
        start = j * h.STRIDE + h.PAYLOAD_START
        length = h.SAMPLE_COUNT + ch.taps.shape[1] - 1
        local = up.OpenNTNChannel(ch.taps[start:start + length], ch.first_lag,
                                  ch.path_delays_s, ch.parameters, ch.source)
        oidx, online_b = h.online(scene, estimate, dictionary, covariance)
        nidx, w = h.model_output(model, scene, estimate)
        _, teacher_w = h.fit_candidate(scene, estimate, dictionary, covariance, nidx)
        p = estimate.payload_phase.conjugate()
        normalized = ((torch.tensor(scene.features(estimate), dtype=torch.float32)
                       - model.mean) / model.scale).numpy()
        shifted = h.PilotEstimate(estimate.taps * 1j, estimate.payload_phase * -1j)
        cases = {"online": (oidx, online_b),
                 "mlp": (nidx, dictionary.assemble(w * p)),
                 "same_window_teacher": (nidx, dictionary.assemble(teacher_w * p)),
                 "replace_coeff_amplitude": (nidx, dictionary.assemble(abs(teacher_w) * np.exp(1j*np.angle(w)) * p)),
                 "replace_coeff_phase": (nidx, dictionary.assemble(abs(w) * np.exp(1j*np.angle(teacher_w)) * p))}
        for mode, est in (("omit_normalization", estimate), ("clip_standardized_4sigma", estimate),
                          ("alternate_phase_gauge", shifted)):
            index, coeff = network_coeff(model, scene, est, mode)
            cases[mode] = (index, dictionary.assemble(coeff * est.payload_phase.conjugate()))
        frame = {}
        proofs = {}
        for mode, (idx, b) in cases.items():
            name = h.NAMES[idx]
            link = TimeDomainLink(up, structure, pulses[name], pulses["cp"], h.BLOCKS, local)
            g, ht = link.tx_matrix(), link.channel_matrix()
            first, last = int(scene.lags[0]), int(scene.lags[-1])
            t = np.arange(first, h.SAMPLE_COUNT + last)
            he_taps = np.exp(1j * scene.omega * t[:, None]) * estimate.taps * estimate.payload_phase
            est_channel = up.OpenNTNChannel(he_taps, first, np.array([]), {}, {})
            he = TimeDomainLink(up, structure, pulses[name], pulses["cp"], h.BLOCKS,
                                est_channel).channel_matrix()
            raw = ht @ g @ data[j] + noise[j]
            if not np.allclose(a @ raw, observed[name][j], rtol=0, atol=1e-10):
                raise ValueError("Explicit propagation differs from historical forward run")
            k = b @ a @ ht @ g
            pred = b @ observed[name][j]
            sn = b @ a @ noise[j]
            d = np.diag(k)
            common = np.angle(d.sum())
            same = np.repeat(np.arange(h.BLOCKS), len(h.ACTIVE))
            intra = np.where((same[:, None] == same), k, 0) - np.diag(d)
            inter = k - intra - np.diag(d)
            true_eff = a @ ht @ g
            emp = metrics(pred, data[j])
            frame[mode] = {**emp, "window": name, "common_phase_rad": float(common),
                           "phase_concentration": float(abs(d.sum()) / max(abs(d).sum(), 1e-15)),
                           "public_phase_oracle_ser": metrics(pred * np.exp(-1j * common), data[j])["ser"],
                           "oracle_no_ici_ser": metrics(pred - intra @ data[j], data[j])["ser"],
                           "oracle_no_isi_ser": metrics(pred - inter @ data[j], data[j])["ser"],
                           "oracle_no_noise_ser": metrics(pred - sn, data[j])["ser"],
                           "ici_energy_per_symbol": float(np.linalg.norm(intra)**2 / len(d)),
                           "isi_energy_per_symbol": float(np.linalg.norm(inter)**2 / len(d)),
                           "noise_energy_per_symbol": float(variance * np.linalg.norm(b @ a)**2 / len(d)),
                           "observation_cov_condition": float(np.linalg.cond(true_eff @ true_eff.conj().T + covariance))}
            if mode in ("online", "mlp", "same_window_teacher"):
                proofs[mode] = (ht, he, g, b, raw, pred, k, emp)
        current = (frame["mlp"]["ser"] - frame["online"]["ser"]) * (1 if seed == 622203 else -1)
        if worst is None or current > worst[0]:
            worst = (current, j, proofs)
        rows.append(dict(frame=j, max_standardized_input=float(abs(normalized).max()),
                         coefficient_l2_error=float(np.linalg.norm(w - teacher_w)), methods=frame))
    _, j, proofs = worst
    for mode, (ht, he, g, b, raw, pred, k, emp) in proofs.items():
        key = f"v1-{seed}-{j}-{mode}"
        start = j * h.STRIDE + h.PAYLOAD_START
        write_case(ROOT / "cases" / f"{key}.npz", {
            "case_id": key, "generation_command": "python -m ntn_v3.replay_v1",
            "code_version": BASE, "config_sha256": hashlib.sha256(LEGACY.read_bytes()).hexdigest(),
            "producer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "checkpoint_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
            "seeds": dict(channel=seed,pilot_noise=seed+10000,data=seed+20000,noise=seed+30000),
            "csi": dict(tx="historical joint pilot estimate", rx="historical pilot estimate",
                        pilot_samples=[j*h.STRIDE+h.GUARD,j*h.STRIDE+h.GUARD+h.PILOT_COUNT],
                        payload_start_sample=start),
            "resources": dict(symbols=h.SYMBOL_COUNT, sample_count=h.SAMPLE_COUNT, dictionary_k=h.K,
                              energy=float(np.linalg.norm(g)**2), pilot_count=h.PILOT_COUNT),
            "original_metrics": emp,
        }, H_true=ht, H_est=he, G=g, A=a, B=b, Cn=variance, x=data[j][None,:], n=noise[j][None,:],
            y=raw[None,:], x_hat=pred[None,:], K_eff=k, symbol_index=np.repeat(np.arange(h.BLOCKS), len(h.ACTIVE)),
            frequency_index=np.tile(h.ACTIVE, h.BLOCKS), time_index=start + np.arange(h.SAMPLE_COUNT))
    methods = rows[0]["methods"]
    aggregates = {name: {metric: float(np.mean([r["methods"][name][metric] for r in rows]))
                         for metric in ("ser", "mse", "public_phase_oracle_ser", "oracle_no_ici_ser",
                                        "oracle_no_isi_ser", "oracle_no_noise_ser")}
                  for name in methods}
    return dict(seed=seed, scene=scene.name, selected_frame=j, aggregates=aggregates, frames=rows)


def main():
    h = historic
    torch.set_num_threads(1)
    up = load_upstream()
    structure = up.Structure(n=h.N, cp=h.CP, active=h.ACTIVE)
    pulses = {name: up.Pulse(coefficients=h.WINDOWS[name]) for name in h.NAMES}
    pilot = up.transmit(up.qpsk(np.random.default_rng(h.PILOT_SEED), h.PILOT_BLOCKS, structure),
                        structure, pulses["cp"])
    scenes = h.prepare_scenes(up, structure, pulses, pilot)
    a = np.kron(np.eye(h.BLOCKS), up.receiver_matrix(structure, pulses["cp"]))
    dictionary = h.Dictionary()
    model = h.Hypernetwork(dictionary.valid).eval()
    model.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True)["state_dict"])
    source = json.loads(LEGACY.read_text())
    ROOT.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for seed in SEEDS:
            old = next(row for row in source["heldout_realizations"] if row["channel_seed"] == seed)
            scene = next(scene for scene in scenes if scene.name == old["scene"])
            result = run_seed(up, structure, pulses, pilot, scene, seed, dictionary, model,
                              a, h.NOISE_VARIANCE)
            counts = {method: sum(row["methods"][method]["symbol_errors"] for row in result["frames"])
                      for method in ("online", "mlp")}
            result["historical_counts_match"] = all(counts[k] == old["symbol_errors"][k] for k in counts)
            result["replayed_errors"] = counts
            path = ROOT / f"v1-{seed}.json"
            path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            print(seed, counts, result["historical_counts_match"], flush=True)
            if not result["historical_counts_match"]:
                raise RuntimeError(f"Historical V1 replay differs for seed {seed}")


if __name__ == "__main__":
    main()
