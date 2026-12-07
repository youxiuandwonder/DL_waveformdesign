"""Preregistered P2 transmitter-window and K=4 equalizer CPU pilot."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn

from .link import TimeDomainLink, load_upstream, make_openntn
from .operators import rx_shift_basis, rx_shift_offsets
from .resource_scan import (
    ACTIVE, BLOCKS, CP, N, NOISE_VARIANCE, SAMPLE_COUNT, SAMPLE_RATE_HZ,
    SCENARIOS, SYMBOL_COUNT, WINDOWS, error_count,
)

NAMES = ("cp", "cos1_neg_010")
K = 4
PILOT_BLOCKS = 6
PILOT_COUNT = PILOT_BLOCKS * (N + CP)
GUARD = 20
PAYLOAD_START = 2 * GUARD + PILOT_COUNT
STRIDE = PAYLOAD_START + SAMPLE_COUNT + GUARD
FRAMES = 32
PILOT_SEED, MODEL_SEED, BATCH_SEED = 610010, 610020, 610021
SPLITS = (12, 4, 8)
LAG_BOUNDS = ((-6, 7), (-6, 7), (-6, 20), (-6, 20))
MAX_LAGS = max(last - first + 1 for first, last in LAG_BOUNDS)
BOOTSTRAPS = 10_000
SER_GATE = 0.01
STALE_FRAMES = 12
EPOCHS = 160
BATCH_SIZE = 128
METHODS = ("online", "mlp", "hybrid")
TOLERANCE = 1e-10
ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class PilotEstimate:
    taps: np.ndarray
    payload_phase: complex


@dataclass(frozen=True)
class Scene:
    index: int
    name: str
    doppler: float
    delay: float
    lags: np.ndarray
    pilot_inverse: np.ndarray
    effective_atoms: np.ndarray

    @property
    def omega(self):
        return 2 * np.pi * self.doppler / SAMPLE_RATE_HZ

    def features(self, estimate):
        taps = np.pad(estimate.taps, (0, MAX_LAGS - len(estimate.taps)))
        return np.r_[taps.real, taps.imag, self.doppler / 12000, len(self.lags) == MAX_LAGS]


class Dictionary:
    def __init__(self):
        self.atoms = rx_shift_basis(BLOCKS, ACTIVE)[:K].astype(bool)
        counts = self.atoms.sum(axis=2)
        if counts.max() != 1 or self.atoms.sum(axis=0).max() != 1:
            raise RuntimeError("Dictionary supports must be one-hot and disjoint within each row")
        self.valid = counts > 0
        self.cols = np.where(self.valid, self.atoms.argmax(axis=2), SYMBOL_COUNT).T
        self.valid_atoms, self.valid_rows = np.nonzero(self.valid)
        self.valid_cols = self.cols[self.valid_rows, self.valid_atoms]
        self.rows = np.arange(SYMBOL_COUNT)

    def solve(self, effective, noise_cov):
        covariance = effective @ effective.conj().T + noise_cov
        # The padded observation is independent, so absent boundary slots solve to zero.
        padded_cov = np.pad(covariance, 1)[1:, 1:]
        padded_cov[-1, -1] = 1
        padded_effective = np.pad(effective, ((0, 1), (0, 0)))
        local_cov = padded_cov[self.cols[:, :, None], self.cols[:, None, :]].copy()
        absent = self.cols == SYMBOL_COUNT
        # A row may have more than one absent slot. Keep the dummy block diagonal.
        local_cov *= ~(absent[:, :, None] & absent[:, None, :])
        local_cov[:, np.arange(K), np.arange(K)] += absent
        cross = padded_effective[self.cols, self.rows[:, None]]
        solution = np.linalg.solve(local_cov, cross[..., None])[..., 0]
        mse = 1 - np.vdot(cross, solution).real / SYMBOL_COUNT
        return float(mse), solution.conj().T

    def assemble(self, coefficients):
        if coefficients.shape != self.valid.shape or not np.isfinite(coefficients).all():
            raise RuntimeError("Expected finite complex coefficients for the fixed K=4 dictionary")
        matrix = np.zeros((SYMBOL_COUNT, SYMBOL_COUNT), dtype=complex)
        matrix[self.valid_rows, self.valid_cols] = coefficients[self.valid_atoms, self.valid_rows]
        return matrix

    def recover(self, matrix):
        coefficients = np.zeros(self.valid.shape, dtype=complex)
        coefficients[self.valid_atoms, self.valid_rows] = matrix[self.valid_rows, self.valid_cols]
        return coefficients


class Hypernetwork(nn.Module):
    def __init__(self, valid):
        super().__init__()
        input_size = 2 * MAX_LAGS + 2
        self.register_buffer("mean", torch.zeros(input_size))
        self.register_buffer("scale", torch.ones(input_size))
        self.register_buffer("valid", torch.as_tensor(valid))
        self.layers = nn.Sequential(
            nn.Linear(input_size, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(),
            nn.Linear(128, len(NAMES) * (1 + K * SYMBOL_COUNT * 2)),
        )

    def forward(self, features):
        outputs = self.layers((features - self.mean) / self.scale)
        logits = outputs[:, : len(NAMES)]
        coefficients = outputs[:, len(NAMES):].reshape(-1, len(NAMES), K, SYMBOL_COUNT, 2)
        return logits, coefficients * self.valid[None, None, :, :, None]


def extract_window(upstream, samples, channel, start, count):
    return upstream.sample_window(samples, channel.first_lag, int(start), count)


def seed_for(scene, stage, draw):
    return 620_000 + 1000 * scene.index + 100 * stage + draw


def complex_noise(rng, shape):
    return np.sqrt(NOISE_VARIANCE / 2) * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


def check_isolation(scene):
    pilot = (GUARD, GUARD + PILOT_COUNT)
    payload = (PAYLOAD_START, PAYLOAD_START + SAMPLE_COUNT)
    reach = {}
    for name, (begin, end), excluded in (
        ("pilot", pilot, payload), ("payload", payload, pilot),
    ):
        dependencies = (int(begin - scene.lags[-1]), int(end - scene.lags[0]))
        if not (0 <= dependencies[0] < dependencies[1] <= STRIDE and
                (dependencies[1] <= excluded[0] or dependencies[0] >= excluded[1])):
            raise RuntimeError(f"{scene.name} {name} depends on excluded transmit samples")
        reach[name] = dependencies
    if GUARD < max(abs(scene.lags)):
        raise RuntimeError("Protection interval is smaller than the signed delay extent")
    return reach


def prepare_scenes(upstream, structure, pulses, pilot):
    scenes = []
    for index, (name, (doppler, delay)) in enumerate(SCENARIOS.items()):
        first, last = LAG_BOUNDS[index]
        lags = np.arange(first, last + 1)
        sources = np.arange(PILOT_COUNT)[:, None] - lags
        design = np.where((sources >= 0) & (sources < PILOT_COUNT),
                          pilot[np.clip(sources, 0, PILOT_COUNT - 1)], 0)
        if np.linalg.matrix_rank(design) != len(lags):
            raise RuntimeError(f"Pilot design is rank deficient for {name}")
        inverse = np.linalg.pinv(design)
        relative_times = np.arange(first, SAMPLE_COUNT + last)
        phase = np.exp(2j * np.pi * doppler * relative_times / SAMPLE_RATE_HZ)
        effective_atoms = []
        for name_tx in NAMES:
            window_atoms = []
            for direction in np.eye(len(lags)):
                channel = upstream.OpenNTNChannel(
                    phase[:, None] * direction, first, np.array([]), {}, {},
                )
                link = TimeDomainLink(upstream, structure, pulses[name_tx], pulses["cp"], BLOCKS, channel)
                window_atoms.append(link.effective_matrix())
            effective_atoms.append(window_atoms)
        scene = Scene(index, name, doppler, delay, lags, inverse, np.asarray(effective_atoms))
        check_isolation(scene)
        scenes.append(scene)
    return scenes


def estimate_pilot(scene, samples, start):
    rotated = samples * np.exp(-1j * scene.omega * (start + np.arange(PILOT_COUNT)))
    taps = scene.pilot_inverse @ rotated
    anchor = taps[np.argmax(abs(taps))]
    phase = anchor / abs(anchor) if abs(anchor) > 0 else 1 + 0j
    return PilotEstimate(taps * phase.conjugate(), phase * np.exp(1j * scene.omega * (start - GUARD + PAYLOAD_START)))


def fit_candidate(scene, estimate, dictionary, noise_cov, index):
    effective = np.einsum("l,lij->ij", estimate.taps, scene.effective_atoms[index])
    return dictionary.solve(effective, noise_cov)


def all_candidates(scene, estimate, dictionary, noise_cov):
    fits = [fit_candidate(scene, estimate, dictionary, noise_cov, index) for index in range(len(NAMES))]
    return np.argmin([fit[0] for fit in fits]).item(), np.stack([fit[1] for fit in fits])


def check_teacher(scene, observation, dictionary, noise_cov, upstream, structure, pulses):
    """Cross-check every supported row with explicit matrix prediction and local normal equations."""
    first, last = int(scene.lags[0]), int(scene.lags[-1])
    times = np.arange(first, SAMPLE_COUNT + last)
    taps = np.exp(1j * scene.omega * times[:, None]) * observation.taps
    channel = upstream.OpenNTNChannel(taps, first, np.array([]), {}, {})
    residual = 0.0
    for index, name in enumerate(NAMES):
        link = TimeDomainLink(upstream, structure, pulses[name], pulses["cp"], BLOCKS, channel)
        explicit = link.rx_matrix() @ link.channel_matrix() @ link.tx_matrix()
        mapped = np.einsum("l,lij->ij", observation.taps, scene.effective_atoms[index])
        mse, weights = fit_candidate(scene, observation, dictionary, noise_cov, index)
        matrix = dictionary.assemble(weights)
        reference = np.zeros_like(matrix)
        covariance = explicit @ explicit.conj().T + noise_cov
        for row, active_slots in enumerate(dictionary.valid.T):
            cols = dictionary.cols[row, active_slots]
            reference[row, cols] = np.linalg.solve(covariance[np.ix_(cols, cols)], explicit[cols, row]).conj()
        direct_mse = (np.linalg.norm(matrix @ explicit - np.eye(SYMBOL_COUNT), "fro") ** 2 +
                      np.trace(matrix @ noise_cov @ matrix.conj().T).real) / SYMBOL_COUNT
        residual = max(residual, abs(mse - direct_mse), np.max(abs(explicit - mapped)),
                       np.max(abs(matrix - reference)), np.max(abs(weights - dictionary.recover(matrix))))
    if residual > TOLERANCE:
        raise RuntimeError(f"Analytic dictionary teacher failed its reference check: {residual}")
    return float(residual)


def realize(upstream, structure, pulses, scene, seed, pilot, openntn_python, score_payload):
    channel = make_openntn(
        upstream, FRAMES * STRIDE, seed=seed, sample_rate_hz=SAMPLE_RATE_HZ, model="A",
        satellite_doppler_hz=scene.doppler, delay_spread_s=scene.delay,
        terminal_speed_mps=0, openntn_python=openntn_python,
    )
    if not np.array_equal(scene.lags, channel.first_lag + np.arange(channel.taps.shape[1])):
        raise RuntimeError(f"Actual signed delay support disagrees with the registered range for {scene.name}")
    pilot_noise = complex_noise(np.random.default_rng(seed + 10_000), (FRAMES, PILOT_COUNT))
    symbols = upstream.qpsk(np.random.default_rng(seed + 20_000), FRAMES * BLOCKS, structure)
    symbols = symbols.reshape(FRAMES, SYMBOL_COUNT)
    pilot_only = np.zeros((FRAMES, STRIDE), dtype=complex)
    pilot_only[:, GUARD:GUARD + PILOT_COUNT] = pilot
    pilot_reference = channel.apply(pilot_only.ravel())
    observed_pilot = np.stack([
        extract_window(upstream, pilot_reference, channel, item * STRIDE + GUARD, PILOT_COUNT)
        for item in range(FRAMES)
    ])
    noise = complex_noise(np.random.default_rng(seed + 30_000), (FRAMES, SAMPLE_COUNT)) if score_payload else None
    observed_payload = {}
    pilot_residual = payload_residual = 0.0
    for name in NAMES if score_payload else ("cp",):
        full = pilot_only.copy()
        full[:, PAYLOAD_START:PAYLOAD_START + SAMPLE_COUNT] = upstream.transmit(
            symbols.reshape(-1, len(ACTIVE)), structure, pulses[name],
        ).reshape(FRAMES, SAMPLE_COUNT)
        received = channel.apply(full.ravel())
        for item in range(FRAMES):
            start = item * STRIDE + GUARD
            rx_pilot = extract_window(upstream, received, channel, start, PILOT_COUNT)
            pilot_residual = max(pilot_residual, np.max(abs(rx_pilot - observed_pilot[item])))
            if name == "cp":
                observed_pilot[item] = rx_pilot
        if not score_payload:
            continue
        observed = []
        for item in range(FRAMES):
            start = item * STRIDE + PAYLOAD_START
            # Local tap row zero is absolute output time start + first_lag.
            size = SAMPLE_COUNT + len(scene.lags) - 1
            local = upstream.OpenNTNChannel(
                channel.taps[start:start + size], channel.first_lag,
                channel.path_delays_s, channel.parameters, channel.source,
            )
            link = TimeDomainLink(upstream, structure, pulses[name], pulses["cp"], BLOCKS, local)
            isolated = link.forward(symbols[item], noise=noise[item])
            rx_payload = extract_window(upstream, received, channel, start, SAMPLE_COUNT)
            complete = upstream.receive(rx_payload + noise[item], BLOCKS, structure, pulses["cp"]).ravel()
            payload_residual = max(payload_residual, np.max(abs(complete - isolated)))
            observed.append(isolated)
        observed_payload[name] = np.asarray(observed)
    if max(pilot_residual, payload_residual) > TOLERANCE:
        raise RuntimeError("Full time-domain propagation disagrees with an isolated window")
    estimates = [
        estimate_pilot(scene, observed_pilot[item] + pilot_noise[item], item * STRIDE + GUARD)
        for item in range(FRAMES)
    ]
    record = {
        "scene": scene.name, "channel_seed": seed,
        "pilot_noise_seed": seed + 10_000, "payload_qpsk_seed": seed + 20_000,
        "payload_noise_seed": seed + 30_000 if score_payload else None,
        "first_lag": int(scene.lags[0]), "last_lag": int(scene.lags[-1]),
        "absolute_payload_sample_starts": [item * STRIDE + PAYLOAD_START for item in range(FRAMES)],
        "parameters": channel.parameters, "source": channel.source,
        "tap_sha256_complex128_le_c_order": sha256(np.asarray(channel.taps, dtype="<c16", order="C").tobytes()).hexdigest(),
        "pilot_window_isolation_max_error": float(pilot_residual),
        "payload_window_isolation_max_error": float(payload_residual) if score_payload else None,
    }
    return estimates, observed_payload, symbols if score_payload else None, record


def generate(upstream, structure, pulses, scenes, stage, pilot, openntn_python, workers):
    tasks = [(scene, seed_for(scene, stage, draw)) for scene in scenes for draw in range(SPLITS[stage])]

    def worker(task):
        scene, seed = task
        result = realize(upstream, structure, pulses, scene, seed, pilot, openntn_python, stage == 2)
        return scene, *result

    label = ("train", "validation", "heldout")[stage]
    print(f"{label}: generating {len(tasks)} independent OpenNTN channels with {workers} worker(s)", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for count, result in enumerate(pool.map(worker, tasks), 1):
            if count % SPLITS[stage] == 0:
                print(f"{label}: completed {count}/{len(tasks)} channels", flush=True)
            yield result


def training_data(records, dictionary, noise_cov, upstream, structure, pulses):
    features, labels, targets, evidence = [], [], [], []
    for scene, estimates, _, _, record in records:
        record["analytic_teacher_max_error"] = check_teacher(
            scene, estimates[0], dictionary, noise_cov, upstream, structure, pulses,
        )
        evidence.append(record)
        for estimate in estimates:
            index, coeff = all_candidates(scene, estimate, dictionary, noise_cov)
            features.append(scene.features(estimate))
            labels.append(index)
            targets.append(np.stack((coeff.real, coeff.imag), axis=-1))
    tensors = (torch.tensor(np.asarray(features), dtype=torch.float32), torch.tensor(labels),
               torch.tensor(np.asarray(targets), dtype=torch.float32))
    return tensors, evidence


def loss(model, batch):
    features, labels, targets = batch
    logits, coefficients = model(features)
    regression = (coefficients[:, :, model.valid, :] - targets[:, :, model.valid, :]).square().mean()
    return regression + 0.1 * nn.functional.cross_entropy(logits, labels)


def train(model, training, validation, checkpoint):
    model.mean.copy_(training[0].mean(dim=0))
    model.scale.copy_(training[0].std(dim=0, unbiased=False).clamp_min(1e-6))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    order = torch.Generator().manual_seed(BATCH_SEED)
    best_loss = float("inf")
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for indices in torch.randperm(len(training[0]), generator=order).split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss(model, tuple(values[indices] for values in training)).backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            validation_loss = float(loss(model, validation))
        history.append(validation_loss)
        if not np.isfinite(validation_loss):
            raise RuntimeError("Validation loss is nonfinite")
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if epoch == 1 or epoch % 40 == 0:
            print(f"epoch {epoch}/{EPOCHS}: validation loss {validation_loss:.6f}", flush=True)
    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "epoch": best_epoch, "window_names": list(NAMES)}, checkpoint)
    reloaded = Hypernetwork(model.valid.numpy()).eval()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    reloaded.load_state_dict(saved["state_dict"])
    with torch.inference_mode():
        expected, actual = model(validation[0]), reloaded(validation[0])
        if not all(torch.equal(left, right) for left, right in zip(expected, actual)):
            raise RuntimeError("Reloaded checkpoint disagrees with frozen validation outputs")
        accuracy = (actual[0].argmax(dim=1) == validation[1]).float().mean().item()
    print(f"frozen and reloaded epoch {best_epoch}, validation loss {best_loss:.6f}", flush=True)
    return reloaded, {
        "best_epoch": best_epoch, "validation_loss": best_loss, "checkpoint_reload_exact": True,
        "validation_window_accuracy": accuracy, "validation_loss_by_epoch": history,
        "training_examples": len(training[0]), "validation_examples": len(validation[0]),
        "training_window_counts": dict(zip(NAMES, torch.bincount(training[1], minlength=len(NAMES)).tolist())),
        "validation_window_counts": dict(zip(NAMES, torch.bincount(validation[1], minlength=len(NAMES)).tolist())),
    }


def online(scene, estimate, dictionary, noise_cov):
    index, weights = all_candidates(scene, estimate, dictionary, noise_cov)
    return index, dictionary.assemble(weights[index] * estimate.payload_phase.conjugate())


def model_output(model, scene, estimate):
    inputs = torch.as_tensor(scene.features(estimate), dtype=torch.float32).unsqueeze(0)
    logits, coefficients = model(inputs)
    if not torch.isfinite(logits).all():
        raise RuntimeError("MLP emitted nonfinite window logits")
    index = logits.argmax(dim=1).item()
    selected = coefficients[0, index].numpy()
    return index, selected[..., 0] + 1j * selected[..., 1]


def score_channel(model, dictionary, noise_cov, scene, estimates, observations, symbols, record):
    errors = dict.fromkeys(METHODS, 0)
    cases = {method: dict.fromkeys(NAMES, 0) for method in METHODS}
    duration = {method: [] for method in METHODS}
    max_off_support = dict.fromkeys(METHODS, 0.0)
    matches = 0
    stale_errors = dict.fromkeys(METHODS, 0)
    fresh_overlap_errors = dict.fromkeys(METHODS, 0)
    lag_phase = np.exp(1j * scene.omega * STALE_FRAMES * STRIDE)
    for item, estimate in enumerate(estimates):
        def learned():
            index, coefficients = model_output(model, scene, estimate)
            return index, dictionary.assemble(coefficients * estimate.payload_phase.conjugate())

        def hybrid():
            index, _ = model_output(model, scene, estimate)
            _, weights = fit_candidate(scene, estimate, dictionary, noise_cov, index)
            return index, dictionary.assemble(weights * estimate.payload_phase.conjugate())

        methods = (lambda: online(scene, estimate, dictionary, noise_cov), learned, hybrid)
        results = {}
        # Warm up the exact single-instance code, excluding propagation and the common pilot LS.
        if item == 0:
            for call in methods:
                call()
        timing_offset = (record["channel_seed"] + item) % len(METHODS)
        for order in range(len(METHODS)):
            index = (timing_offset + order) % len(METHODS)
            method = METHODS[index]
            start = perf_counter_ns()
            results[method] = methods[index]()
            duration[method].append((perf_counter_ns() - start) / 1000)
        matches += results["online"][0] == results["mlp"][0]
        for method, (index, equalizer) in results.items():
            name = NAMES[index]
            cases[method][name] += 1
            restored = dictionary.assemble(dictionary.recover(equalizer))
            max_off_support[method] = max(max_off_support[method], np.max(abs(equalizer - restored)))
            detected = equalizer @ observations[name][item]
            count = error_count(detected, symbols[item])
            errors[method] += count
            if item >= STALE_FRAMES:
                fresh_overlap_errors[method] += count
        if item >= STALE_FRAMES:
            earlier = estimates[item - STALE_FRAMES]
            estimate = PilotEstimate(earlier.taps, earlier.payload_phase * lag_phase)
            for method, call in zip(METHODS, methods):
                index, equalizer = call()
                detected = equalizer @ observations[NAMES[index]][item]
                stale_errors[method] += error_count(detected, symbols[item])
    feasible = all(value == 0 for value in max_off_support.values())
    return {
        **record, "symbols_per_method": int(symbols.size), "symbol_errors": errors,
        "window_counts": cases, "mlp_online_window_matches": int(matches),
        "selection_latency_us": duration, "all_outputs_feasible": feasible,
        "max_off_dictionary_support": max_off_support,
        "stale_pilot_diagnostic": {
            "symbols_per_method": int(symbols[STALE_FRAMES:].size),
            "stale_symbol_errors": stale_errors, "fresh_overlap_symbol_errors": fresh_overlap_errors,
        },
    }


def summarize(scenes, heldout):
    summaries = {}
    for scene in scenes:
        channels = [row for row in heldout if row["scene"] == scene.name]
        rng = np.random.default_rng(610030 + scene.index)
        sample = rng.integers(0, len(channels), (BOOTSTRAPS, len(channels)))
        symbols = np.asarray([row["symbols_per_method"] for row in channels])
        ser = {method: np.asarray([row["symbol_errors"][method] for row in channels]) / symbols for method in METHODS}
        comparison = {}
        for method in ("mlp", "hybrid"):
            delta = ser[method] - ser["online"]
            interval = np.quantile(delta[sample].mean(axis=1), [0.025, 0.975])
            comparison[method] = {
                "mean_excess_ser": float(delta.mean()), "excess_ser_by_channel": delta.tolist(),
                "paired_channel_bootstrap_95_interval": interval.tolist(),
            }
        feasible = all(row["all_outputs_feasible"] for row in channels)
        latency = {}
        for method in METHODS:
            times = np.concatenate([row["selection_latency_us"][method] for row in channels])
            latency[method] = {"median": float(np.median(times)), "p95": float(np.quantile(times, 0.95))}
        diagnostic = [row["stale_pilot_diagnostic"] for row in channels]
        overlap_symbols = sum(row["symbols_per_method"] for row in diagnostic)
        stale_ser = {method: sum(row["stale_symbol_errors"][method] for row in diagnostic) / overlap_symbols
                     for method in METHODS}
        fresh_ser = {method: sum(row["fresh_overlap_symbol_errors"][method] for row in diagnostic) / overlap_symbols
                     for method in METHODS}
        summaries[scene.name] = {
            "stale_pilot_diagnostic": {
                "age_difference_samples": STALE_FRAMES * STRIDE,
                "age_difference_ms": 1000 * STALE_FRAMES * STRIDE / SAMPLE_RATE_HZ,
                "symbols_per_method": overlap_symbols, "stale_ser": stale_ser, "fresh_overlap_ser": fresh_ser,
            },
            "independent_channels": len(channels), "symbols_per_method": int(symbols.sum()),
            "ser": {method: float(values.mean()) for method, values in ser.items()},
            "symbol_errors": {method: sum(row["symbol_errors"][method] for row in channels) for method in METHODS},
            "window_counts": {method: {name: sum(row["window_counts"][method][name] for row in channels)
                                       for name in NAMES} for method in METHODS},
            "mlp_online_window_agreement": sum(row["mlp_online_window_matches"] for row in channels) / (FRAMES * len(channels)),
            "paired_against_online": comparison, "single_instance_selection_latency_us": latency,
            "all_outputs_feasible": feasible, "passes_primary_gate": feasible and comparison["mlp"]["mean_excess_ser"] <= SER_GATE,
        }
    return summaries


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run(upstream, openntn_python, workers):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(MODEL_SEED)
    resource_path = ROOT / "results/ntn-resource-scan.json"
    resource = json.loads(resource_path.read_text(encoding="utf-8"))
    if resource["provenance"]["waveform_design_revision"] != upstream.revision:
        raise RuntimeError("P0 resource qualification must use the same pinned upstream")
    qualified = {}
    for name in NAMES:
        entry = resource["resource_screen"][name]
        if not entry["eligible"] or not all(entry["checks"].values()) or tuple(entry["coefficients"]) != WINDOWS[name]:
            raise RuntimeError(f"P0 resource result does not qualify exact window {name}")
        qualified[name] = entry
    structure = upstream.Structure(n=N, cp=CP, active=ACTIVE)
    pulses = {name: upstream.Pulse(coefficients=WINDOWS[name]) for name in NAMES}
    pilot_symbols = upstream.qpsk(np.random.default_rng(PILOT_SEED), PILOT_BLOCKS, structure)
    pilot = upstream.transmit(pilot_symbols, structure, pulses["cp"])
    receiver = np.kron(np.eye(BLOCKS), upstream.receiver_matrix(structure, pulses["cp"]))
    noise_cov = NOISE_VARIANCE * receiver @ receiver.conj().T
    dictionary = Dictionary()
    scenes = prepare_scenes(upstream, structure, pulses, pilot)
    sets, evidence = [], {}
    for stage, label in enumerate(("train", "validation")):
        generators = generate(upstream, structure, pulses, scenes, stage, pilot, openntn_python, workers)
        tensors, evidence[label] = training_data(generators, dictionary, noise_cov, upstream, structure, pulses)
        sets.append(tensors)
    checkpoint = ROOT / "results/ntn-hypernetwork.pt"
    model, training = train(Hypernetwork(dictionary.valid), *sets, checkpoint)
    training["checkpoint_sha256"] = digest(checkpoint)
    with torch.inference_mode():
        heldout = [score_channel(model, dictionary, noise_cov, *result) for result in
                   generate(upstream, structure, pulses, scenes, 2, pilot, openntn_python, workers)]
    summaries = summarize(scenes, heldout)
    protocol = ROOT / "docs/ntn-p2-protocol.md"
    return {
        "protocol": str(protocol.relative_to(ROOT)),
        "provenance": {
            "upstream_revision": upstream.revision, "numpy": np.__version__, "torch": str(torch.__version__),
            "torch_cpu_threads": torch.get_num_threads(), "openntn_workers": workers,
            "protocol_sha256": digest(protocol), "implementation_sha256": digest(Path(__file__)),
            "link_sha256": digest(Path(__file__).with_name("link.py")),
            "dictionary_sha256": digest(Path(__file__).with_name("operators.py")),
            "p0_resource_sha256": digest(resource_path),
        },
        "configuration": {
            "n": N, "cp": CP, "active": ACTIVE, "payload_blocks": BLOCKS, "sample_rate_hz": SAMPLE_RATE_HZ,
            "complex_time_noise_variance": NOISE_VARIANCE, "pilot_seed": PILOT_SEED,
            "model_seed": MODEL_SEED, "batch_seed": BATCH_SEED, "pilot_samples": PILOT_COUNT,
            "guard_samples_each": GUARD, "payload_samples": SAMPLE_COUNT, "frame_stride_samples": STRIDE,
            "overhead_samples_per_frame": STRIDE - SAMPLE_COUNT, "overhead_fraction": 1 - SAMPLE_COUNT / STRIDE,
            "frames_per_realization": FRAMES, "realizations_per_scene_train_validation_heldout": SPLITS,
            "windows": qualified, "k": K, "dictionary_offsets": rx_shift_offsets(BLOCKS, ACTIVE)[:K],
            "pilot_payload_tx_dependency_intervals_by_scene": {scene.name: check_isolation(scene) for scene in scenes},
            "primary_gate_max_per_scene_mean_excess_ser": SER_GATE, "bootstrap_draws": BOOTSTRAPS,
        },
        "training": training, "training_realizations": evidence,
        "heldout_realizations": heldout, "heldout_summaries": summaries,
        "primary_gate_passed": all(summary["passes_primary_gate"] for summary in summaries.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-root", type=Path)
    parser.add_argument("--openntn-python", type=Path)
    parser.add_argument("--workers", choices=(1, 2), default=1, type=int)
    args = parser.parse_args()
    result = run(load_upstream(args.upstream_root), args.openntn_python, args.workers)
    output = ROOT / "results/ntn-hypernetwork.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {output}; primary gate passed: {result['primary_gate_passed']}", flush=True)


if __name__ == "__main__":
    main()
