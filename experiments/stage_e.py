"""Train and evaluate a beam hypernetwork with imperfect CSI and a fixed DFT subspace."""

import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .stage_b import qpsk_ser
    from .structured_channel import FAMILIES, OBSERVATION_VARIANCE, dft_basis, draw_channels, observe_channels
else:
    from stage_b import qpsk_ser
    from structured_channel import FAMILIES, OBSERVATION_VARIANCE, dft_basis, draw_channels, observe_channels

RESULTS = Path(__file__).resolve().parents[1] / "results"
MODEL_PATH = RESULTS / "stage-e-model.pt"
REPORT_PATH = RESULTS / "stage-e.json"
FIT_FAMILIES = ("two_mode", "shifted")
TRAIN_SEED, TRAIN_COUNT = 7101, 8192
VALIDATION_SEED, VALIDATION_COUNT = 7102, 1024
HOLDOUT_SEEDS, HOLDOUT_COUNT = (7201, 7202, 7203, 7204), 1024
NOISE_SEED_OFFSET = 100000
SNR_DB = (-4, 0)
SER_TOLERANCE = 0.008
FEASIBILITY_TOLERANCE = 1e-6
MODEL_SEED = 7103
HIDDEN_WIDTH = 64
EPOCHS = 32
BATCH_SIZE = 256
LEARNING_RATE = 0.002


class BeamHypernetwork(nn.Module):
    """Score the four branches and generate a complex beam per branch with shared weights."""

    def __init__(self):
        super().__init__()
        self.row_net = nn.Sequential(
            nn.Linear(4, HIDDEN_WIDTH), nn.GELU(),
            nn.Linear(HIDDEN_WIDTH, HIDDEN_WIDTH), nn.GELU(),
            nn.Linear(HIDDEN_WIDTH, 5),
        )

    def forward(self, rows):
        output = self.row_net(rows)
        return output[..., 0], F.normalize(output[..., 1:], dim=-1)


def load_model(path=None):
    """Load the Stage E checkpoint as an eval-mode CPU module."""
    checkpoint = torch.load(MODEL_PATH if path is None else path, map_location="cpu", weights_only=True)
    model = BeamHypernetwork()
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


def projected_features(projected):
    return torch.from_numpy(np.concatenate((projected.real, projected.imag), axis=-1).astype(np.float32))


def normalize_beam(beam):
    power = np.linalg.norm(beam, axis=-1)
    normalized = beam / np.where(power > 0, power, 1.0)[..., None]
    normalized[..., 0] = np.where(power > 0, normalized[..., 0], 1.0)
    return normalized


@torch.inference_mode()
def predict_projected(model, projected):
    score, beam = model(projected_features(projected))
    receive = score.argmax(dim=1)
    selected = beam[torch.arange(len(receive)), receive].numpy().astype(np.float64)
    return normalize_beam(selected[:, :2] + 1j * selected[:, 2:]), receive.numpy()


def predict_numpy(model, h_observed, snr_db=None):
    """Map observed physical CSI of shape (N, 4, 4) or (4, 4) to K=2 beams and indices.

    The coefficients use the first two DFT columns. The predictor uses the same
    beam and index at both SNRs, as does the projected matched-filter teacher.
    """
    observed = np.asarray(h_observed, dtype=np.complex128)
    single = observed.ndim == 2
    if single:
        observed = observed[None, :, :]
    if observed.ndim != 3 or observed.shape[1:] != (4, 4):
        raise ValueError(f"observed CSI must have shape (N, 4, 4) or (4, 4), got {observed.shape}")
    beam, receive = predict_projected(model, observed @ dft_basis()[:, :2])
    return (beam[0], receive[0]) if single else (beam, receive)


def draw_pair(seed, family, count):
    channels = draw_channels(seed, family, count)
    noise_seed = np.random.SeedSequence([seed + NOISE_SEED_OFFSET, FAMILIES.index(family)])
    return channels, observe_channels(channels, noise_seed)


def projected_teacher(projected):
    row_powers = np.sum(np.abs(projected) ** 2, axis=-1)
    receive = row_powers.argmax(axis=1)
    candidates = normalize_beam(projected.conj())
    return row_powers, candidates, receive


def selected_response(projected, beam, receive):
    return np.einsum("nk,nk->n", projected[np.arange(len(receive)), receive], beam)


def observed_phase_ser(response, estimated_response, snr_db):
    """Exact QPSK SER with a hard decision after observed-phase correction."""
    rotated = response * np.exp(-1j * np.angle(estimated_response))
    scale = 10 ** (snr_db / 20)
    margin_plus = rotated.real + rotated.imag
    margin_minus = rotated.real - rotated.imag
    return 1 - ndtr(scale * margin_plus) * ndtr(scale * margin_minus)


def fit_inputs(seed, count, basis):
    observations = [draw_pair(seed, family, count)[1] for family in FIT_FAMILIES]
    return np.concatenate(observations) @ basis


def fit_model(basis):
    torch.manual_seed(MODEL_SEED)
    generator = torch.Generator().manual_seed(MODEL_SEED)
    model = BeamHypernetwork()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=0.0002)
    projected = fit_inputs(TRAIN_SEED, TRAIN_COUNT, basis)
    rows = projected_features(projected)
    teacher_powers, teacher_beams, _ = projected_teacher(projected)
    score_targets = torch.from_numpy(np.log1p(teacher_powers).astype(np.float32))
    beam_targets = projected_features(teacher_beams)

    validation = fit_inputs(VALIDATION_SEED, VALIDATION_COUNT, basis)
    validation_teacher_gain = projected_teacher(validation)[0].max(axis=1)
    best_state, best_epoch, best_validation = None, 0, np.inf
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch in torch.randperm(len(rows), generator=generator).split(BATCH_SIZE):
            scores, beams = model(rows[batch])
            loss = F.mse_loss(scores, score_targets[batch]) + F.mse_loss(beams, beam_targets[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        scheduler.step()

        model.eval()
        beams, receive = predict_projected(model, validation)
        model_gain = np.abs(selected_response(validation, beams, receive)) ** 2
        validation_regret = float(np.mean([
            np.mean(qpsk_ser(model_gain, snr) - qpsk_ser(validation_teacher_gain, snr))
            for snr in SNR_DB
        ]))
        if validation_regret < best_validation:
            best_state = copy.deepcopy(model.state_dict())
            best_epoch, best_validation = epoch, validation_regret
        train_loss = total_loss / len(rows)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "validation_observed_ser_excess": validation_regret})
        print(f"epoch {epoch:02d}/{EPOCHS}  loss={train_loss:.8f}  "
              f"validation_observed_ser_excess={validation_regret:.8f}", file=sys.stderr, flush=True)
    training = {
        "method": "AdamW with cosine annealing; equally weighted MSE on teacher row log1p-power and normalized complex matched-filter coefficients",
        "cpu_threads": 1,
        "model_seed": MODEL_SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "minimum_learning_rate": 0.0002,
        "families": FIT_FAMILIES,
        "train_seed": TRAIN_SEED,
        "train_channels_per_family": TRAIN_COUNT,
        "validation_seed": VALIDATION_SEED,
        "validation_channels_per_family": VALIDATION_COUNT,
        "selection_metric": "Mean QPSK SER excess over teacher on the observed validation channels, averaged over both SNRs",
        "selected_epoch": best_epoch,
        "selected_validation_observed_ser_excess": best_validation,
        "history": history,
    }
    return {"state_dict": best_state, "training": training}


def feasibility_residual(coefficients, receive, basis):
    beams = coefficients @ basis.T
    reconstructed = (beams @ basis.conj()) @ basis.T
    if not np.isfinite(beams).all() or not np.all((0 <= receive) & (receive < 4)):
        raise ValueError("Non-finite beam or receive index outside the physical array")
    return float(max(np.max(np.abs(np.linalg.norm(coefficients, axis=1) - 1)),
                     np.max(np.abs(np.linalg.norm(beams, axis=1) - 1)),
                     np.max(np.linalg.norm(beams - reconstructed, axis=1))))


def evaluate(model, training, basis):
    cells = []
    for family in FAMILIES:
        for seed in HOLDOUT_SEEDS:
            channels, observed = draw_pair(seed, family, HOLDOUT_COUNT)
            true_projected, observed_projected = channels @ basis, observed @ basis
            _, candidate_beams, teacher_rx = projected_teacher(observed_projected)
            teacher_beams = candidate_beams[np.arange(HOLDOUT_COUNT), teacher_rx]
            model_beams, model_rx = predict_numpy(model, observed)
            model_response = selected_response(true_projected, model_beams, model_rx)
            teacher_response = selected_response(true_projected, teacher_beams, teacher_rx)
            model_estimate = selected_response(observed_projected, model_beams, model_rx)
            teacher_estimate = selected_response(observed_projected, teacher_beams, teacher_rx)
            model_gain = np.abs(model_response) ** 2
            teacher_gain = np.abs(teacher_response) ** 2
            perfect_k2_gain = projected_teacher(true_projected)[0].max(axis=1)
            perfect_full_gain = np.sum(np.abs(channels) ** 2, axis=-1).max(axis=1)
            residual = feasibility_residual(model_beams, model_rx, basis)
            for snr in SNR_DB:
                model_ser = qpsk_ser(model_gain, snr)
                teacher_ser = qpsk_ser(teacher_gain, snr)
                excess = float(np.mean(model_ser - teacher_ser))
                cells.append({
                    "family": family,
                    "seed": seed,
                    "snr_db": snr,
                    "hypernetwork_ser": float(model_ser.mean()),
                    "same_observation_teacher_ser": float(teacher_ser.mean()),
                    "perfect_csi_k2_ser": float(qpsk_ser(perfect_k2_gain, snr).mean()),
                    "perfect_csi_full_ser": float(qpsk_ser(perfect_full_gain, snr).mean()),
                    "hypernetwork_observed_phase_ser": float(observed_phase_ser(model_response, model_estimate, snr).mean()),
                    "teacher_observed_phase_ser": float(observed_phase_ser(teacher_response, teacher_estimate, snr).mean()),
                    "mean_ser_excess": excess,
                    "teacher_receive_index_agreement": float(np.mean(model_rx == teacher_rx)),
                    "feasibility_residual": residual,
                    "passed": excess <= SER_TOLERANCE and residual <= FEASIBILITY_TOLERANCE,
                })
    return {
        "stage": "E",
        "passed": all(cell["passed"] for cell in cells),
        "checkpoint": str(MODEL_PATH.relative_to(RESULTS.parent)),
        "architecture": "Shared row MLP, 4 → 64 → 64 → 5, GELU, learned branch score and four real beam coordinates with unit normalization",
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "beam_subspace": {"basis": "physical unitary DFT", "zero_based_columns": [0, 1]},
        "noise": {"proper_complex_variance_per_entry": OBSERVATION_VARIANCE,
                  "seed_offset": NOISE_SEED_OFFSET,
                  "seed_derivation": "SeedSequence([channel_seed + seed_offset, family_index])",
                  "family_order": FAMILIES},
        "teacher": "Projected matched filter with exhaustive receive branch selection on the same observed CSI",
        "ser_method": "Exact coherent QPSK SER with true scalar receiver phase for the beam and branch chosen from each realized observation",
        "observed_phase_diagnostic": "Exact QPSK SER using the noisy scalar estimate for receiver phase correction, outside the E gate",
        "perfect_csi_references": "Analytical projected matched filtering in fixed DFT K2 and full-space matched filtering, each with exhaustive branch selection on true CSI",
        "holdout_seeds": HOLDOUT_SEEDS,
        "holdout_channels_per_seed_and_family": HOLDOUT_COUNT,
        "snr_db": SNR_DB,
        "maximum_allowed_mean_ser_excess": SER_TOLERANCE,
        "maximum_allowed_feasibility_residual": FEASIBILITY_TOLERANCE,
        "maximum_mean_ser_excess": max(cell["mean_ser_excess"] for cell in cells),
        "maximum_feasibility_residual": max(cell["feasibility_residual"] for cell in cells),
        "training": training,
        "cases": cells,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-only", action="store_true", help="Evaluate the checkpoint and print JSON without modifying files")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    basis = dft_basis()[:, :2]
    if not args.evaluate_only:
        checkpoint = fit_model(basis)
        torch.save(checkpoint, MODEL_PATH)
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    report = evaluate(load_model(), checkpoint["training"], basis)
    text = json.dumps(report, indent=2, allow_nan=False)
    if not args.evaluate_only:
        REPORT_PATH.write_text(text + "\n", encoding="utf-8")
    print(text)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
