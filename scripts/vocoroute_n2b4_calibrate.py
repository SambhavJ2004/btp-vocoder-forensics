"""Measure N2B.4 objective scales on the eight existing TRAIN-only reference WAVs."""

import argparse
import hashlib
import io
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from data.audio_io import read_native
from vocoroute import fine_tune_losses
from vocoroute.fine_tune import ANCHOR_RECEIPT, ANCHOR_WEIGHTS, load_anchor
from vocoroute.fine_tune_losses import (
    AuxiliaryWeights,
    objective,
    raw_magnitude_loss,
    spectral_consistency,
)
from vocoroute.overfit import N2B1_CORPUS
from vocoroute.pilot_diagnostics import PILOT_MANIFEST, pilot_config
from vocoroute.train_base import BaseTrainingModel
from vocoroute.training_config import TRAIN_ROLE
from vocoroute.training_data import load_manifest, sha256_file
from vocoroute.training_device import training_runtime
from vocoroute.vctk_prepare import load_overfit_manifest, write_json

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
TARGET_RATIO, MAX_RATIO = 0.10, 0.25


def _probe(model, samples):
    reference = model.frontend.analyze(samples)
    raw = model.backbone(model.frontend.condition(reference))
    audio = model.frontend.synthesize(raw, samples.shape[-1])
    existing = model.loss(audio, samples).total
    magnitude, linear, log = raw_magnitude_loss(raw, reference)
    consistency = spectral_consistency(raw, model.frontend.analyze(audio), reference)
    terms = {"existing": existing, "magnitude": magnitude, "consistency": consistency}
    gradients = {}
    for index, (key, loss) in enumerate(terms.items()):
        grads = torch.autograd.grad(
            loss, tuple(model.backbone.parameters()), retain_graph=index < 2,
        )
        gradients[key] = torch.cat([g.reshape(-1) for g in grads]).double()
    norms = {key: float(torch.linalg.vector_norm(grad)) for key, grad in gradients.items()}
    cosines = {}
    pairs = (("existing", "magnitude"), ("existing", "consistency"), ("magnitude", "consistency"))
    for left, right in pairs:
        denom = norms[left] * norms[right]
        cosines[f"{left}_vs_{right}"] = (
            float(torch.dot(gradients[left], gradients[right])) / denom if denom else None
        )
    values = {key: loss.item() for key, loss in terms.items()}
    if not all(map(math.isfinite, (*values.values(), *norms.values()))):
        raise ValueError("nonfinite calibration measurement")
    return {
        "loss": values, "raw_linear": linear.item(), "raw_log": log.item(),
        "gradient_l2": norms, "cosine": cosines,
        "samples": samples.shape[-1], "rms": samples.square().mean().sqrt().item(),
    }


def _coefficient(rows, name):
    ratios = [r["gradient_l2"][name] / r["gradient_l2"]["existing"] for r in rows]
    bound = min(TARGET_RATIO / median(ratios), MAX_RATIO / max(ratios))
    # Round down to six decimals so the pinned coefficient never exceeds the cap.
    coefficient = math.floor(bound * 1_000_000) / 1_000_000
    if coefficient <= 0:
        raise ValueError("auxiliary calibration did not yield a positive coefficient")
    return coefficient


def _timings(model, waves, weights):
    measurements = {arm: [] for arm in weights}
    # Rotate measured arm position on each example after one unmeasured warm-up per arm.
    for weight in weights.values():
        objective(model, waves[0], weight)[1].backward()
        model.zero_grad(set_to_none=True)
    names = list(weights)
    for i, wave in enumerate(waves * 3):
        shift = i % len(names)
        for arm in names[shift:] + names[:shift]:
            start = perf_counter()
            objective(model, wave, weights[arm])[1].backward()
            measurements[arm].append((perf_counter() - start) * 1000)
            model.zero_grad(set_to_none=True)
    return {arm: {"count": len(times), "median_ms": median(times), "measurements_ms": times}
            for arm, times in measurements.items()}


def calibrate():
    location = RUNS / "vocoroute-n2b0/record-f934882/metadata/n2b0-train-dev"
    pilot = load_manifest(location / "pilot/manifest.json", PILOT_MANIFEST)
    selection = load_overfit_manifest(location / "overfit", N2B1_CORPUS.selection_sha256)
    if selection.sha256 != PILOT_MANIFEST:
        raise ValueError("calibration selection does not pin the pilot manifest")
    train = {row.utterance_id: row for row in pilot.examples(TRAIN_ROLE)}
    source = RUNS / "vocoroute-n2b2/record-4251664/output/reference"
    checkpoint = RUNS / "vocoroute-n2b3/record-ba9373c/output/training/inference"
    backbone = load_anchor(checkpoint)
    model = BaseTrainingModel(pilot_config())
    model.backbone = backbone
    model.train()
    rows, quiet, waves = [], [], []
    for row in selection.examples(TRAIN_ROLE):
        uid = row.utterance_id
        if train.get(uid) != row:
            raise ValueError("calibration recording is outside the frozen pilot TRAIN subset")
        path = source / f"{uid}.wav"
        saved = path.read_bytes()
        if hashlib.sha256(saved).hexdigest() != row.prepared_sha256:
            raise ValueError(f"calibration recording digest differs: {uid}")
        wave, rate = read_native(io.BytesIO(saved))
        if rate != 22050 or wave.shape != (row.prepared_samples,):
            raise ValueError(f"calibration sample geometry differs: {uid}")
        tensor = torch.from_numpy(wave)
        waves.append(tensor)
        base = {"utterance_id": uid, "speaker_id": row.speaker_id, "sha256": row.prepared_sha256}
        rows.append({**base, **_probe(model, tensor.unsqueeze(0))})
        windows = tensor.unfold(0, 2048, 256)
        index = int(windows.square().mean(1).argmin())
        quiet.append({
            **base, "start_sample": index * 256, **_probe(model, windows[index:index + 1]),
        })
        print(f"Calibrated {uid}", flush=True)
    if len(rows) != 8 or len({r["speaker_id"] for r in rows}) != 8:
        raise ValueError("expected eight distinct frozen TRAIN speakers")
    coefficients = {term: _coefficient(rows, term) for term in ("magnitude", "consistency")}
    weights = {"A": AuxiliaryWeights(), "B": AuxiliaryWeights(coefficients["magnitude"]),
               "C": AuxiliaryWeights(consistency=coefficients["consistency"]),
               "D": AuxiliaryWeights(**coefficients)}
    return {
        "schema": "vocoroute-n2b4-calibration-v1", "pilot_manifest_sha256": PILOT_MANIFEST,
        "selection_sha256": N2B1_CORPUS.selection_sha256, "role": TRAIN_ROLE,
        "checkpoint_receipt_sha256": ANCHOR_RECEIPT, "checkpoint_weights_sha256": ANCHOR_WEIGHTS,
        "full_utterances": rows, "quiet_windows": quiet, "coefficients": coefficients,
        "median_gradient_target": TARGET_RATIO, "max_full_utterance_gradient_ratio": MAX_RATIO,
        "objective_source_sha256": sha256_file(Path(fine_tune_losses.__file__)),
        "cpu_forward_backward": _timings(model, waves, weights),
        "torch": str(torch.__version__), "threads": torch.get_num_threads(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new calibration receipt")
    torch.set_num_threads(1)
    with training_runtime("cpu"):
        write_json(args.output, calibrate())
