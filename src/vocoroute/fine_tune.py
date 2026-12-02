"""Pinned N2B.4 factorial fine-tuning protocol and pilot evaluation."""

import hashlib
import math
import time
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path

import torch

from .fine_tune_losses import (
    AuxiliaryWeights,
    objective,
    raw_consistency_residual,
    raw_magnitude_loss,
    spectral_consistency,
)
from .overfit import PCM16_MAX, spectral_convergence
from .phase_diagnostic import circular_phase_error
from .pilot_diagnostics import (
    CHECKPOINT_RULE,
    PILOT_MANIFEST,
    PilotDiagnostics,
    loss_metrics,
    pilot_config,
    pilot_protocol,
)
from .training_checkpoint import load_base_checkpoint
from .training_config import DEV_ROLE
from .training_data import GeneratorManifest
from .vctk_prepare import write_json

SCHEMA = "vocoroute-n2b4-fine-tune-v1"
ARM_NAMES = ("A", "B", "C", "D")
ANCHOR_RECEIPT = "885fc4830bb579d332b2b6372195134f7d4e06f091eb17f0e7c5965b255ad7b8"
ANCHOR_WEIGHTS = "79d0476a73a2e6d28dd37a89fb5e33bc0c05f96b68ec49d3f05f910281fa42b5"
ANCHOR_COMMIT = "ba9373c7ef050abaf589f7cd613fd8e752f3d8c3"
ANCHOR_DATASET = "sambhavjainsj/vocoroute-n2b4-epoch19"
PILOT_DATASET_ID = 13853767
ADMISSION_SECONDS, KAGGLE_TIMEOUT_SECONDS, GPU_SECONDS = 1260, 1380, 1500
CALIBRATION_SHA256 = "3089f42e0c4431bf438acd31fdb8020ce58ffc65b350d63f1ebce20be73138b4"
AUXILIARY_SOURCE_SHA256 = "0b3eb824eb45e1dae21ad3d4f93c395a15a7a453ceeb4bcf5c154615dd9f7cf8"
CALIBRATED_MAGNITUDE, CALIBRATED_CONSISTENCY = 0.069207, 0.007811


def fine_tune_config():
    return replace(
        pilot_config(), learning_rate=0.0001, epochs=10, max_updates=10000,
        wall_time_seconds=ADMISSION_SECONDS,
    )


def fine_tune_protocol(manifest: GeneratorManifest, arm: str) -> dict:
    if arm not in ARM_NAMES:
        raise ValueError("select fine-tuning arm A, B, C, or D")
    loss_source = Path(__file__).with_name("fine_tune_losses.py").read_bytes()
    if hashlib.sha256(loss_source.replace(b"\r\n", b"\n")).hexdigest() != AUXILIARY_SOURCE_SHA256:
        raise ValueError("N2B.4 auxiliary implementation differs from the TRAIN-only calibration")
    frozen = pilot_protocol(manifest, pilot_config())
    coefficients = AuxiliaryWeights(
        CALIBRATED_MAGNITUDE if arm in ("B", "D") else 0.0,
        CALIBRATED_CONSISTENCY if arm in ("C", "D") else 0.0,
    )
    return {
        "schema": SCHEMA, "arm": arm, "auxiliary_weights": asdict(coefficients),
        "calibration_sha256": CALIBRATION_SHA256,
        "auxiliary_source_sha256": AUXILIARY_SOURCE_SHA256,
        "training_config_sha256": fine_tune_config().sha256,
        "manifest_sha256": PILOT_MANIFEST, "dataset_id": PILOT_DATASET_ID, "dataset_version": 1,
        "anchor": {
            "epoch": 19, "notebook_id": 148606400, "version": 1,
            "commit": ANCHOR_COMMIT, "receipt_sha256": ANCHOR_RECEIPT,
            "weights_sha256": ANCHOR_WEIGHTS,
        },
        "initial_optimizer": "fresh AdamW; epoch-19 weights only",
        "best_checkpoint_rule": CHECKPOINT_RULE,
        "panel_utterance_ids": frozen["panel_utterance_ids"],
        "panel_epochs": [],
        "accelerator": frozen["accelerator"],
        "admission_seconds": ADMISSION_SECONDS,
        "kaggle_timeout_seconds": KAGGLE_TIMEOUT_SECONDS, "planned_gpu_budget_seconds": GPU_SECONDS,
    }


def load_anchor(path: Path):
    # The N2B.3 sealed RECORD archive used CRLF; current Git exports use LF.
    anchor, receipt = load_base_checkpoint(
        path, pilot_config(), receipt_sha256=ANCHOR_RECEIPT, allow_crlf_archive=True,
    )
    if receipt["best_epoch"] != 19 or receipt["weights_sha256"] != ANCHOR_WEIGHTS:
        raise ValueError("incorrect N2B.4 initialization checkpoint")
    return anchor


@dataclass(frozen=True)
class FineTune:
    document: dict
    anchor: Path
    deadline: float

    @property
    def train_objective(self):
        weights = AuxiliaryWeights(**self.document["auxiliary_weights"])
        return partial(objective, weights=weights) if weights != AuxiliaryWeights() else None

    def initialize(self, backbone):
        backbone.load_state_dict(load_anchor(self.anchor).state_dict(), strict=True)

    def diagnostics(self, manifest, config, audio, output):
        return FineTuneDiagnostics(self, manifest, config, audio, output)


class FineTuneDiagnostics(PilotDiagnostics):
    def __init__(self, spec, manifest, config, audio, output):
        super().__init__(spec.document, manifest, config, audio, output)
        self.spec = spec

    @torch.no_grad()
    def evaluate(self, model, row, waveform):
        if row.role != DEV_ROLE or row.utterance_id not in self.dev:
            raise ValueError("fine-tuning diagnostics require approved dev rows")
        target = waveform.to(device=model.frontend.window.device, dtype=torch.float32)[None]
        reference = model.frontend.analyze(target)
        raw = model.backbone(model.frontend.condition(reference))
        predicted = model.frontend.synthesize(raw, target.shape[-1])
        projected = model.frontend.analyze(predicted)
        metrics = loss_metrics(model.loss(predicted, target))
        magnitude, linear, log = raw_magnitude_loss(raw, reference)
        phase, _ = circular_phase_error(projected, reference)
        scalars = {
            "raw_magnitude": magnitude, "raw_linear": linear, "raw_log": log,
            "spectral_consistency": spectral_consistency(raw, projected, reference),
            "raw_consistency_residual": raw_consistency_residual(raw, projected),
            "circular_phase_error": phase,
            "rms": predicted.square().mean().sqrt(), "peak_abs": predicted.abs().max(),
        }
        metrics.update(zip(scalars, torch.stack(tuple(scalars.values())).tolist(), strict=True))
        metrics.update(
            spectral_convergence=spectral_convergence(model, predicted, target),
            clipped_samples_for_pcm16=int(((predicted < -1) | (predicted > PCM16_MAX)).sum()),
            nonfinite_samples=int((~torch.isfinite(predicted)).sum()),
        )
        if not all(map(math.isfinite, metrics.values())):
            raise ValueError(f"nonfinite N2B.4 dev metrics: {row.utterance_id}")
        return {"utterance_id": row.utterance_id, "speaker_id": row.speaker_id, "metrics": metrics}

    @torch.no_grad()
    def render(self, model, stage):
        if stage == "initialization":
            # The anchor needs one full-dev evaluation. Other arms only save their best panel.
            if self.spec.document["arm"] != "A":
                return
            rows = []
            for row in self.dev.values():
                if time.monotonic() >= self.spec.deadline:
                    raise TimeoutError("N2B.4 deadline reached before the full anchor evaluation")
                rows.append(self.evaluate(model, row, self.audio.waveform(row)))
            state = {"train": [], "dev": rows, "epochs": []}
            self.finish_epoch(0, state)
            write_json(self.output / "anchor-metrics.json", {
                "schema": SCHEMA, "anchor": self.spec.document["anchor"],
                "metrics": state["epochs"][0],
            })
            return
        super().render(model, stage)
