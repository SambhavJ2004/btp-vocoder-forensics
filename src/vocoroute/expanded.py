"""Frozen N2B.5 train/dev protocol using the selected N2B.4 Arm D weights."""

import hashlib
import time
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import torch

from .fine_tune import (
    AUXILIARY_SOURCE_SHA256,
    CALIBRATED_CONSISTENCY,
    CALIBRATED_MAGNITUDE,
    CALIBRATION_SHA256,
    FineTune,
    FineTuneDiagnostics,
    fine_tune_config,
)
from .fine_tune_losses import AuxiliaryWeights
from .pilot_diagnostics import (
    CHECKPOINT_RULE,
    PILOT_METADATA,
    PILOT_NOTEBOOK_ID,
    PILOT_SOURCE,
    PilotDiagnostics,
    attachment_pins,
    prepare_attachment,
    protocol_digest,
    validate_attachment,
)
from .training_checkpoint import load_base_checkpoint
from .training_config import DEV_ROLE, TRAIN_ROLE
from .training_data import GeneratorManifest, load_manifest
from .vctk_prepare import write_json

SCHEMA = "vocoroute-n2b5-expanded-v1"
DATA_REF = "sambhavjainsj/vocoroute-vctk092-n2b0-expanded"
MANIFEST = "ebca098a7c7d29d2defd732cc36fdce743c940fda31b7a2dd54313f9bbd5df40"
METADATA = {
    **PILOT_METADATA,
    "manifest.json": MANIFEST,
    "dataset-receipt.json": "506e484c72d60de7f2b83ac4551bb21df413278f7d9f14bc7486099be3e714f5",
}
ATTACHMENT_BYTES = 3_841_964_767
ATTACHMENT_FILES = 28_005
ANCHOR_REF = "sambhavjainsj/vocoroute-n2b5-arm-d"
ANCHOR_RECEIPT = "3229c545a82a511746ef74a5f108801b38d6727e210be751943b6e9f57677872"
ANCHOR_WEIGHTS = "7c6c9ebd7bfedeeb2e9e6d7b16cac7f83f8634d32897e82afdd99d2b0c168d40"
ANCHOR_PROTOCOL = "d4356a932723f6f4cdfdc60b7af6d71740e0d887c5ad2280fdac8efa2fa704e6"
ANCHOR_COMMIT = "a9c0db37b47f59d9d5b98bdfd356e8e6f3be77db"
ANCHOR_KERNEL_RECEIPT = "0e1668cb034853abfbbd84fc422f5d307aa4419b8e4e6f0d7c7d5f3222801a32"
ADMISSION_SECONDS, KAGGLE_TIMEOUT_SECONDS, GPU_SECONDS = 5040, 5280, 5400
PILOT_PANEL = (
    "p227_033", "p227_138", "p227_002", "p257_248", "p257_320", "p257_366",
    "p275_045", "p275_036", "p275_240", "p297_012", "p297_170", "p297_262",
)
LISTENING_CONDITIONS = ("reference", "initialization", "epoch-01", "epoch-02", "best")


def expanded_config():
    return replace(
        fine_tune_config(), manifest_sha256=MANIFEST, epochs=4, max_updates=48000,
        wall_time_seconds=ADMISSION_SECONDS,
    )


def _rank(seed: int, label: str, value: str) -> bytes:
    return hashlib.sha256(f"{SCHEMA}:{seed}:{label}:{value}".encode()).digest()


def listening_panel(dev, seed: int) -> tuple[list[str], list[str]]:
    speakers = defaultdict(list)
    by_id = {row.utterance_id: row for row in dev}
    legacy_speakers = {by_id[uid].speaker_id for uid in PILOT_PANEL if uid in by_id}
    if len(legacy_speakers) != 4 or not set(PILOT_PANEL) <= by_id.keys():
        raise ValueError("expanded development set is missing the pinned pilot listening panel")
    for row in dev:
        speakers[row.speaker_id].append(row.utterance_id)
    panel = list(PILOT_PANEL)
    for speaker, ids in sorted(speakers.items()):
        if speaker not in legacy_speakers:
            if len(ids) < 3:
                raise ValueError("expanded speaker has insufficient listening candidates")
            panel.extend(sorted(ids, key=lambda uid: (_rank(seed, "new-panel", uid), uid))[:3])
    panel_speakers = defaultdict(list)
    for uid in panel:
        panel_speakers[by_id[uid].speaker_id].append(uid)
    primary = [
        min(ids, key=lambda uid: (_rank(seed, "primary", uid), uid))
        for _, ids in sorted(panel_speakers.items())
    ]
    return panel, primary


def expanded_protocol(manifest: GeneratorManifest) -> dict:
    if manifest.sha256 != MANIFEST:
        raise ValueError("expanded training requires the exact frozen expanded manifest")
    for role, utterances, speakers in ((TRAIN_ROLE, 12000, 60), (DEV_ROLE, 2000, 10)):
        rows = manifest.examples(role)
        if len(rows) != utterances or len({row.speaker_id for row in rows}) != speakers:
            raise ValueError(f"frozen expanded {role} allocation disagrees")
    loss_source = Path(__file__).with_name("fine_tune_losses.py").read_bytes()
    if hashlib.sha256(loss_source.replace(b"\r\n", b"\n")).hexdigest() != AUXILIARY_SOURCE_SHA256:
        raise ValueError("expanded auxiliary implementation differs from N2B.4 Arm D")
    config = expanded_config()
    panel, primary = listening_panel(manifest.examples(DEV_ROLE), config.seed)
    return {
        "schema": SCHEMA,
        "arm": "D",
        "training_config_sha256": config.sha256,
        "source_notebook": PILOT_SOURCE,
        "source_notebook_id": PILOT_NOTEBOOK_ID,
        "manifest_sha256": MANIFEST,
        "dataset_ref": DATA_REF,
        "dataset_version": 1,
        "attachment_metadata": METADATA,
        "attachment_files": ATTACHMENT_FILES,
        "attachment_bytes": ATTACHMENT_BYTES,
        "attachment_inventory_sha256": protocol_digest(
            attachment_pins(manifest, metadata=METADATA)
        ),
        "auxiliary_weights": asdict(AuxiliaryWeights(CALIBRATED_MAGNITUDE, CALIBRATED_CONSISTENCY)),
        "calibration_sha256": CALIBRATION_SHA256,
        "auxiliary_source_sha256": AUXILIARY_SOURCE_SHA256,
        "anchor": {
            "epoch": 10, "notebook_id": 149085225, "version": 1, "commit": ANCHOR_COMMIT,
            "kernel_receipt_sha256": ANCHOR_KERNEL_RECEIPT, "protocol_sha256": ANCHOR_PROTOCOL,
            "receipt_sha256": ANCHOR_RECEIPT, "weights_sha256": ANCHOR_WEIGHTS,
        },
        "initial_optimizer": "fresh AdamW and scheduler; Arm D weights only",
        "best_checkpoint_rule": CHECKPOINT_RULE,
        "development_anchor": "evaluate full DEV before updates; keep separate from fitted best",
        "pilot_panel_utterance_ids": list(PILOT_PANEL),
        "panel_utterance_ids": panel,
        "primary_utterance_ids": primary,
        "panel_epochs": [1, 2],
        "listening_conditions": list(LISTENING_CONDITIONS),
        "accelerator": {"machine_shape": "NvidiaTeslaT4", "visible_t4s": 2, "training": "cuda:0"},
        "admission_seconds": ADMISSION_SECONDS,
        "kaggle_timeout_seconds": KAGGLE_TIMEOUT_SECONDS,
        "planned_gpu_budget_seconds": GPU_SECONDS,
    }


def project_expanded_attachment(source: Path, output: Path) -> dict:
    """Copy pinned train/dev files from a saved CPU output on the same host."""
    receipt = prepare_attachment(source, output, release="expanded", metadata=METADATA)
    if (receipt["files"], receipt["bytes"]) != (ATTACHMENT_FILES, ATTACHMENT_BYTES):
        raise ValueError("projected expanded byte count or file count disagrees")
    return receipt


def validate_expanded_attachment(root: Path, manifest: GeneratorManifest) -> None:
    validate_attachment(root, manifest, metadata=METADATA)
    pins = attachment_pins(manifest, metadata=METADATA)
    size = sum((root / path).stat().st_size for path in pins)
    if (len(pins), size) != (ATTACHMENT_FILES, ATTACHMENT_BYTES):
        raise ValueError("expanded attachment byte count or file count disagrees")


def load_expanded_anchor(path: Path):
    model, receipt = load_base_checkpoint(
        path, fine_tune_config(), receipt_sha256=ANCHOR_RECEIPT, allow_crlf_archive=True,
    )
    if (
        receipt["best_epoch"] != 10 or receipt["weights_sha256"] != ANCHOR_WEIGHTS
        or receipt["run"].get("pilot_protocol_sha256") != ANCHOR_PROTOCOL
        or sum(parameter.numel() for parameter in model.parameters()) != 566144
    ):
        raise ValueError("incorrect Arm D initialization checkpoint")
    return model


class ExpandedFineTune(FineTune):
    def initialize(self, backbone):
        backbone.load_state_dict(load_expanded_anchor(self.anchor).state_dict(), strict=True)

    def diagnostics(self, manifest, config, audio, output):
        return ExpandedDiagnostics(self, manifest, config, audio, output)


class ExpandedDiagnostics(FineTuneDiagnostics):
    @torch.no_grad()
    def render(self, model, stage):
        if stage == "initialization":
            rows = []
            for row in self.dev.values():
                if time.monotonic() >= self.spec.deadline:
                    raise TimeoutError("expanded deadline reached before a complete DEV anchor")
                rows.append(self.evaluate(model, row, self.audio.waveform(row)))
            state = {"train": [], "dev": rows, "epochs": []}
            self.finish_epoch(0, state)
            write_json(self.output / "anchor-metrics.json", {
                "schema": SCHEMA, "anchor": self.spec.document["anchor"],
                "metrics": state["epochs"][0],
            })
        PilotDiagnostics.render(self, model, stage)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=project_expanded_attachment.__doc__)
    parser.add_argument("source", type=Path, help="saved n2b0-train-dev directory")
    parser.add_argument("output", type=Path, help="fresh directory for expanded-only files")
    args = parser.parse_args()
    result = project_expanded_attachment(args.source, args.output)
    manifest = load_manifest(args.output / "manifest.json", MANIFEST)
    if result["inventory_sha256"] != expanded_protocol(manifest)["attachment_inventory_sha256"]:
        raise ValueError("expanded attachment projection does not match the protocol inventory")
    print(result)
