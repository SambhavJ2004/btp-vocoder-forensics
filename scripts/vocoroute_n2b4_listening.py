"""Build neutral, balanced listening folders from four completed N2B.4 arms."""

import argparse
import csv
import hashlib
import shutil
import wave
from pathlib import Path

from vocoroute.fine_tune import (
    ANCHOR_RECEIPT,
    ANCHOR_WEIGHTS,
    ARM_NAMES,
    fine_tune_config,
    fine_tune_protocol,
)
from vocoroute.pilot_diagnostics import PILOT_MANIFEST, protocol_digest
from vocoroute.training_checkpoint import load_base_checkpoint
from vocoroute.training_config import DEV_ROLE, parse_json
from vocoroute.training_data import load_manifest, sha256_file
from vocoroute.vctk_prepare import read_pinned_json, write_json

LABELS = ("reference", "epoch19", *ARM_NAMES)


def _rank(label, text, seed):
    return hashlib.sha256(f"{seed}|{label}|{text}".encode()).digest()


def panel_order(rows, seed):
    """Each condition visits each position twice on the full panel."""
    speakers = sorted({row.speaker_id for row in rows})
    compact = [
        min((row for row in rows if row.speaker_id == speaker),
            key=lambda r: _rank("n2b4-utterance", r.utterance_id, seed))
        for speaker in speakers
    ]
    others = [row for row in rows if row not in compact]
    selected = tuple(sorted(compact, key=lambda r: _rank("n2b4-set", r.utterance_id, seed)))
    ordered = (*selected, *sorted(others, key=lambda r: _rank("n2b4-set", r.utterance_id, seed)))
    conditions = sorted(LABELS, key=lambda label: _rank("n2b4-condition", label, seed))
    offsets = sorted(range(6), key=lambda value: _rank("n2b4-position", value, seed))
    pattern = (0, 1, 5, 2, 4, 3)
    return [(row, [conditions[(value + offsets[i % 6]) % 6] for value in pattern])
            for i, row in enumerate(ordered)]


def _clip_inventory(training, metrics, rows, condition, *, stage="best"):
    file = f"listening/{stage}-key.json"
    key = read_pinned_json(training / file, metrics["listening_keys_sha256"][file])
    if len(key) != 2 * len(rows):
        raise ValueError("wrong number of clips in the listening panel")
    result = {}
    filenames = {f"pair-{i:02d}-{side}.wav" for i in range(1, len(rows) + 1) for side in "ab"}
    for name, clip in key.items():
        if name not in filenames:
            raise ValueError("unexpected listening filename")
        uid = clip["utterance_id"]
        if uid not in rows or clip["speaker_id"] != rows[uid].speaker_id:
            raise ValueError("listening artifact is outside the frozen panel")
        path = training / "listening" / stage / name
        digest = sha256_file(path)
        if digest != clip["sha256"]:
            raise ValueError("listening WAV SHA-256 mismatch")
        with wave.open(str(path), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) != (
                1, 2, 22050, rows[uid].prepared_samples,
            ):
                raise ValueError("listening WAV geometry differs from the manifest")
        kind = clip["condition"]
        if kind == "reference" and digest == rows[uid].prepared_sha256:
            key_name = (uid, "reference")
        elif kind == "reconstruction" and clip["stats"]["wav_sha256"] == digest:
            key_name = (uid, condition)
        else:
            raise ValueError("incorrect listening artifact condition or reference identity")
        if key_name in result:
            raise ValueError("duplicate listening artifact condition")
        result[key_name] = (path, digest)
    if set(result) != {(uid, label) for uid in rows for label in ("reference", condition)}:
        raise ValueError("listening stage lacks an approved reference/reconstruction pair")
    return result


def build(manifest_path, anchor_output, arm_outputs, out):
    manifest = load_manifest(manifest_path, PILOT_MANIFEST)
    config = fine_tune_config()
    initial = fine_tune_protocol(manifest, "A")
    rows = {r.utterance_id: r for r in manifest.examples(DEV_ROLE)
            if r.utterance_id in initial["panel_utterance_ids"]}
    anchor = anchor_output / "training"
    original_kernel = read_pinned_json(
        anchor_output / "kernel-receipt.json",
        "31aa7d31781b9a1d5ed523b2895ad413adb79323d842a696ab9304485425ccbe",
    )
    if original_kernel["best_checkpoint_receipt_sha256"] != ANCHOR_RECEIPT:
        raise ValueError("original listening anchor checkpoint differs")
    original = read_pinned_json(
        anchor / "pilot-metrics.json", original_kernel["pilot_metrics_sha256"]
    )
    clips = _clip_inventory(anchor, original, rows, "epoch19")
    receipts, run_identity = {}, None
    for arm, root in zip(ARM_NAMES, arm_outputs, strict=True):
        sealed = parse_json((root / "kernel-receipt.json").read_bytes())
        document = fine_tune_protocol(manifest, arm)
        if sealed["status"] != "completed" or sealed["arm"] != arm or (
            sealed["pilot_protocol_sha256"] != protocol_digest(document)
        ):
            raise ValueError("primary listening requires all four completed frozen arms")
        train = root / "training"
        run = read_pinned_json(train / "run.json", sealed["training_run_sha256"])
        history = run["history"]
        if (
            run["status"] != "completed" or run["updates"] != config.max_updates
            or len(history) != config.epochs
            or run["best_epoch"] != min(
                history, key=lambda r: (r["dev_total"], r["epoch"])
            )["epoch"]
            or run["run"]["pilot_protocol_sha256"] != protocol_digest(document)
        ):
            raise ValueError("fine-tuning completion or checkpoint selection differs")
        digest = sealed["best_checkpoint_receipt_sha256"]
        if digest != run["checkpoint_receipt_sha256"]:
            raise ValueError("fine-tuning best checkpoint receipt differs")
        _, checkpoint = load_base_checkpoint(
            train / "inference", config, receipt_sha256=digest, allow_crlf_archive=True,
        )
        if checkpoint["run"] != run["run"] or checkpoint["history"] != history:
            raise ValueError("fine-tuning best checkpoint does not belong to its run")
        identity = {k: v for k, v in run["run"].items() if k != "pilot_protocol_sha256"}
        if run_identity is not None and identity != run_identity:
            raise ValueError("fine-tuning arms ran with different source or runtime")
        run_identity = identity
        metrics = read_pinned_json(train / "pilot-metrics.json", sealed["pilot_metrics_sha256"])
        inventory = _clip_inventory(train, metrics, rows, arm)
        for key, value in inventory.items():
            if key[1] != "reference":
                clips[key] = value
        receipts[arm] = digest

    out.mkdir(parents=True, exist_ok=False)
    key = {}
    for index, (row, order) in enumerate(panel_order(list(rows.values()), config.seed), 1):
        panel = f"set-{index:02}"
        for j, condition in enumerate(order, 1):
            file = f"{panel}/clip-{j:02}.wav"
            origin, digest = clips[(row.utterance_id, condition)]
            for group in ("full", "primary") if index <= 4 else ("full",):
                to = out / group / file
                to.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(origin, to)
                if sha256_file(to) != digest:
                    raise ValueError("blind audio copy changed bytes")
            key[file] = {
                "condition": condition, "utterance_id": row.utterance_id,
                "speaker_id": row.speaker_id, "sha256": digest,
            }
    write_json(out / "condition-key.json", {
        "seed": config.seed, "files": key, "phase_n2b3_anchor_weights_sha256": ANCHOR_WEIGHTS,
        "arm_checkpoint_receipts_sha256": receipts,
    })
    for group, length in (("primary", 4), ("full", 12)):
        with (out / group / "ratings.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow([
                "set", "clip", "echo_severity_0_to_4", "buzz_severity_0_to_4",
                "metallic_severity_0_to_4", "intelligibility_1_to_5", "voice_similarity_1_to_5",
                "overall_preference_1_to_5", "notes",
            ])
            writer.writerows((i, j, "", "", "", "", "", "", "")
                             for i in range(1, length + 1) for j in range(1, 7))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("anchor_output", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("arm_outputs", nargs=4, type=Path, help="Kernel output roots in A–D order")
    args = parser.parse_args()
    build(args.manifest, args.anchor_output, args.arm_outputs, args.output)
