"""Build two balanced blind panels from verified saved N2B.5 output."""

import argparse
import csv
import shutil
from pathlib import Path

from scripts.vocoroute_n2b4_listening import _clip_inventory
from vocoroute import expanded
from vocoroute.pilot_diagnostics import protocol_digest
from vocoroute.training_checkpoint import load_base_checkpoint
from vocoroute.training_config import DEV_ROLE
from vocoroute.training_data import load_manifest, sha256_file
from vocoroute.vctk_prepare import read_pinned_json, write_json


def panel_order(primary, full, seed):
    def ranked(items, label):
        return sorted(items, key=lambda item: (expanded._rank(seed, label, str(item)), item))

    ordered = ranked(primary, "blind-set") + ranked(set(full) - set(primary), "blind-set")
    conditions = ranked(expanded.LISTENING_CONDITIONS, "blind-condition")
    offsets = ranked(range(len(conditions)), "blind-offset")
    for index, uid in enumerate(ordered):
        offset = offsets[index % len(offsets)]
        yield uid, conditions[offset:] + conditions[:offset]


def build(manifest_path, output, output_receipt_sha256, destination):
    manifest = load_manifest(manifest_path, expanded.MANIFEST)
    config = expanded.expanded_config()
    protocol = expanded.expanded_protocol(manifest)
    kernel = read_pinned_json(output / "kernel-receipt.json", output_receipt_sha256)
    train = output / "training"
    run = read_pinned_json(train / "run.json", kernel["training_run_sha256"])
    digest = kernel["best_checkpoint_receipt_sha256"]
    snapshot = kernel["plan"]["snapshot"]
    if (
        snapshot["mode"] != "record" or not snapshot["citable"]
        or kernel["status"] not in ("completed", "budget_limited", "interrupted")
        or kernel["pilot_protocol_sha256"] != protocol_digest(protocol)
        or kernel["plan"]["spec"]["fine_tune"]["protocol"] != protocol
        or run["run"]["pilot_protocol_sha256"] != protocol_digest(protocol)
        or run["attempt_start_updates"] != 0 or kernel["status"] != run["status"]
        or digest != run.get("checkpoint_receipt_sha256")
    ):
        raise ValueError("listening requires one verified RECORD attempt and its best checkpoint")
    _, checkpoint = load_base_checkpoint(
        train / "inference", config, receipt_sha256=digest, allow_crlf_archive=True,
    )
    if checkpoint["run"] != run["run"] or checkpoint["history"] != run["history"]:
        raise ValueError("expanded best checkpoint does not belong to this run")
    anchor = read_pinned_json(train / "anchor-metrics.json", kernel["anchor_metrics_sha256"])
    if anchor["anchor"] != protocol["anchor"] or len(anchor["metrics"]["dev_utterances"]) != 2000:
        raise ValueError("listening requires the verified full pre-training DEV anchor")
    metrics = read_pinned_json(train / "pilot-metrics.json", kernel["pilot_metrics_sha256"])
    full = protocol["panel_utterance_ids"]
    primary = protocol["primary_utterance_ids"]
    rows = {
        row.utterance_id: row for row in manifest.examples(DEV_ROLE) if row.utterance_id in full
    }
    clips = {}
    for stage in expanded.LISTENING_CONDITIONS[1:]:
        if f"listening/{stage}-key.json" not in metrics["listening_keys_sha256"]:
            raise ValueError(f"missing listening snapshot {stage}; preserve available stages")
        clips.update(_clip_inventory(train, metrics, rows, stage, stage=stage))

    destination.mkdir(parents=True, exist_ok=False)
    keys = {"primary": {}, "full": {}}
    for index, (uid, conditions) in enumerate(panel_order(primary, full, config.seed), 1):
        for clip, condition in enumerate(conditions, 1):
            name = f"set-{index:02}/clip-{clip:02}.wav"
            source, sha = clips[uid, condition]
            for group in ("full", "primary") if uid in primary else ("full",):
                target = destination / group / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                if sha256_file(target) != sha:
                    raise ValueError("blind listening copy changed audio bytes")
                keys[group][name] = {
                    "condition": condition, "utterance_id": uid,
                    "speaker_id": rows[uid].speaker_id, "sha256": sha,
                }
    key_dir = destination / "keys"
    key_dir.mkdir()
    for group, key in keys.items():
        write_json(key_dir / f"{group}-condition-key.json", {
            "seed": config.seed, "files": key, "kernel_receipt_sha256": output_receipt_sha256,
            "starting_checkpoint_receipt_sha256": expanded.ANCHOR_RECEIPT,
            "selected_checkpoint_receipt_sha256": digest,
            "selected_epoch": checkpoint["best_epoch"],
        })
        with (destination / group / "ratings.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "clip", "intelligibility_1_to_5", "echo_or_doubling_0_to_4", "robotic_0_to_4",
                "metallic_0_to_4", "buzz_0_to_4", "speaker_similarity_1_to_5",
                "naturalness_1_to_5", "usable_yes_no", "notes",
            ])
            writer.writerows((name, "", "", "", "", "", "", "", "", "") for name in key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path, help="Saved kernel output directory")
    parser.add_argument("receipt_sha256", help="Verified kernel receipt SHA-256")
    parser.add_argument("destination", type=Path, help="Fresh output directory")
    args = parser.parse_args()
    build(args.manifest, args.output, args.receipt_sha256, args.destination)
