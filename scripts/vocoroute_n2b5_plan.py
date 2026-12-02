"""Verify local receipts and freeze N2B.5 without Kaggle calls or audio access."""

import argparse
import json
from pathlib import Path

from experiments.vocoroute_kaggle import SPEC_SCHEMA, _validate_spec, stage_vocoroute_plan
from vocoroute import expanded
from vocoroute.fine_tune import fine_tune_protocol
from vocoroute.pilot_diagnostics import PILOT_MANIFEST, attachment_pins, protocol_digest
from vocoroute.training_config import DEV_ROLE, TRAIN_ROLE
from vocoroute.training_data import load_manifest, sha256_file
from vocoroute.vctk_prepare import read_pinned_json, write_json

ROOT = Path(__file__).resolve().parent.parent
CORPUS_RECORD = ROOT / "runs/vocoroute-n2b0/record-f934882"
ARM_RECORD = ROOT / "runs/vocoroute-n2b4/execution"
CODE_REF = "sambhavjainsj/vocoroute-n2b5-code"


def _mount(ref, **pins):
    return {"ref": ref, "mount": "datasets/" + ref, "version": 1, **pins}


def _corpus():
    source = CORPUS_RECORD / "metadata/n2b0-train-dev"
    pilot = load_manifest(source / "pilot/manifest.json", PILOT_MANIFEST)
    manifest = load_manifest(source / "expanded/manifest.json", expanded.MANIFEST)
    for path, digest in expanded.METADATA.items():
        base = source if path == "freeze.json" else source / "expanded"
        if sha256_file(base / path) != digest:
            raise ValueError(f"local N2B.0 saved metadata disagrees: {path}")
    index = json.loads((CORPUS_RECORD / "saved-file-index.json").read_bytes())
    pins = attachment_pins(manifest, metadata=expanded.METADATA)
    paths = {"n2b0-train-dev/expanded/" + name for name in pins if name != "freeze.json"}
    paths.add("n2b0-train-dev/freeze.json")
    if index["ref"] != expanded.PILOT_SOURCE or paths - set(index["session_entries"]):
        raise ValueError("saved N2B.0 file index lacks required expanded files")
    if len(pins) != expanded.ATTACHMENT_FILES:
        raise ValueError("expanded file inventory differs")
    leakage = json.loads((source / "leakage-audit.json").read_bytes())["expanded"]
    totals = {}
    for role in (TRAIN_ROLE, DEV_ROLE):
        rows = manifest.examples(role)
        if not set(pilot.examples(role)) <= set(rows):
            raise ValueError(f"pilot {role} is not an exact row-level subset of expanded {role}")
        speakers = sorted({row.speaker_id for row in rows})
        samples = sum(row.prepared_samples for row in rows)
        prior = leakage["roles"][role]
        if (len(rows), len(speakers), samples) != (
            prior["utterances"], prior["speakers"], prior["prepared_samples"],
        ):
            raise ValueError("saved N2B.0 audit disagrees with the frozen manifest")
        totals[role] = {
            "utterances": len(rows), "speakers": speakers, "samples": samples,
            "seconds": samples / 22050, "audio_bytes": prior["audio_bytes"],
            "pilot_rows_nested": len(pilot.examples(role)),
        }
    size = sum(v["audio_bytes"] for v in totals.values()) + sum(
        ((source if name == "freeze.json" else source / "expanded") / name).stat().st_size
        for name in expanded.METADATA
    )
    if size != expanded.ATTACHMENT_BYTES:
        raise ValueError("expanded bytes disagree with saved N2B.0 audio and metadata totals")
    return pilot, manifest, totals, leakage["cross_role"]["train/dev"]


def _budget(pilot, manifest, record):
    def frames(rows):
        return sum(row.prepared_samples // 256 + 1 for row in rows)

    train_scale = 4 * frames(manifest.examples(TRAIN_ROLE)) / (
        10 * frames(pilot.examples(TRAIN_ROLE))
    )
    dev_scale = 5 * frames(manifest.examples(DEV_ROLE)) / (
        10 * frames(pilot.examples(DEV_ROLE))
    )
    actual = {arm: result["worker_elapsed_seconds"] for arm, result in record["arms"].items()}
    baseline = max(actual.values()) * max(train_scale, dev_scale)
    allowances = {"mount_and_hashes": 480, "extra_io_and_checkpoint_writes": 480,
                  "listening_and_uncertainty": 300}
    estimate = baseline + sum(allowances.values())
    if estimate >= expanded.ADMISSION_SECONDS:
        raise ValueError("four expanded epochs are outside the projected admission budget")
    return {
        "prior_actual_worker_seconds": actual, "workload_proxy_train_frames_ratio": train_scale,
        "workload_proxy_dev_frames_ratio_including_anchor": dev_scale,
        "projected_gpu_worker_seconds": baseline, "allowance_seconds": allowances,
        "projected_total_seconds": estimate, "remaining_admission_seconds": (
            expanded.ADMISSION_SECONDS - estimate
        ),
    }


def prepare(output: Path, commit: str | None = None) -> dict:
    pilot, manifest, totals, transcripts = _corpus()
    protocol = expanded.expanded_protocol(manifest)
    original = fine_tune_protocol(pilot, "D")
    if original["panel_utterance_ids"] != protocol["pilot_panel_utterance_ids"] or (
        protocol_digest(original) != expanded.ANCHOR_PROTOCOL
    ):
        raise ValueError("expanded phase must carry forward the verified Arm D protocol and panel")
    if original["auxiliary_weights"] != protocol["auxiliary_weights"]:
        raise ValueError("expanded objective weights differ from Arm D")
    checkpoint = ARM_RECORD / "D/output/training/inference"
    expanded.load_expanded_anchor(checkpoint)
    kernel = read_pinned_json(
        ARM_RECORD / "D/output/kernel-receipt.json", expanded.ANCHOR_KERNEL_RECEIPT
    )
    if (
        kernel["status"] != "completed" or kernel["updates"] != 10000 or kernel["arm"] != "D"
        or kernel["plan"]["snapshot"]["sha"] != expanded.ANCHOR_COMMIT
        or kernel["plan"]["snapshot"]["mode"] != "record"
        or kernel["best_checkpoint_receipt_sha256"] != expanded.ANCHOR_RECEIPT
        or kernel["pilot_protocol_sha256"] != expanded.ANCHOR_PROTOCOL
        or kernel["plan"]["spec"]["fine_tune"]["protocol"] != original
    ):
        raise ValueError("Arm D kernel receipt disagrees with the frozen starting checkpoint")
    record = json.loads((ARM_RECORD / "final-integrity.json").read_bytes())
    budget = _budget(pilot, manifest, record)
    spec = {
        "schema": SPEC_SCHEMA, "title": "VocoRoute N2B5 Expanded",
        "code": _mount(CODE_REF),
        "data": _mount(expanded.DATA_REF, receipt_sha256=expanded.METADATA["dataset-receipt.json"]),
        "runtime": kernel["plan"]["spec"]["runtime"], "resume": None,
        "fine_tune": {
            "protocol": protocol, "sha256": protocol_digest(protocol),
            "anchor": _mount(expanded.ANCHOR_REF, receipt_sha256=expanded.ANCHOR_RECEIPT),
        },
    }
    _validate_spec(spec)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", expanded.expanded_config().document())
    write_json(output / "spec.json", spec)
    report = {
        "protocol_sha256": spec["fine_tune"]["sha256"], "anchor_path": str(checkpoint),
        "roles": totals, "prior_train_dev_transcript_audit": transcripts, "budget": budget,
    }
    write_json(output / "local-verification.json", report)
    if commit is not None:
        stage_vocoroute_plan(
            commit, output / "spec.json", output / "config.json", output / "record"
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--commit", help="Existing user-created commit for local RECORD staging")
    args = parser.parse_args()
    print(json.dumps(prepare(args.output, args.commit), indent=2))
