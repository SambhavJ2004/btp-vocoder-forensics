"""Prepare four private N2B.4 specifications or stage an existing RECORD commit locally."""

import argparse
from pathlib import Path

from experiments.vocoroute_kaggle import _validate_spec, stage_vocoroute_plan
from vocoroute.fine_tune import (
    ANCHOR_DATASET,
    ANCHOR_RECEIPT,
    ARM_NAMES,
    CALIBRATED_CONSISTENCY,
    CALIBRATED_MAGNITUDE,
    CALIBRATION_SHA256,
    fine_tune_config,
    fine_tune_protocol,
    load_anchor,
)
from vocoroute.pilot_diagnostics import (
    PILOT_DATA_REF,
    PILOT_MANIFEST,
    PILOT_METADATA,
    protocol_digest,
)
from vocoroute.training_data import load_manifest
from vocoroute.vctk_prepare import read_pinned_json, write_json

ROOT = Path(__file__).resolve().parent.parent
RECORD = ROOT / "runs/vocoroute-n2b3/record-ba9373c"
KERNEL_RECEIPT = "31aa7d31781b9a1d5ed523b2895ad413adb79323d842a696ab9304485425ccbe"
CODE_REF = "sambhavjainsj/vocoroute-n2b4-code"


def prepare(output, commit):
    manifest = load_manifest(
        ROOT / "runs/vocoroute-n2b0/record-f934882/metadata/n2b0-train-dev/pilot/manifest.json",
        PILOT_MANIFEST,
    )
    calibration_path = ROOT / "runs/vocoroute-n2b4/calibration.json"
    calibration = read_pinned_json(calibration_path, CALIBRATION_SHA256)
    if calibration["role"] != "train" or calibration["coefficients"] != {
        "magnitude": CALIBRATED_MAGNITUDE, "consistency": CALIBRATED_CONSISTENCY,
    }:
        raise ValueError("frozen coefficients must match the TRAIN calibration")
    load_anchor(RECORD / "output/training/inference")
    original = read_pinned_json(RECORD / "output/kernel-receipt.json", KERNEL_RECEIPT)
    runtime = original["plan"]["spec"]["runtime"]
    output.mkdir(parents=True, exist_ok=False)
    config = output / "config.json"
    write_json(config, fine_tune_config().document())
    for name in ARM_NAMES:
        document = fine_tune_protocol(manifest, name)
        spec = {
            "schema": "vocoroute-kaggle-spec-v1", "title": f"VocoRoute N2B4 Fine Tune {name}",
            "code": {"ref": CODE_REF, "version": 1, "mount": "datasets/" + CODE_REF},
            "data": {
                "ref": PILOT_DATA_REF, "version": 1, "mount": "datasets/" + PILOT_DATA_REF,
                "receipt_sha256": PILOT_METADATA["dataset-receipt.json"],
            },
            "runtime": runtime, "resume": None,
            "fine_tune": {
                "protocol": document, "sha256": protocol_digest(document),
                "anchor": {
                    "ref": ANCHOR_DATASET, "version": 1, "mount": "datasets/" + ANCHOR_DATASET,
                    "receipt_sha256": ANCHOR_RECEIPT,
                },
            },
        }
        _validate_spec(spec)
        path = output / f"arm-{name}.json"
        write_json(path, spec)
        if commit is not None:
            stage_vocoroute_plan(commit, path, config, output / f"record-{name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--commit", help="Existing user-created commit, for local RECORD staging")
    args = parser.parse_args()
    prepare(args.output, args.commit)
