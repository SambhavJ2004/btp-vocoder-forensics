"""N4.3 admission and fitting using the independently verified N4.2 TRAIN evidence."""

import argparse
import hashlib
import math
import platform
from pathlib import Path

import torch

from ..training_config import canonical_json
from .experiment import CACHE_SEAL, SEED, frozen_cohorts, label_document, read_pinned, write_json
from .fit import LABEL_SCHEMA, fit_router, load_router, save_router
from .inference import EXPERT_FILE, EXPERT_WEIGHTS
from .utility import NEAR_ZERO, OBJECTIVE

SCHEMA = "vocoroute-n4.3-baseline-safe-admission-v1"
PARENT = {
    "notebook_id": 150694805,
    "version": 1,
    "commit": "d580a0f24af760984f0f24cae5e7ed34475a27fa",
    "run_sha256": "8e132041f74c03ab714241209e86477c2dfe530f1351622411d236b5af053f22",
    "train_plan_sha256": "d3d708d5a91b3e6c556440282ab89d478454f748c85be51985e666d08a556df7",
    "train_labels_sha256": "526990af66fa80d95a0144c2bddc9482d23194733cab76776a4b8d153d85aa86",
    "dev_plan_sha256": "593aa3393b7c0a786a4d6ec98273e72ad430a7500727f01840de5593ce5309de",
    "dev_utility_sha256": "f36943a8637464f84fb4a7ce03d2ae9279d4896fd5cdde1f77fc110158944dd9",
}
METRICS = ("loss", "sc", "log_magnitude", "time", "frequency", "waveform_mae")
LIMIT_FIELDS = ("new_cap_crossings", "pcm16_out_of_range")


def signal_safe(row: dict) -> bool:
    """Use the baseline/patch safety facts reported by the N4.2 scorer."""
    if type(row["endpoints_exact"]) is not bool or any(
        type(row[k]) is not int or row[k] < 0 for k in LIMIT_FIELDS
    ):
        raise ValueError("invalid recorded signal-safety counters")
    return (
        row["endpoints_exact"]
        and all(row[k] == 0 for k in LIMIT_FIELDS)
        and all(math.isfinite(row[k]) for k in METRICS)
    )


def distributions(values: list[float]) -> dict:
    return {
        "positive": sum(x > NEAR_ZERO for x in values),
        "negative": sum(x < -NEAR_ZERO for x in values),
        "near_zero": sum(abs(x) <= NEAR_ZERO for x in values),
    }


def screen_labels(
    records: list[dict], roster: list[dict]
) -> tuple[list[dict], list[dict], list[dict]]:
    """Exclude complete baseline-unsafe rows, then inspect every retained interaction."""
    ids = [row["uid"] for row in roster]
    if len(ids) != len(set(ids)) or [row["uid"] for row in records] != ids:
        raise ValueError("original frozen TRAIN cohort is incomplete or has replacements")
    retained, excluded, unsafe = [], [], []
    for row, expected in zip(records, roster, strict=True):
        uid = row["uid"]
        if row["role"] != "fit" or row["speaker"] != expected["speaker"]:
            raise ValueError("TRAIN source or speaker differs from the frozen allocation")
        patches = row["patches"]
        tiles = [p["tile"] for p in patches]
        if tiles != expected["ids"] or len(tiles) != len(set(tiles)) or not 1 <= len(tiles) <= 48:
            raise ValueError("isolated label IDs differ from the frozen candidate pool")
        baseline = row["baseline"]
        baseline_safe = signal_safe(baseline)
        for label in patches:
            if (
                len(label["features"]) != 16
                or not all(map(math.isfinite, label["features"]))
                or not math.isfinite(label["utility"])
                or not math.isclose(
                    label["utility"], baseline["loss"] - label["loss"], rel_tol=1e-12, abs_tol=1e-14
                )
            ):
                raise ValueError(f"invalid signed utility or feature vector: {uid}")
        if not baseline_safe:
            excluded.append(
                {
                    "uid": uid,
                    "speaker": row["speaker"],
                    "baseline": baseline,
                    "removed_labels": len(patches),
                    "reason": "frozen_baseline_signal_safety",
                }
            )
            continue
        retained.append(row)
        unsafe.extend(
            {
                "uid": uid,
                "tile": label["tile"],
                **{k: label[k] for k in (*LIMIT_FIELDS, "endpoints_exact")},
            }
            for label in patches
            if not signal_safe(label)
        )
    return retained, excluded, unsafe


def _parents(parent: Path, cache_seal: Path):
    receipt = read_pinned(parent / "run-receipt.json", PARENT["run_sha256"])
    plan = read_pinned(parent / "train-candidates.json", PARENT["train_plan_sha256"])
    original = read_pinned(
        parent / "train-records/train-labels.json", PARENT["train_labels_sha256"]
    )
    cache = read_pinned(cache_seal, CACHE_SEAL)
    run_plan = receipt["plan"]
    if (
        receipt["status"] != "completed"
        or run_plan["commit"] != PARENT["commit"]
        or run_plan["expert_file"]["sha256"] != EXPERT_FILE
        or run_plan["fit_seal"] != CACHE_SEAL
        or receipt["outcome"]["expert_tensor_sha256"] != EXPERT_WEIGHTS
        or not receipt["outcome"]["gate"]["eligible_to_fit"]
        or receipt["outcome"]["decision"] != "unsafe_train_labels_synthetic_prototype_retained"
        or receipt["outcome"]["frozen_backbone"] != cache["producer"]["backbone"]
    ):
        raise ValueError("N4.2 parent provenance or recorded safety outcome differs")
    hashes = receipt["outputs"]
    if any(
        hashes[path]["sha256"] != PARENT[key]
        for path, key in (
            ("train-candidates.json", "train_plan_sha256"),
            ("train-records/train-labels.json", "train_labels_sha256"),
            ("dev-candidates.json", "dev_plan_sha256"),
            ("dev-utility.json", "dev_utility_sha256"),
        )
    ):
        raise ValueError("N4.2 candidate and label evidence does not match the completed receipt")
    frozen = frozen_cohorts(cache)
    if (
        frozen != run_plan["cohort"]["cohorts"]
        or [x["uid"] for x in plan["records"]] != frozen["fit"]
    ):
        raise ValueError("the parent TRAIN roster does not match the sealed fit cache")
    if (
        original["schema"] != LABEL_SCHEMA
        or original["role"] != "fit"
        or original["objective"] != OBJECTIVE
        or original["cache_sha256"] != CACHE_SEAL
        or original["expert_weights_sha256"] != EXPERT_WEIGHTS
        or original["plan_sha256"] != PARENT["train_plan_sha256"]
        or plan["role"] != "fit"
        or plan["pool_limit"] != 48
        or plan["seed"] != SEED
    ):
        raise ValueError("the parent TRAIN protocol differs")
    for item in plan["records"]:
        cached = cache["records"][item["uid"]]
        if (
            item["speaker"] != cached["source"]["speaker"]
            or cached["source"]["purpose"] != "fit"
            or item["frames"] != cached["frames"]
            or len(item["ids"]) != 48
        ):
            raise ValueError("invalid frozen TRAIN recording")
    return original, plan, frozen


def derive(parent: Path, cache_seal: Path) -> tuple[dict, dict]:
    original, plan, _ = _parents(parent, cache_seal)
    kept, excluded, unsafe = screen_labels(original["records"], plan["records"])
    cohort = {
        "original_uids": [row["uid"] for row in original["records"]],
        "retained_uids": [row["uid"] for row in kept],
        "baseline_exclusions": excluded,
    }
    cohort_pin = hashlib.sha256(canonical_json(cohort)).hexdigest()
    labels = label_document(
        "fit",
        kept,
        cache_sha256=CACHE_SEAL,
        plan_sha256=PARENT["train_plan_sha256"],
        revised_cohort_sha256=cohort_pin,
        admission_schema=SCHEMA,
        parent_labels_sha256=PARENT["train_labels_sha256"],
    )
    utilities = [patch["utility"] for row in kept for patch in row["patches"]]
    admission = {
        "schema": SCHEMA,
        "parent": PARENT,
        "rule": "exclude a complete recording on frozen baseline safety only",
        "cache_sha256": CACHE_SEAL,
        "expert_weights_sha256": EXPERT_WEIGHTS,
        "objective": OBJECTIVE,
        "cohort": cohort,
        "revised_cohort_sha256": cohort_pin,
        "retained_recordings": len(kept),
        "original_labels": sum(len(row["patches"]) for row in original["records"]),
        "retained_labels": len(utilities),
        "label_distribution": distributions(utilities),
        "retained_unsafe_interventions": unsafe,
        "revised_labels_sha256": hashlib.sha256(canonical_json(labels)).hexdigest(),
        "fit_allowed": bool(utilities) and not unsafe,
    }
    return admission, labels


def fit_admitted(
    parent: Path, cache_seal: Path, receipt_path: Path, receipt_pin: str, checkpoint: Path
) -> dict:
    """Regenerate N4.3 admission from immutable evidence before invoking the N4 optimizer."""
    approved = read_pinned(receipt_path, receipt_pin)
    admission, labels = derive(parent, cache_seal)
    if canonical_json(approved) != canonical_json(admission) or admission["schema"] != SCHEMA:
        raise ValueError("amended admission does not match independently replayed baseline safety")
    if not admission["fit_allowed"]:
        raise ValueError("retained TRAIN interventions failed safety; router fitting refused")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    model, metrics = fit_router(labels, steps=200, seed=SEED)
    rows = [patch for row in labels["records"] for patch in row["patches"]]
    target = torch.tensor([row["utility"] for row in rows], dtype=torch.float64)
    with torch.inference_mode():
        predicted = model(
            torch.tensor([row["features"] for row in rows], dtype=torch.float32)
        ).double()
    centered = (target - target.mean(), predicted - predicted.mean())
    denominator = centered[0].norm() * centered[1].norm()
    pearson = None if denominator == 0 else float(torch.dot(*centered) / denominator)
    metrics.update(
        admission_schema=SCHEMA,
        admission_sha256=receipt_pin,
        revised_cohort_sha256=admission["revised_cohort_sha256"],
        revised_labels_sha256=admission["revised_labels_sha256"],
        label_distribution=admission["label_distribution"],
        train_pearson=pearson,
        train_unscaled_mse=float((predicted - target).square().mean()),
        backbone_or_expert_optimized=False,
        fit_runtime={
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "device": "cpu",
            "threads": torch.get_num_threads(),
        },
    )
    pin = save_router(checkpoint, model, metrics)
    reloaded, saved_metrics = load_router(checkpoint, pin)
    if saved_metrics != metrics or any(
        not torch.equal(value, reloaded.state_dict()[key])
        for key, value in model.state_dict().items()
    ):
        raise ValueError("TRAIN-fitted router checkpoint failed exact round-trip verification")
    return dict(metrics, router_sha256=pin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("admit", "fit"))
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--cache-seal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--admission", type=Path)
    parser.add_argument("--admission-sha256")
    args = parser.parse_args()
    if args.command == "admit":
        receipt, labels = derive(args.parent, args.cache_seal)
        args.output.mkdir(parents=True, exist_ok=False)
        pin = write_json(args.output / "admission.json", receipt)
        write_json(args.output / "admitted-labels.json", labels)
        print(f"admission SHA-256 {pin}; fit allowed={receipt['fit_allowed']}")
    else:
        if not args.admission or not args.admission_sha256:
            parser.error("fit requires the independently supplied admission path and SHA-256")
        args.output.mkdir(parents=True, exist_ok=False)
        report = fit_admitted(
            args.parent,
            args.cache_seal,
            args.admission,
            args.admission_sha256,
            args.output / "router.pt",
        )
        write_json(args.output / "router-fit.json", report)
        print(f"router SHA-256 {report['router_sha256']}")


if __name__ == "__main__":
    main()
