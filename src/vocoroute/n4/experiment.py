"""Local synthetic verification and cache-based N4.1 experiment commands."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import torch

from ..n3_data import FIT, SELECT, Cache, verify_allocation
from ..vocos_adapter import HOP, SAMPLE_RATE
from .fit import LABEL_SCHEMA, fit_router, load_router, save_router
from .inference import BACKBONE, EXPERT_FILE, EXPERT_WEIGHTS, load_frozen
from .router import patch_descriptors
from .utility import (
    OBJECTIVE,
    RANDOM_SEEDS,
    candidate_pool,
    evaluate_policies,
    label_patches,
    rank_key,
)

SEED = 20260907
CACHE_SEAL = "a7f7862142ad7923644e0b1c89138bf96329a886b03e72a325107ce29a03ecac"
CACHE_PRODUCER = "3399fb0bb850b3cb72f4ddf6eb2d8ad932bea524"
PROTOCOL = "vocoroute-n4.1-exploratory-v1"
POOL_LIMIT = 48


def write_json(path: Path, document) -> str:
    raw = (json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as file:
        file.write(raw)
    return hashlib.sha256(raw).hexdigest()


def read_pinned(path: Path, pin: str):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError(f"JSON identity mismatch: {path.name}")
    return json.loads(raw)


def frozen_cohorts(seal: dict) -> dict:
    groups = defaultdict(list)
    for uid, item in seal["records"].items():
        row = item["source"]
        if row["purpose"] not in (FIT, SELECT):
            raise ValueError("fit-cache manifest contains an unrelated role")
        groups[(row["purpose"], row["speaker"])].append(uid)
    union = {}
    by_speaker = {}
    for role, per_speaker, available in ((FIT, 4, 50), (SELECT, 2, 10)):
        speakers = sorted(s for purpose, s in groups if purpose == role)
        if len(speakers) != 10 or any(len(groups[(role, s)]) != available for s in speakers):
            raise ValueError("unexpected fit-cache population")
        by_speaker[role] = speakers
        union[role] = [
            uid
            for speaker in speakers
            for uid in sorted(groups[(role, speaker)], key=lambda i: (rank_key(SEED, role, i), i))[
                :per_speaker
            ]
        ]
    if set(by_speaker[FIT]) & set(by_speaker[SELECT]):
        raise ValueError("fit and selection speakers overlap")
    return union


def _runtime(args, role):
    seal = read_pinned(args.cache / "cache.json", CACHE_SEAL)
    if seal["producer"]["commit"] != CACHE_PRODUCER or seal["producer"]["backbone"] != BACKBONE:
        raise ValueError("cache producer differs from the frozen Vocos release")
    allocation = verify_allocation(args.manifest, args.allocation)
    cache = Cache(args.cache, CACHE_SEAL, allocation, "train-dev", fit_only=role == FIT)
    adapter, expert = load_frozen(args.model, args.expert)
    return cache, adapter, expert, frozen_cohorts(seal)[role]


@torch.inference_mode()
def freeze(args):
    cache, _, _, uids = _runtime(args, args.role)
    rows = []
    for uid in uids:
        base, _ = cache.load(uid)
        pool = candidate_pool(patch_descriptors(base)[1][0], uid, limit=POOL_LIMIT, seed=SEED)
        rows.append(
            {
                "uid": uid,
                "speaker": cache.items[uid].speaker,
                "tiles": list(pool.ids),
                "coverage": pool.coverage(),
            }
        )
    plan = {
        "protocol": PROTOCOL,
        "role": args.role,
        "cache_sha256": CACHE_SEAL,
        "seed": SEED,
        "expert_file_sha256": EXPERT_FILE,
        "expert_weights_sha256": EXPERT_WEIGHTS,
        "objective": OBJECTIVE,
        "random_seeds": list(RANDOM_SEEDS),
        "budgets": [1, 4],
        "candidate_limit": POOL_LIMIT,
        "records": rows,
    }
    return {"plan_sha256": write_json(args.output, plan), "recordings": len(rows)}


def label_record(adapter, expert, base, reference, pool, uid, role):
    baseline, labels = label_patches(adapter, expert, base, reference, pool)
    features, _ = patch_descriptors(base)
    return {
        "uid": uid,
        "role": role,
        "baseline": baseline,
        "patches": [dict(row, features=features[0, row["tile"]].tolist()) for row in labels],
    }


def label_document(role: str, records: list[dict], **provenance):
    return {
        "schema": LABEL_SCHEMA,
        "role": role,
        "objective": OBJECTIVE,
        "expert_weights_sha256": EXPERT_WEIGHTS,
        "records": records,
        **provenance,
    }


def summarize(records):
    means = defaultdict(lambda: defaultdict(list))
    for row in records:
        for selection in row["policies"]:
            key = (selection["k"], selection["policy"])
            means[key][row["speaker"]].append(selection["utility"])
    return [
        {
            "k": key[0],
            "policy": key[1],
            "speaker_macro_utility": fmean(map(fmean, speakers.values())),
            "per_speaker_utility": {speaker: fmean(values) for speaker, values in speakers.items()},
        }
        for key, speakers in sorted(means.items())
    ]


@torch.inference_mode()
def execute_cache(args):
    role = FIT if args.command == "labels" else SELECT
    plan = read_pinned(args.plan, args.plan_sha256)
    if (
        plan["protocol"] != PROTOCOL
        or plan["role"] != role
        or plan["cache_sha256"] != CACHE_SEAL
        or plan["expert_file_sha256"] != EXPERT_FILE
        or plan["expert_weights_sha256"] != EXPERT_WEIGHTS
        or plan["objective"] != OBJECTIVE
        or plan["candidate_limit"] != POOL_LIMIT
        or plan["seed"] != SEED
        or plan["random_seeds"] != list(RANDOM_SEEDS)
        or plan["budgets"] != [1, 4]
    ):
        raise ValueError("frozen plan does not match the requested role or protocol")
    cache, adapter, expert, uids = _runtime(args, role)
    if [row["uid"] for row in plan["records"]] != uids:
        raise ValueError("frozen plan cohort does not match the sealed allocation")
    router = None
    if getattr(args, "router", None):
        router, meta = load_router(args.router, args.router_sha256)
        if meta["label_origin"] != FIT or meta.get("cache_sha256") != CACHE_SEAL:
            raise ValueError("recorded DEV evaluation requires a TRAIN-only router")
    rows = []
    for row in plan["records"]:
        uid = row["uid"]
        base, target = cache.load(uid)
        pool = candidate_pool(patch_descriptors(base)[1][0], uid, limit=POOL_LIMIT, seed=SEED)
        if row["tiles"] != list(pool.ids) or row["speaker"] != cache.items[uid].speaker:
            raise ValueError(f"candidate pool or speaker changed: {uid}")
        if role == FIT:
            result = label_record(adapter, expert, base, target, pool, uid, role)
        else:
            result = evaluate_policies(adapter, expert, base, target, pool, uid, router=router)
        rows.append(dict(result, uid=uid, speaker=row["speaker"]))
    provenance = {"plan_sha256": args.plan_sha256, "cache_sha256": CACHE_SEAL}
    document = (
        label_document(role, rows, **provenance)
        if role == FIT
        else dict(
            provenance,
            objective=OBJECTIVE,
            records=rows,
            aggregate=summarize(rows),
            router_sha256=args.router_sha256 if router is not None else None,
        )
    )
    return {"output_sha256": write_json(args.output, document), "recordings": len(rows)}


def fixture(index: int = 0) -> torch.Tensor:
    """Deterministic non-speech waveform at the official model's native rate."""
    t = torch.arange((26 + index % 7) * HOP, dtype=torch.float32) / SAMPLE_RATE
    frequency = 177 + 29 * index
    wave = (
        0.18 * (2 * torch.pi * frequency * t).sin()
        + 0.06 * (2 * torch.pi * (frequency * 2.83 * t + 370 * t.square())).sin()
    )
    envelope = 0.2 + 0.8 * (torch.pi * t / t[-1]).sin().square()
    return (wave * envelope)[None]


@torch.inference_mode()
def _synthetic_case(adapter, expert, index):
    uid = f"tone-{index:02d}"
    base = adapter(fixture(index)).spectrum
    _, energy = patch_descriptors(base)
    pool = candidate_pool(energy[0], uid, limit=24, seed=SEED)
    selected = sorted(pool.ids, key=lambda i: (-float(energy[0, i]), i))[:4]
    ids = torch.tensor([selected if index % 2 == 0 else []], dtype=torch.long)
    # Known synthetic targets exercise both signs using real expert interventions.
    reference = adapter.synthesize(expert.refine_selected(base, ids))
    return uid, base, reference, pool


def synthetic(args):
    adapter, expert = load_frozen(args.model, args.expert)
    args.output.mkdir(exist_ok=False, parents=True)
    cases = [_synthetic_case(adapter, expert, i) for i in range(10)]
    records = [
        label_record(adapter, expert, base, target, pool, uid, "synthetic")
        for uid, base, target, pool in cases[:8]
    ]
    labels = label_document("synthetic", records)
    labels_pin = write_json(args.output / "labels.json", labels)
    router, metrics = fit_router(labels)
    pin = save_router(args.output / "router.pt", router, metrics)
    results = [
        dict(
            evaluate_policies(adapter, expert, base, target, pool, uid, router=router),
            uid=uid,
            speaker=uid,
        )
        for uid, base, target, pool in cases[8:]
    ]
    report = {
        "kind": "synthetic engineering verification",
        **metrics,
        "router_sha256": pin,
        "labels_file_sha256": labels_pin,
        "evaluated_tones": results,
        "aggregate": summarize(results),
    }
    write_json(args.output / "synthetic-evaluation.json", report)
    return dict(metrics, router_sha256=pin)


def fit_from_file(args):
    labels = read_pinned(args.labels, args.labels_sha256)
    if labels["role"] == FIT:
        if args.cache_seal is None:
            raise ValueError(
                "recorded router training requires the independently pinned cache metadata"
            )
        seal = read_pinned(args.cache_seal, CACHE_SEAL)
        expected = frozen_cohorts(seal)[FIT]
        if (
            labels.get("cache_sha256") != CACHE_SEAL
            or not labels.get("plan_sha256")
            or [row["uid"] for row in labels["records"]] != expected
            or any(
                row["speaker"] != seal["records"][row["uid"]]["source"]["speaker"]
                for row in labels["records"]
            )
        ):
            raise ValueError("recorded router training needs the frozen 40-record TRAIN plan")
    model, metrics = fit_router(labels)
    return dict(metrics, router_sha256=save_router(args.output, model, metrics))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("cohorts", "freeze", "diagnostic", "labels", "fit", "synthetic"):
        command = commands.add_parser(name)
        command.add_argument("--output", type=Path, required=True)
        if name in ("freeze", "diagnostic", "labels", "synthetic"):
            command.add_argument("--model", type=Path, required=True)
            command.add_argument("--expert", type=Path, required=True)
        if name in ("freeze", "diagnostic", "labels"):
            for flag in ("allocation", "manifest", "cache"):
                command.add_argument("--" + flag, type=Path, required=True)
        if name in ("diagnostic", "labels"):
            command.add_argument("--plan", type=Path, required=True)
            command.add_argument("--plan-sha256", required=True)
        if name == "diagnostic":
            command.add_argument("--router", type=Path)
            command.add_argument("--router-sha256")
        if name == "freeze":
            command.add_argument("--role", choices=(FIT, SELECT), required=True)
        if name == "fit":
            command.add_argument("--labels", type=Path, required=True)
            command.add_argument("--labels-sha256", required=True)
        if name in ("cohorts", "fit"):
            command.add_argument("--cache-seal", type=Path, required=name == "cohorts")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if args.command == "cohorts":
        artifact = dict(
            protocol=PROTOCOL,
            seed=SEED,
            cache_sha256=CACHE_SEAL,
            cohorts=frozen_cohorts(read_pinned(args.cache_seal, CACHE_SEAL)),
        )
        report = {"cohort_sha256": write_json(args.output, artifact)}
    else:
        report = {
            "freeze": freeze,
            "diagnostic": execute_cache,
            "labels": execute_cache,
            "fit": fit_from_file,
            "synthetic": synthetic,
        }[args.command](args)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
