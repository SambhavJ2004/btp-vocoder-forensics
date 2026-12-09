"""N4.3 fixed and positive-only routing with matched quality and CPU timing scopes."""

import argparse
import hashlib
import math
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean, median

import torch

from ..n3_data import FIT, SELECT, Cache, verify_allocation
from ..n3_expert import _tensor_hash, check_backbone
from ..refinement import patch_count
from ..training_config import canonical_json
from ..vocos_adapter import SAMPLE_RATE
from ..vocos_listening import pair_timing
from .baseline_safe import PARENT, SCHEMA, derive, signal_safe
from .experiment import CACHE_PRODUCER, CACHE_SEAL, frozen_cohorts, read_pinned, write_json
from .fit import load_router
from .inference import BACKBONE, EXPERT_WEIGHTS, choose_patches, load_frozen
from .mel_api import PCM16_HIGH, PCM16_LOW
from .router import patch_descriptors
from .utility import (
    NEAR_ZERO,
    OBJECTIVE,
    RANDOM_SEEDS,
    CandidatePool,
    Reconstruction,
    rank_key,
    uniform_order,
)

BUDGETS = (0, 1, 4, 8, 16)
SWEEP_SCHEMA = "vocoroute-n4.3-matched-budget-v1"
WARMUPS, REPEATS = 2, 3
COMMON = (
    "energy",
    "uniform",
    *[f"random-{seed}" for seed in RANDOM_SEEDS],
    "learned-fixed",
    "learned-adaptive",
)


@dataclass(frozen=True)
class Policy:
    scope: str
    name: str
    budget: int | None


def conditions() -> list[Policy]:
    plan = []
    for scope in ("restricted", "unrestricted"):
        plan.extend((Policy(scope, "baseline", 0), Policy(scope, "dense", None)))
        names = (*COMMON, "oracle") if scope == "restricted" else COMMON
        plan.extend(Policy(scope, name, k) for k in BUDGETS[1:] for name in names)
    return plan


def selected_ids(base, pool: CandidatePool, policy: Policy, uid: str, router, isolated: dict):
    if not policy.budget:
        return torch.empty((1, 0), device=base.device, dtype=torch.long)
    if policy.budget > len(pool.ids):
        raise ValueError("requested budget exceeds its frozen candidate set")
    name = policy.name
    if name.startswith("random-"):
        seed = int(name.removeprefix("random-"))
        ranked = sorted(pool.ids, key=lambda i: (rank_key(seed, uid, i), i))
    elif name == "uniform":
        ranked = uniform_order(pool, policy.budget)
    elif name == "oracle":
        if policy.scope != "restricted" or set(isolated) != set(pool.ids):
            raise ValueError("oracle ranking requires the complete frozen restricted-pool labels")
        ranked = sorted(pool.ids, key=lambda i: (-isolated[i], i))
    else:
        if name not in ("energy", "learned-fixed", "learned-adaptive"):
            raise ValueError(f"unknown sparse mode: {name}")
        if name != "energy" and router is None:
            raise ValueError("learned route requires a verified router")
        features, energy = patch_descriptors(base)
        scores = energy if name == "energy" else router(features)
        ids = torch.tensor(pool.ids, device=base.device, dtype=torch.long)
        # Pool IDs are stored in ascending order, so stable score ties preserve tile ID order.
        return ids[
            choose_patches(scores[:, ids], policy.budget, positive_only=name == "learned-adaptive")
        ]
    return torch.tensor([ranked[: policy.budget]], device=base.device, dtype=torch.long)


def _execute(adapter, expert, base, pool, policy, uid, router, isolated, calls):
    calls.clear()
    start = time.perf_counter_ns()
    ids = selected_ids(base, pool, policy, uid, router, isolated)
    after_selection = time.perf_counter_ns()
    if policy.name == "dense":
        corrected = expert.dense(base)
    else:
        corrected = expert.refine_selected(base, ids) if ids.numel() else base
    wave = adapter.synthesize(corrected)
    elapsed = (time.perf_counter_ns() - start) / 1e6
    expected = [[ids.numel(), 8, 28, 48]] if ids.numel() else []
    actual = calls.copy()
    if policy.name == "dense":
        if len(actual) != 1 or actual[0][:2] != [1, 8]:
            raise ValueError("dense control did not execute one full expert call")
    elif actual != expected:
        raise ValueError("observed expert dispatch does not match selected tiles")
    if policy.name != "dense" and not ids.numel() and corrected is not base:
        raise ValueError("zero selected patches changed the original spectrum identity")
    return corrected, wave, ids[0].tolist(), actual, elapsed, (after_selection - start) / 1e6


@torch.inference_mode()
def evaluate_case(
    adapter,
    expert,
    router,
    *,
    uid,
    speaker,
    base,
    target,
    restricted,
    isolated,
    benchmark=False,
    deadline=lambda: None,
) -> list[dict]:
    """Measure actual joint outputs and repeat the same route from the same cached spectrum."""
    full = patch_count(base.shape[-1])
    if (
        tuple(sorted(set(restricted))) != restricted
        or not restricted
        or len(restricted) < max(BUDGETS)
        or restricted[0] < 0
        or restricted[-1] >= full
        or set(restricted) != set(isolated)
    ):
        raise ValueError("restricted diagnostics do not match the frozen isolated-label pool")
    pools = {
        "restricted": CandidatePool(restricted, full, {}),
        "unrestricted": CandidatePool(tuple(range(full)), full, {}),
    }
    baseline_wave = adapter.synthesize(base)
    objective = Reconstruction(adapter, base, target)
    baseline = objective.score(base, baseline_wave)
    reference = target[0].cpu().numpy()
    rows = []
    calls = []
    handle = expert.expert.register_forward_hook(
        lambda _, inputs, __: calls.append(list(inputs[0].shape))
    )
    try:
        for policy in conditions():
            deadline()
            pool = pools[policy.scope]
            args = (adapter, expert, base, pool, policy, uid, router, isolated, calls)
            corrected, wave, tiles, observed, _, _ = _execute(*args)
            metrics = objective.score(corrected, wave)
            if not tiles and policy.name != "dense" and not torch.equal(wave, baseline_wave):
                raise ValueError("zero-dispatch waveform differs from the native baseline")
            alignment = pair_timing(reference, wave[0].cpu().numpy(), SAMPLE_RATE)
            utility = baseline["loss"] - metrics["loss"]
            row = {
                "uid": uid,
                "speaker": speaker,
                **asdict(policy),
                "sample_count": wave.shape[-1],
                "candidate_count": len(pool.ids),
                "full_grid_patches": full,
                "selected_tiles": tiles,
                "actual_patches": None if policy.name == "dense" else len(tiles),
                "expert_inputs": observed,
                "utility": utility,
                "harmful": utility < -NEAR_ZERO,
                "baseline_loss": baseline["loss"],
                "signal_safe": signal_safe(metrics),
                "alignment": {k: alignment[k] for k in ("peak_lag", "zero_lag_r", "passed")},
                **metrics,
            }
            if policy.scope == "restricted" and tiles:
                row["joint_minus_isolated_sum"] = utility - sum(isolated[i] for i in tiles)
            if benchmark and policy.name != "oracle" and row["signal_safe"]:
                times, routing = [], []
                for i in range(WARMUPS + REPEATS):
                    deadline()
                    z, measured, chosen, hook, elapsed, routing_ms = _execute(*args)
                    if (
                        chosen != tiles
                        or hook != observed
                        or (
                            i == 0
                            and (not torch.equal(measured, wave) or not torch.equal(z, corrected))
                        )
                    ):
                        raise ValueError(
                            "warmed timed condition differs from its quality measurement"
                        )
                    if i >= WARMUPS:
                        times.append(elapsed)
                        routing.append(routing_ms)
                row.update(warm_time_ms=times, warm_routing_ms=routing)
            rows.append(row)
    finally:
        handle.remove()
    return rows


def _macro(series, key):
    groups = defaultdict(list)
    for row in series:
        groups[row["speaker"]].append(row[key])
    return fmean(fmean(group) for group in groups.values())


def _non_dominated(cost_quality):
    selected = []
    for row in cost_quality:
        dominated = any(
            other["median_ms"] <= row["median_ms"]
            and other["utility"] >= row["utility"]
            and (other["median_ms"] < row["median_ms"] or other["utility"] > row["utility"])
            for other in cost_quality
        )
        if not dominated:
            selected.append(row)
    return selected


def aggregate(rows: list[dict], benchmark_uids: list[str]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["scope"], row["name"], row["budget"])].append(row)
    results, matched = [], []
    baseline_aligned = {
        r["uid"]
        for r in rows
        if r["scope"] == "restricted" and r["name"] == "baseline" and r["alignment"]["passed"]
    }
    for (scope, name, k), series in groups.items():
        aligned = [r for r in series if r["uid"] in baseline_aligned]
        patches = [r["actual_patches"] for r in series if r["actual_patches"] is not None]
        full = {
            "scope": scope,
            "name": name,
            "budget": k,
            "recordings": len(series),
            "speaker_macro_utility": _macro(series, "utility"),
            "baseline_macro_loss": _macro(series, "baseline_loss"),
            "macro_waveform_mae": _macro(series, "waveform_mae"),
            "macro_sc": _macro(series, "sc"),
            "macro_log_magnitude": _macro(series, "log_magnitude"),
            "macro_temporal_phase": _macro(series, "time"),
            "macro_frequency_phase": _macro(series, "frequency"),
            "aligned_recordings": len(aligned),
            "aligned_sensitivity_utility": _macro(aligned, "utility") if aligned else None,
            "alignment_passes": sum(r["alignment"]["passed"] for r in series),
            "harmful_count": sum(r["harmful"] for r in series),
            "harmful_fraction": fmean(r["harmful"] for r in series),
            "strictly_negative_count": sum(r["utility"] < 0 for r in series),
            "zero_dispatch_count": sum(p == 0 for p in patches),
            "mean_actual_patches": fmean(patches) if patches else None,
            "signal_unsafe_count": sum(not r["signal_safe"] for r in series),
            "utility_by_speaker": {
                speaker: fmean(r["utility"] for r in series if r["speaker"] == speaker)
                for speaker in sorted({r["speaker"] for r in series})
            },
        }
        results.append(full)
        paired = [r for r in series if r["uid"] in benchmark_uids and "warm_time_ms" in r]
        if (
            len(paired) == len(benchmark_uids)
            and benchmark_uids
            and all(r["signal_safe"] for r in paired)
        ):
            times = sorted(t for r in paired for t in r["warm_time_ms"])
            matched.append(
                {
                    "scope": scope,
                    "name": name,
                    "budget": k,
                    "uids": list(benchmark_uids),
                    "utility": _macro(paired, "utility"),
                    "median_ms": median(times),
                    "p95_ms": times[math.ceil(0.95 * len(times)) - 1],
                    "timed_trials": len(times),
                    "mean_actual_patches": None
                    if name == "dense"
                    else fmean(r["actual_patches"] for r in paired),
                    "median_selection_ms": median(t for r in paired for t in r["warm_routing_ms"]),
                }
            )
    safe_conditions = {
        (r["scope"], r["name"], r["budget"]) for r in results if not r["signal_unsafe_count"]
    }
    frontier = {
        scope: _non_dominated(
            [
                r
                for r in matched
                if r["scope"] == scope and (r["scope"], r["name"], r["budget"]) in safe_conditions
            ]
        )
        for scope in ("restricted", "unrestricted")
    }
    index = {(r["scope"], r["name"], r["budget"]): r for r in results}
    timed = {(r["scope"], r["name"], r["budget"]): r for r in matched}
    adaptive_vs_fixed = []
    learned_vs_heuristics = []
    for scope in ("restricted", "unrestricted"):
        for k in BUDGETS[1:]:
            key = (scope, "learned-adaptive", k)
            fixed_key = (scope, "learned-fixed", k)
            if key not in index or fixed_key not in index:
                continue
            adaptive, fixed = index[key], index[fixed_key]
            adaptive_vs_fixed.append(
                {
                    "scope": scope,
                    "maximum_budget": k,
                    "actual_adaptive_mean": adaptive["mean_actual_patches"],
                    "zero_patch_fraction": adaptive["zero_dispatch_count"] / adaptive["recordings"],
                    "harmful_adaptive_fraction": adaptive["harmful_fraction"],
                    "harmful_fixed_fraction": fixed["harmful_fraction"],
                    "adaptive_minus_fixed_utility": adaptive["speaker_macro_utility"]
                    - fixed["speaker_macro_utility"],
                    "adaptive_minus_fixed_median_ms": timed[key]["median_ms"]
                    - timed[fixed_key]["median_ms"]
                    if key in timed and fixed_key in timed
                    else None,
                }
            )
            for learned in (fixed_key, key):
                comparisons = {}
                for name in ("energy", "uniform", *[f"random-{seed}" for seed in RANDOM_SEEDS]):
                    control = (scope, name, k)
                    if control not in index:
                        continue
                    comparisons[name] = {
                        "utility_difference": index[learned]["speaker_macro_utility"]
                        - index[control]["speaker_macro_utility"],
                        "median_ms_difference": timed[learned]["median_ms"]
                        - timed[control]["median_ms"]
                        if learned in timed and control in timed
                        else None,
                    }
                learned_vs_heuristics.append(
                    {"scope": scope, "budget": k, "learned": learned[1], "controls": comparisons}
                )
    return {
        "all_dev": results,
        "matched_quality_latency": matched,
        "nondominated_by_scope": frontier,
        "adaptive_vs_fixed": adaptive_vs_fixed,
        "learned_vs_heuristics": learned_vs_heuristics,
        "alignment_baseline_pass_ids": sorted(baseline_aligned),
        "timing_boundary": (
            "CPU from cached complex spectrum through selection, expert, fusion and native iSTFT"
        ),
    }


@torch.inference_mode()
def excursion_evidence(adapter, expert, base, ids: list[int]) -> dict:
    """Locate range excursions without altering native audio or caching waveforms."""

    def indices(wave):
        w = wave[0]
        offsets = ((w < PCM16_LOW) | (w > PCM16_HIGH)).nonzero().flatten().tolist()
        return {int(i): float(w[i]) for i in offsets}

    first = indices(adapter.synthesize(base))
    patches = []
    for tile in ids:
        tuned = expert.refine_selected(
            base, torch.tensor([[tile]], dtype=torch.long, device=base.device)
        )
        later = indices(adapter.synthesize(tuned))
        patches.append(
            {
                "tile": tile,
                "excursions": later,
                "new_positions": sorted(set(later) - set(first)),
                "removed_positions": sorted(set(first) - set(later)),
                "worsened_positions": sorted(
                    i for i in set(later) & set(first) if abs(later[i]) > abs(first[i])
                ),
            }
        )
    return {
        "pcm16_limits": [PCM16_LOW, PCM16_HIGH],
        "frozen_base_excursions": first,
        "single_patch_interventions": patches,
    }


def run(args):
    start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)

    def deadline():
        if time.monotonic() - start >= args.max_seconds:
            raise TimeoutError(
                "N4.3 budget exhausted; sealed plan and completed recording reports preserved"
            )

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    seal_path = args.cache / "cache.json"
    seal = read_pinned(seal_path, CACHE_SEAL)
    if seal["producer"]["commit"] != CACHE_PRODUCER or seal["producer"]["backbone"] != BACKBONE:
        raise ValueError("historical fit-cache producer changed")
    admission = read_pinned(args.admission, args.admission_sha256)
    expected, _ = derive(args.parent, seal_path)
    if admission != expected:
        raise ValueError(
            "evaluation admission does not match the independently replayed TRAIN cohort"
        )
    router, meta = load_router(args.router, args.router_sha256)
    if (
        admission["schema"] != SCHEMA
        or not admission["fit_allowed"]
        or meta["label_origin"] != FIT
        or meta["admission_schema"] != SCHEMA
        or meta["admission_sha256"] != args.admission_sha256
        or meta["revised_labels_sha256"] != admission["revised_labels_sha256"]
        or meta["cache_sha256"] != CACHE_SEAL
    ):
        raise ValueError("evaluation requires this amended TRAIN-only router and admission")
    dev = read_pinned(args.parent / "dev-candidates.json", PARENT["dev_plan_sha256"])
    old = read_pinned(args.parent / "dev-utility.json", PARENT["dev_utility_sha256"])
    dev_uids = frozen_cohorts(seal)[SELECT]
    if (
        dev["role"] != SELECT
        or dev["objective"] != OBJECTIVE
        or old["plan_sha256"] != PARENT["dev_plan_sha256"]
        or any([r["uid"] for r in doc["records"]] != dev_uids for doc in (dev, old))
    ):
        raise ValueError("selection DEV does not match the frozen comparison cohort")
    ranked = sorted(dev_uids, key=lambda uid: (seal["records"][uid]["frames"], uid))
    benchmarks = [ranked[0], ranked[len(ranked) // 2], ranked[-1]]
    plan = {
        "schema": SWEEP_SCHEMA,
        "cache_sha256": CACHE_SEAL,
        "router_sha256": args.router_sha256,
        "admission_sha256": args.admission_sha256,
        "parent_dev_plan_sha256": PARENT["dev_plan_sha256"],
        "objective": OBJECTIVE,
        "budgets": BUDGETS,
        "fixed_zero_aliases": list(COMMON) + ["oracle"],
        "adaptive_rule": "score all eligible candidates once, dispatch up to K with score > 0",
        "conditions": [asdict(x) for x in conditions()],
        "random_seeds": RANDOM_SEEDS,
        "benchmark_uids": benchmarks,
        "warmups_per_policy": WARMUPS,
        "repeats_per_policy": REPEATS,
    }
    seal_plan = write_json(args.output / "evaluation-plan.json", plan)
    adapter, expert = load_frozen(args.model, args.expert)
    router_digest = _tensor_hash(router.state_dict().items())
    allocation = verify_allocation(args.manifest, args.allocation)
    if args.inspect_exclusions:
        reader = Cache(
            args.cache, CACHE_SEAL, allocation, "train-dev", fit_only=True, before_read=deadline
        )
        training = read_pinned(args.parent / "train-candidates.json", PARENT["train_plan_sha256"])
        by_uid = {row["uid"]: row for row in training["records"]}
        inspection = {}
        for exclusion in admission["cohort"]["baseline_exclusions"]:
            deadline()
            uid = exclusion["uid"]
            base, _ = reader.load(uid)
            inspection[uid] = excursion_evidence(adapter, expert, base, by_uid[uid]["ids"])
        write_json(args.output / "excluded-baseline-excursions.json", inspection)
    cache = Cache(args.cache, CACHE_SEAL, allocation, "train-dev", before_read=deadline)
    records = args.output / "per-recording"
    records.mkdir()
    rows = []
    for frozen, prior in zip(dev["records"], old["records"], strict=True):
        deadline()
        uid = frozen["uid"]
        item = cache.items[uid]
        base, target = cache.load(uid)
        if (
            item.purpose != SELECT
            or item.speaker != frozen["speaker"]
            or item.speaker != prior["speaker"]
            or base.shape[-1] != frozen["frames"]
        ):
            raise ValueError("verified DEV recording changed role or geometry")
        case = evaluate_case(
            adapter,
            expert,
            router,
            uid=uid,
            speaker=item.speaker,
            base=base,
            target=target,
            restricted=tuple(frozen["ids"]),
            isolated={r["tile"]: r["utility"] for r in prior["isolated"]},
            benchmark=uid in benchmarks,
            deadline=deadline,
        )
        write_json(records / f"{uid}.json", case)
        rows.extend(case)
    check_backbone(adapter, BACKBONE)
    if (
        _tensor_hash(expert.state_dict().items()) != EXPERT_WEIGHTS
        or _tensor_hash(router.state_dict().items()) != router_digest
    ):
        raise ValueError("frozen expert or fitted router changed during evaluation")
    summary = aggregate(rows, benchmarks)
    if summary["alignment_baseline_pass_ids"] != sorted(old["aligned_baseline_ids"]):
        raise ValueError("native baseline alignment classifications differ from the frozen study")
    write_json(
        args.output / "sweep-summary.json",
        dict(
            summary,
            evaluation_plan_sha256=seal_plan,
            frozen_backbone=BACKBONE,
            frozen_expert=EXPERT_WEIGHTS,
            frozen_router=router_digest,
            config_sha256=hashlib.sha256(canonical_json(plan)).hexdigest(),
            elapsed_seconds=time.monotonic() - start,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "cache",
        "manifest",
        "allocation",
        "model",
        "expert",
        "router",
        "parent",
        "admission",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--router-sha256", required=True)
    parser.add_argument("--admission-sha256", required=True)
    parser.add_argument("--max-seconds", type=int, default=1500)
    parser.add_argument("--inspect-exclusions", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.max_seconds <= 1500:
        parser.error("--max-seconds must be between 1 and 1500")
    run(args)


if __name__ == "__main__":
    main()
