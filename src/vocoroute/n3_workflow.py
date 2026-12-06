"""Offline commands for a future recorded cache, matched fit, and blinded listening."""

import argparse
import math
import random
import re
import secrets
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from data.invariants import REAL_CONDITION
from data.preprocess import band_limit_comparison_set, resample_with_spec
from vocoders.vocos import VOCOS_RESAMPLER

from .n3_data import (
    LISTEN,
    Cache,
    code_hashes,
    digest,
    prepare_native_cache,
    producer_record,
    verify_allocation,
)
from .n3_expert import (
    WEIGHTS,
    backbone_hashes,
    check_backbone,
    evaluate_prediction,
    initialize_arms,
    losses,
    predict,
    verify_zero,
    weighted,
)
from .n3_train import (
    ALLOCATED_LIMIT,
    ARMS,
    CHECKPOINT,
    FIRST_PROFILE_WORK_SECONDS,
    GPU_BUDGET_SECONDS,
    INTERNAL_SECONDS,
    LISTENING_RULE,
    MAX_FRAMES,
    OPTIMIZER,
    PARITY_FRAMES,
    PARITY_TOLERANCES,
    RESERVED_LIMIT,
    SAVE_SECONDS,
    TIMEOUT_SECONDS,
    TYPICAL_FRAMES,
    BudgetExhausted,
    Config,
    Deadline,
    FitApproval,
    calibrate_train,
    dev_metrics,
    listening_epoch,
    protocol_sha256,
    read_state,
    run_matched,
    save_state,
    training_spec,
)
from .refinement import patch_count
from .training_config import canonical_json
from .training_device import accelerator_record, training_runtime
from .vctk_prepare import write_json
from .vocos_adapter import HOP, SAMPLE_RATE, VocosAdapter, load_vocos, verify_native_parity
from .vocos_feasibility import PLAYBACK_RATE
from .vocos_listening import pair_timing, write_clip, write_ratings

LABELS = ("A", "B", "C")


def admission(profile: dict, *, elapsed: float, config: Config, dev: int, fit: int) -> dict:
    """Use conservative measured maxima and leave checkpoint/save margin."""
    io_seconds = profile["checkpoint_io_seconds"]
    cache_seconds = profile["cache_read_seconds"]
    if any(
        not math.isfinite(value) or value < 0
        for value in (
            elapsed,
            io_seconds,
            cache_seconds,
            profile.get("fit_initialization_seconds", 0.0),
            profile["matched_update_seconds"],
            profile["dev_triplet_seconds"],
        )
    ) or not all(profile[name] > 0 for name in ("matched_update_seconds", "dev_triplet_seconds")):
        raise ValueError("invalid N3 GPU timing evidence")
    groups = min(config.updates, config.epochs * ((fit + 1) // 2))
    projected = (groups + config.epochs + 3) * io_seconds
    projected += groups * (profile["matched_update_seconds"] + 2 * cache_seconds)
    projected += (config.epochs + 1) * dev * (profile["dev_triplet_seconds"] + cache_seconds)
    projected += profile.get("fit_initialization_seconds", 0.0)
    remaining = min(config.wall_seconds, INTERNAL_SECONDS) - elapsed - SAVE_SECONDS
    memory_ok = (
        0 < profile["peak_allocated"] <= ALLOCATED_LIMIT
        and 0 < profile["peak_reserved"] <= RESERVED_LIMIT
        and profile["peak_allocated"] <= profile["peak_reserved"]
    )
    return {
        "admitted": memory_ok and remaining >= projected,
        "seconds_available_for_fit": remaining,
        "projected_fit_seconds": projected,
        "elapsed_seconds": elapsed,
        "save_margin_seconds": SAVE_SECONDS,
        "checkpoint_io_allowance_per_update": io_seconds,
        "cache_read_allowance_per_example": cache_seconds,
        "allocated_limit_bytes": ALLOCATED_LIMIT,
        "reserved_limit_bytes": RESERVED_LIMIT,
        "internal_seconds": INTERNAL_SECONDS,
        "execution_timeout_seconds": TIMEOUT_SECONDS,
        "planned_gpu_charge_seconds": GPU_BUDGET_SECONDS,
    }


def trained_fp32_parity(adapter, experts, spectrum) -> dict:
    """Validate the FP32 paths, with forward hooks observing real tile dispatch."""
    if spectrum.dtype != torch.complex64 or spectrum.shape != (1, 513, PARITY_FRAMES):
        raise ValueError("unexpected N3 bounded parity fixture")
    count = patch_count(PARITY_FRAMES)
    scores = torch.arange(count, device=spectrum.device, dtype=torch.float32)[None]
    reports = {}
    for arm, model in experts.items():
        calls = []

        def observe(_module, inputs, output, *, calls=calls, arm=arm):
            calls.append(tuple(inputs[0].shape))
            if arm == "B" and output[:, 0].count_nonzero():
                raise ValueError("phase-only GPU parity produced nonzero log-gain")

        handle = model.expert.register_forward_hook(observe)
        try:
            with torch.no_grad():
                bypass = model(spectrum, None, 0)
                subset = model(spectrum, scores, 3)
            if (
                not torch.equal(bypass.spectrum, spectrum)
                or bypass.patch_ids.numel()
                or not torch.equal(subset.patch_ids, scores.long().flip(1)[:, :3])
                or [shape[0] for shape in calls] != [3]
            ):
                raise ValueError("N3 zero/selected expert dispatch mismatch")
            base = spectrum.detach().requires_grad_()
            leaves = (base, *model.parameters())
            dense = model.dense(base)
            tiled = model(base, scores, count).spectrum
            if [shape[0] for shape in calls] != [3, 1, count] or calls[0][1:] != calls[2][1:]:
                raise ValueError("N3 dense/all-tile expert dispatch mismatch")
            for corrected in (dense, tiled, subset.spectrum):
                if not torch.equal(corrected[:, [0, -1]], base[:, [0, -1]]):
                    raise ValueError("N3 FP32 parity altered native complex endpoints")
            wave_dense, wave_tiled = adapter.synthesize(dense), adapter.synthesize(tiled)
            dense_grads = torch.autograd.grad(wave_dense.square().sum(), leaves)
            tiled_grads = torch.autograd.grad(wave_tiled.square().sum(), leaves)

            def compare(name, first, second):
                atol, rtol = PARITY_TOLERANCES[name]
                if not first.isfinite().all() or not second.isfinite().all():
                    raise ValueError(f"nonfinite N3 FP32 {name} parity")
                torch.testing.assert_close(first, second, atol=atol, rtol=rtol)
                return float((first.detach() - second.detach()).abs().max())

            if not all(
                any(g.count_nonzero() for g in grads[1:]) for grads in (dense_grads, tiled_grads)
            ):
                raise ValueError("N3 FP32 parity exercised no expert parameter gradients")
            reports[arm] = {
                "spectrum_max_abs": compare("spectrum", dense, tiled),
                "waveform_max_abs": compare("waveform", wave_dense, wave_tiled),
                "input_gradient_max_abs": compare("gradient", dense_grads[0], tiled_grads[0]),
                "parameter_gradient_max_abs": max(
                    compare("gradient", a, b)
                    for a, b in zip(dense_grads[1:], tiled_grads[1:], strict=True)
                ),
                "dispatch_batches": [shape[0] for shape in calls],
            }
        finally:
            handle.remove()
    return reports


def gpu_profile(
    adapter, device, output: Path, deadline: Deadline, config: Config, fit: int, dev: int
) -> dict:
    """Future CUDA-only smoke. Fit the probe expert solely to synthetic data."""
    if device.type != "cuda" or device.index != 0:
        raise ValueError("N3 GPU preflight requires explicit cuda:0")
    record = accelerator_record(device)
    if "T4" not in record["name"]:
        raise ValueError("the provisioned accelerator does not match planned T4 hardware")
    deadline.require("GPU probe model transfer")
    adapter.to(device).eval()
    before = backbone_hashes(adapter)
    torch.cuda.reset_peak_memory_stats(device)
    update_times, eval_times, setup_times = [], [], []
    parity = {}
    for frames in (TYPICAL_FRAMES, MAX_FRAMES):
        deadline.require(
            "synthetic profile setup", max(setup_times, default=FIRST_PROFILE_WORK_SECONDS)
        )
        setup_start = deadline.clock()
        samples = (frames - 1) * HOP
        target = (0.05 * torch.arange(samples, device=device).mul(0.07).sin())[None]
        verify_native_parity(adapter, target)
        with torch.no_grad():
            spectrum = adapter(target).spectrum
        if spectrum.shape != (1, 513, frames):
            raise ValueError("GPU admission fixture does not match the declared shape")
        experts = initialize_arms(20260907, device)
        optimizers = {
            arm: torch.optim.AdamW(experts[arm].parameters(), **OPTIMIZER) for arm in ARMS
        }
        verify_zero(adapter, spectrum, experts)
        check_backbone(adapter, before, optimizers.values())
        torch.cuda.synchronize(device)
        setup_times.append(deadline.clock() - setup_start)
        for trial in range(4):
            deadline.require(
                "synthetic profile optimizer update",
                max(update_times, default=FIRST_PROFILE_WORK_SECONDS),
            )
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            for _ in range(2):
                for arm in ARMS:
                    pred = predict(adapter, spectrum, experts[arm])
                    objective = weighted(losses(adapter, pred, target))
                    if not objective.isfinite():
                        raise ValueError("nonfinite synthetic GPU admission loss")
                    (objective / 2).backward()
            for arm in ARMS:
                if trial == 0 and not experts[arm].expert.head.weight.grad.count_nonzero():
                    raise ValueError("synthetic GPU output head has no training gradient")
                torch.nn.utils.clip_grad_norm_(
                    experts[arm].parameters(),
                    1.0,
                    error_if_nonfinite=True,
                )
                optimizers[arm].step()
                optimizers[arm].zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            update_seconds = time.perf_counter() - start
            deadline.require(
                "synthetic profile DEV triplet", max(eval_times, default=FIRST_PROFILE_WORK_SECONDS)
            )
            start = time.perf_counter()
            with torch.no_grad():
                for arm in LABELS:
                    dev_metrics(
                        adapter, spectrum, predict(adapter, spectrum, experts.get(arm)), target
                    )
            torch.cuda.synchronize(device)
            dev_seconds = time.perf_counter() - start
            if trial:
                update_times.append(update_seconds)
                eval_times.append(dev_seconds)
        if frames == TYPICAL_FRAMES:
            if not all(model.expert.head.weight.count_nonzero() for model in experts.values()):
                raise ValueError("synthetic GPU parity requires updated expert output heads")
            deadline.require("trained FP32 dense/all-tile parity", max(update_times))
            start = deadline.clock()
            parity = trained_fp32_parity(adapter, experts, spectrum[:, :, :PARITY_FRAMES])
            torch.cuda.synchronize(device)
            parity_seconds = deadline.clock() - start
        check_backbone(adapter, before, optimizers.values())
    # Include both optimizer states and a conservative allowance for the final
    # event and DEV history in the atomic checkpoint write benchmark.
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_seconds = []
    # Budget growing histories from run cardinality and include all stored epoch weights.
    history_bytes = max(8 * 1024**2, 2048 * (config.epochs * fit + (config.epochs + 1) * dev))
    checkpoint_state = {
        "models": {arm: experts[arm].state_dict() for arm in ARMS},
        "optimizers": {arm: optimizers[arm].state_dict() for arm in ARMS},
        "epoch_weights": {
            str(epoch): {
                arm: {k: v.detach().cpu().clone() for k, v in experts[arm].state_dict().items()}
                for arm in ARMS
            }
            for epoch in range(config.epochs + 1)
        },
        "history_storage_probe": bytes(history_bytes),
    }
    with tempfile.TemporaryDirectory(dir=output, prefix=".admission-") as scratch:
        for _ in range(3):
            deadline.require(
                "checkpoint I/O profile",
                max(checkpoint_seconds, default=FIRST_PROFILE_WORK_SECONDS),
            )
            start = time.perf_counter()
            save_state(Path(scratch) / CHECKPOINT, checkpoint_state)
            checkpoint_seconds.append(time.perf_counter() - start)
    return {
        "accelerator": record,
        "backbone": before,
        "frames": [TYPICAL_FRAMES, MAX_FRAMES],
        "trained_fp32_parity": parity,
        "parity_frames": PARITY_FRAMES,
        "parity_seconds": parity_seconds,
        "parity_tolerances_atol_rtol": PARITY_TOLERANCES,
        "fit_initialization_seconds": max(setup_times),
        "checkpoint_history_bytes_probed": history_bytes,
        "matched_update_trials_seconds": update_times,
        "dev_triplet_trials_seconds": eval_times,
        "matched_update_seconds": max(update_times),
        "dev_triplet_seconds": max(eval_times),
        "checkpoint_io_trials_seconds": checkpoint_seconds,
        "checkpoint_io_seconds": max(checkpoint_seconds),
        "peak_allocated": torch.cuda.max_memory_allocated(device),
        "peak_reserved": torch.cuda.max_memory_reserved(device),
    }


def listen_order(uids, seed: int) -> list:
    rng = random.Random(seed)
    names, conditions = sorted(uids), list(LABELS)
    rng.shuffle(names)
    rng.shuffle(conditions)
    order = []
    for i, uid in enumerate(names):
        block, offset = divmod(i, len(conditions))
        labels = conditions if block % 2 == 0 else conditions[::-1]
        order.append((uid, labels[offset:] + labels[:offset]))
    return order


@torch.inference_mode()
def assemble(
    cache: Cache,
    adapter,
    checkpoint: Path,
    checkpoint_pin: str,
    output: Path,
    *,
    listeners: int,
    seed: int,
) -> dict:
    if (
        cache.scope != "listening"
        or len(cache.items) != 10
        or any(item.purpose != LISTEN for item in cache.items.values())
    ):
        raise ValueError("listening requires the separate ten-record DEV cache")
    if type(listeners) is not int or listeners < 1:
        raise ValueError("listening requires a positive declared listener count")
    if output.resolve().is_relative_to(cache.root.resolve()):
        raise ValueError("listening output must be separate from its input cache")
    adapter.cpu().eval()
    frozen = backbone_hashes(adapter)
    state = read_state(checkpoint, checkpoint_pin)
    provenance = state["identity"]
    fit_identity = provenance["cache_identity"]
    if (
        provenance["backbone"] != frozen
        or cache.producer["backbone"] != frozen
        or fit_identity != {**cache.identity, "scope": "train-dev"}
    ):
        raise ValueError("listening backbone or allocation differs from fitted arms")
    selected = listening_epoch(state["history"], state["epoch_weights"])
    if selected is None:
        raise ValueError("listening requires a matched, completed epoch with an eligible expert")
    epoch = selected["epoch"]
    experts = initialize_arms(provenance["config"]["seed"], torch.device("cpu"))
    for arm in ARMS:
        experts[arm].load_state_dict(state["epoch_weights"][str(epoch)][arm], strict=True)
        experts[arm].eval()
    reports, pairs = {}, {}
    for uid, item in sorted(cache.items.items()):
        spectrum, target = cache.load(uid)
        reference = target[0].numpy()
        playback_ref = resample_with_spec(reference, SAMPLE_RATE, PLAYBACK_RATE, VOCOS_RESAMPLER)
        waves = {REAL_CONDITION: playback_ref}
        reports[uid] = {}
        for arm in LABELS:
            rendered = predict(adapter, spectrum, experts.get(arm))
            metrics = evaluate_prediction(adapter, spectrum, rendered, target)
            wave = rendered.wave[0].numpy()
            playback = resample_with_spec(wave, SAMPLE_RATE, PLAYBACK_RATE, VOCOS_RESAMPLER)
            if (
                len(wave) != item.supported_samples
                or len(playback) != len(playback_ref)
                or metrics["pcm16_out_of_range"]
                or metrics["new_cap_crossings"]
                or not np.isfinite(playback).all()
            ):
                raise ValueError(f"listening length, amplitude or cap gate failed: {uid}/{arm}")
            reports[uid][arm] = {
                "native": pair_timing(reference, wave, SAMPLE_RATE),
                "playback": pair_timing(playback_ref, playback, PLAYBACK_RATE),
            }
            waves[arm] = playback
        pairs[uid] = band_limit_comparison_set(waves)
    output.mkdir(parents=True, exist_ok=False)
    timing_pin = write_json(output / "alignment.json", reports)
    if any(
        not report["passed"]
        for row in reports.values()
        for arm in row.values()
        for report in arm.values()
    ):
        return {"status": "blocked_by_alignment", "timing_sha256": timing_pin}
    if any(
        np.max(pair[arm]) > 32767 / 32768 or np.min(pair[arm]) < -1
        for pair in pairs.values()
        for arm in LABELS
    ):
        raise ValueError("common-band listening audio exceeds PCM16 range")
    clips = {}
    for i, (uid, order) in enumerate(listen_order(pairs, seed), 1):
        for j, arm in enumerate(order, 1):
            name = f"set-{i:02}/clip-{j:02}.wav"
            clips[name] = {
                "uid": uid,
                "condition": arm,
                **write_clip(output / "clips" / name, pairs[uid][arm], PLAYBACK_RATE, pcm16=True),
            }
    key_pin = write_json(output / "private-condition-key.json", {"seed": seed, "clips": clips})
    write_ratings(output / "clips" / "ratings.csv", clips)
    check_backbone(adapter, frozen)
    receipt = {
        "status": "ready_for_listening",
        "planned_listeners": listeners,
        "two_listener_gate_available": listeners >= 2,
        "preliminary_only": listeners < 2,
        "epoch": epoch,
        "updates": selected["updates"],
        "epoch_rule": LISTENING_RULE,
        "cache_sha256": cache.pin,
        "checkpoint_payload_sha256": checkpoint_pin,
        "key_sha256": key_pin,
        "timing_sha256": timing_pin,
        "eligible_arms": [arm for arm in ARMS if selected["summary"][arm]["eligible"]],
        "individual_best_epochs": {
            arm: state["best"][arm]["rank"][1] if arm in state["best"] else None for arm in ARMS
        },
    }
    write_json(output / "listening-receipt.json", receipt)
    return receipt


def _record_code(commit: str, code_pin: str) -> None:
    if (
        re.fullmatch(r"[0-9a-f]{40}", commit) is None
        or digest(canonical_json(code_hashes())) != code_pin
    ):
        raise ValueError("record commands need a commit and independently pinned source closure")


def fit_gpu(args, started: float) -> None:
    from .n3_data import FIT, SELECT

    config = Config()
    job_start = args.job_started_monotonic
    if not math.isfinite(job_start) or not 0 <= job_start <= started:
        raise ValueError("GPU job needs its original start on this host's monotonic clock")
    if args.output.resolve().is_relative_to(args.cache.resolve()):
        raise ValueError("training output must be separate from its cache")
    deadline = Deadline(job_start, config.wall_seconds, SAVE_SECONDS)
    checkpoint = args.output / CHECKPOINT
    if checkpoint.exists() != bool(args.resume_payload_sha256) or (
        checkpoint.exists() != (args.prior_elapsed_seconds is not None)
    ):
        raise ValueError("a RECORD resume requires a checkpoint pin and trusted prior elapsed time")
    try:
        deadline.require("approval and source verification")
        approval = FitApproval.load(
            args.authorization, args.authorization_sha256, args.calibration_receipt
        )
        _record_code(args.commit, args.code_sha256)
        if checkpoint.exists():
            old = read_state(checkpoint, args.resume_payload_sha256)
            prior = args.prior_elapsed_seconds
            if not math.isfinite(prior) or prior < old["elapsed"]:
                raise ValueError("prior elapsed time is below the pinned checkpoint's elapsed time")
            deadline.prior = prior
            if (
                old["identity"]["training_authorization_sha256"] != approval.sha256
                or old["identity"]["cache_sha256"] != args.cache_sha256
            ):
                raise ValueError("resume checkpoint differs from the authorized fit")
        deadline.require("allocation and cache verification")
        allocation = verify_allocation(args.manifest, args.allocation)
        deadline.require("cache inventory verification")
        cache = Cache(
            args.cache,
            args.cache_sha256,
            allocation,
            "train-dev",
            before_read=lambda: deadline.require("cache payload verification"),
        )
        if cache.producer["mode"] != "record":
            raise ValueError("record commands refuse synthetic caches")
        deadline.require("official Vocos initialization", FIRST_PROFILE_WORK_SECONDS)
        adapter = VocosAdapter(load_vocos(args.model))
        frozen = backbone_hashes(adapter)
        approval.verify(cache, frozen, config, args.commit)
        if frozen != cache.producer["backbone"]:
            raise ValueError("authorized cache differs from the mounted frozen Vocos")
        deadline.require("admission profiling")
        fit = sum(r.purpose == FIT for r in cache.items.values())
        dev = sum(r.purpose == SELECT for r in cache.items.values())
        with training_runtime("cuda") as device:
            profile = gpu_profile(adapter, device, args.output, deadline, config, fit, dev)
            largest = sorted(cache.items, key=lambda uid: (-cache.items[uid].frames, uid))[:4]
            read_times = []
            for uid in largest:
                deadline.require(
                    "cache read profile", max(read_times, default=FIRST_PROFILE_WORK_SECONDS)
                )
                start = deadline.clock()
                example = cache.load(uid)
                _ = tuple(tensor.to(device) for tensor in example)
                torch.cuda.synchronize(device)
                read_times.append(deadline.clock() - start)
            del _, example
            profile["cache_read_trials_seconds"] = read_times
            profile["cache_read_seconds"] = max(read_times)
            profile["peak_allocated"] = torch.cuda.max_memory_allocated(device)
            profile["peak_reserved"] = torch.cuda.max_memory_reserved(device)
        report = admission(profile, elapsed=deadline.elapsed(), config=config, fit=fit, dev=dev)
        write_json(
            args.output / f"admission-{time.time_ns()}.json",
            {"measurements": profile, "authorization_sha256": approval.sha256, **report},
        )
        if not report["admitted"]:
            raise BudgetExhausted(
                "GPU training admission declined. See the measured preflight receipt."
            )
        deadline.require("projected fitting and evaluation", report["projected_fit_seconds"])
        run_matched(
            cache,
            adapter,
            config,
            args.output,
            kind="cuda",
            deadline=deadline,
            timing=profile,
            approval=approval,
            commit=args.commit,
            resume_pin=args.resume_payload_sha256,
        )
    except BudgetExhausted as error:
        write_json(
            args.output / f"budget-stop-{time.time_ns()}.json",
            {
                "reason": str(error),
                "elapsed_seconds": deadline.elapsed(),
                "paired_checkpoint_exists": checkpoint.exists(),
            },
        )
        raise SystemExit(str(error)) from error


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("code-identity")
    modes.add_parser("fit-spec")
    inspect = modes.add_parser("verify-allocation")
    for name in ("manifest", "allocation"):
        inspect.add_argument(name, type=Path)
    for mode in ("prepare-cache", "fit-gpu", "calibrate", "listen"):
        sub = modes.add_parser(mode)
        for name in ("manifest", "allocation", "model", "output"):
            sub.add_argument(name, type=Path)
        for option in ("--commit", "--code-sha256"):
            sub.add_argument(option, required=True)
        if mode == "prepare-cache":
            sub.add_argument("--scope", choices=("train-dev", "listening"), required=True)
            sub.add_argument("--native", type=Path, required=True)
        else:
            sub.add_argument("--cache", type=Path, required=True)
            sub.add_argument("--cache-sha256", required=True)
        if mode in ("calibrate", "listen"):
            sub.add_argument("--checkpoint", type=Path, required=mode == "listen")
            sub.add_argument("--checkpoint-sha256", required=mode == "listen")
        if mode == "fit-gpu":
            sub.add_argument("--job-started-monotonic", type=float, required=True)
            sub.add_argument("--resume-payload-sha256")
            sub.add_argument("--prior-elapsed-seconds", type=float)
            sub.add_argument("--authorization", type=Path, required=True)
            sub.add_argument("--authorization-sha256", required=True)
            sub.add_argument("--calibration-receipt", type=Path, required=True)
        if mode == "listen":
            sub.add_argument("--listeners", type=int, required=True)
    args = parser.parse_args()
    if args.mode == "code-identity":
        print(digest(canonical_json(code_hashes())))
        return
    if args.mode == "fit-spec":
        spec = {
            "training": training_spec(Config()),
            "weights": WEIGHTS,
            "protocol_sha256": protocol_sha256(),
        }
        print(canonical_json(spec).decode())
        return
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.mode == "fit-gpu":
        fit_gpu(args, started)
        return
    allocation = verify_allocation(args.manifest, args.allocation)
    if args.mode == "verify-allocation":
        print(f"{len(allocation.items)} pinned metadata records")
        return
    _record_code(args.commit, args.code_sha256)
    adapter = VocosAdapter(load_vocos(args.model))
    if args.mode == "prepare-cache":
        result = prepare_native_cache(
            allocation,
            args.scope,
            args.native,
            args.output,
            adapter,
            producer=producer_record(adapter, commit=args.commit),
        )
        print(result)
        return
    cache = Cache(
        args.cache,
        args.cache_sha256,
        allocation,
        "listening" if args.mode == "listen" else "train-dev",
        fit_only=args.mode == "calibrate",
    )
    if cache.producer["mode"] != "record":
        raise ValueError("record commands refuse synthetic caches")
    if args.mode == "calibrate":
        result = calibrate_train(
            cache,
            adapter,
            code={"commit": args.commit, "code_sha256": args.code_sha256},
            checkpoint=args.checkpoint,
            pin=args.checkpoint_sha256,
        )
        write_json(args.output, result)
    else:
        result = assemble(
            cache,
            adapter,
            args.checkpoint,
            args.checkpoint_sha256,
            args.output,
            listeners=args.listeners,
            seed=secrets.randbits(128),
        )
        if result["status"] != "ready_for_listening":
            raise SystemExit("listening export blocked by its pair-level gate")


if __name__ == "__main__":
    main()
