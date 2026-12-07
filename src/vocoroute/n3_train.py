"""Matched expert fitting and checksummed, atomic paired resume."""

import hashlib
import io
import math
import os
import random
import re
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

import torch

from .n3_data import FIT, SELECT, Cache, _bytes, code_hashes, digest, runtime_record
from .n3_expert import (
    CAP,
    GAIN_POLICY,
    WEIGHTS,
    backbone_hashes,
    check_backbone,
    evaluate_prediction,
    gradient_contributions,
    initialize_arms,
    losses,
    predict,
    verify_zero,
    weighted,
)
from .training_config import canonical_json, finite_number, is_sha256, parse_json
from .training_device import accelerator_record, training_runtime
from .vctk_prepare import write_json
from .vocos_adapter import MAGNITUDE_CAP, SAMPLE_RATE
from .vocos_listening import pair_timing

ARMS = ("B", "C")
PRIMARY = ("sc", "time", "frequency")
SECONDARY = ("log_magnitude", "absolute_phase", "consistency", "waveform_mae")
FLOOR = 1e-4
MAGIC = b"vocoroute-n3.1-matched-v1\n"
CHECKPOINT = "paired-state.bin"
ACCUMULATE = 2
ALLOCATED_LIMIT = 6 * 1024**3
RESERVED_LIMIT = 8 * 1024**3
CHECKPOINT_LIMIT = 64 * 1024**2
INTERNAL_SECONDS = 21 * 60
TIMEOUT_SECONDS = 25 * 60
GPU_BUDGET_SECONDS = 30 * 60
SAVE_SECONDS = 60
MAX_FRAMES = 1296
TYPICAL_FRAMES = 308
PARITY_FRAMES = 49
FIRST_PROFILE_WORK_SECONDS = 5.0
PARITY_TOLERANCES = {
    "spectrum": (2e-5, 3e-5),
    "waveform": (2e-6, 3e-5),
    "gradient": (2e-4, 5e-4),
}
LISTENING_RULE = "lowest mean B/C DEV J, then earliest safe complete epoch, any eligible"
CALIBRATION_SCHEMA = "vocoroute-n3.1.1-calibration-v1"
AUTHORIZATION_SCHEMA = "vocoroute-n3.1.1-training-authorization-v1"


class BudgetExhausted(RuntimeError):
    """The measured remaining time cannot accommodate the next operation."""


@dataclass
class Deadline:
    started: float
    limit: float
    saving: float
    clock: Callable[[], float] = time.monotonic
    prior: float = 0.0

    def elapsed(self) -> float:
        return self.prior + self.clock() - self.started

    def remaining(self) -> float:
        return self.limit - self.elapsed() - self.saving

    def admits(self, seconds: float = 0) -> bool:
        return self.remaining() > 0 and self.remaining() >= seconds

    def require(self, stage: str, seconds: float = 0) -> None:
        if not self.admits(seconds):
            raise BudgetExhausted(f"N3 deadline cannot admit {stage}")


@dataclass(frozen=True)
class Config:
    seed: int = 20260907
    epochs: int = 4
    updates: int = 1000
    wall_seconds: float = float(INTERNAL_SECONDS)

    def __post_init__(self):
        if (
            type(self.seed) is not int
            or not 0 <= self.seed < 2**63
            or type(self.epochs) is not int
            or not 1 <= self.epochs <= 4
            or type(self.updates) is not int
            or not 1 <= self.updates <= 1000
            or not math.isfinite(self.wall_seconds)
            or not 0 < self.wall_seconds <= INTERNAL_SECONDS
        ):
            raise ValueError("N3 configuration exceeds its declared bounds")


OPTIMIZER = dict(
    lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, foreach=False, fused=False
)


def training_order(cache: Cache, seed: int, epoch: int) -> list[str]:
    ids = [uid for uid, item in cache.items.items() if item.purpose == FIT]
    return sorted(ids, key=lambda uid: (digest(f"{seed}|fit|{epoch}|{uid}".encode()), uid))


def calibration_order(cache: Cache, seed: int) -> list[str]:
    if cache.scope != "train-dev":
        raise ValueError("calibration requires the fit/selection cache and uses TRAIN only")
    groups = {}
    for uid, item in cache.items.items():
        if item.purpose == FIT:
            groups.setdefault(item.speaker, []).append(uid)
    return [
        uid
        for speaker, ids in sorted(groups.items())
        for uid in sorted(
            ids, key=lambda u: (digest(f"{seed}|calibration|{speaker}|{u}".encode()), u)
        )[:2]
    ]


def training_spec(config: Config) -> dict:
    return {
        "config": asdict(config),
        "optimizer": OPTIMIZER,
        "accumulate": ACCUMULATE,
        "clip": 1.0,
        "precision": "fp32-deterministic",
        "device": "cuda:0",
    }


def protocol_sha256() -> str:
    protocol = {
        "schema": "vocoroute-n3.2c4-fit-v1",
        "arms": ARMS,
        "magnitude_gain": {"policy": GAIN_POLICY, "nominal": MAGNITUDE_CAP, "safety_ceiling": CAP},
        "primary": PRIMARY,
        "secondary": SECONDARY,
        "budget_seconds": [INTERNAL_SECONDS, TIMEOUT_SECONDS, GPU_BUDGET_SECONDS, SAVE_SECONDS],
        "memory_bytes": [ALLOCATED_LIMIT, RESERVED_LIMIT],
        "frames": [TYPICAL_FRAMES, MAX_FRAMES, PARITY_FRAMES],
        "first_profile_work_seconds": FIRST_PROFILE_WORK_SECONDS,
        "fp32_atol_rtol": PARITY_TOLERANCES,
        "listening_rule": LISTENING_RULE,
    }
    return digest(canonical_json(protocol))


def cache_binding(cache: Cache) -> dict:
    return {"sha256": cache.pin, "identity": cache.identity, "producer": cache.producer}


@dataclass(frozen=True)
class FitApproval:
    raw: bytes
    sha256: str
    calibration: bytes

    @classmethod
    def load(cls, path: Path, pin: str, receipt: Path):
        if not is_sha256(pin):
            raise ValueError("fitting requires the independent training authorization SHA-256")
        raw = _bytes(path, 1024**2, pin)
        receipt_pin = parse_json(raw).get("calibration_receipt_sha256")
        if not is_sha256(receipt_pin):
            raise ValueError("training authorization requires a calibration receipt SHA-256")
        return cls(raw, pin, _bytes(receipt, 1024**2, receipt_pin))

    def verify(self, cache, frozen, config, commit):
        if not isinstance(commit, str) or not re.fullmatch(r"[a-f0-9]{40}", commit):
            raise ValueError("training authorization requires the full fit commit")
        if digest(self.raw) != self.sha256:
            raise ValueError("training authorization hash mismatch")
        authorization = parse_json(self.raw)
        examples = calibration_order(cache, config.seed)
        binding = cache_binding(cache)
        closure = digest(canonical_json(code_hashes()))
        expected = {
            "schema": AUTHORIZATION_SCHEMA,
            "calibration_receipt_sha256": digest(self.calibration),
            "calibration_examples": examples,
            "cache": binding,
            "frozen_backbone": frozen,
            "weights": WEIGHTS,
            "training": training_spec(config),
            "fit_source": {"commit": commit, "code_sha256": closure},
            "protocol_sha256": protocol_sha256(),
        }
        if canonical_json(authorization) != canonical_json(expected):
            raise ValueError(
                "training authorization differs from the active configuration or inputs"
            )
        receipt = parse_json(self.calibration)
        rows = receipt.get("rows", {})
        probed = receipt.get("coefficients", {})
        source = receipt.get("code", {})
        if (
            receipt.get("schema") != CALIBRATION_SCHEMA
            or canonical_json(receipt.get("cache")) != canonical_json(binding)
            or receipt.get("frozen_backbone") != frozen
            or receipt.get("seed") != config.seed
            or receipt.get("fit_only") != examples
            or not isinstance(rows, dict)
            or rows.keys() != set(examples)
            or any(not isinstance(row, dict) or set(row) != set(ARMS) for row in rows.values())
            or not isinstance(probed, dict)
            or probed.keys() != WEIGHTS.keys()
            or not all(finite_number(x) and x >= 0 for x in probed.values())
            or not isinstance(source, dict)
            or not isinstance(source.get("commit"), str)
            or not re.fullmatch(r"[a-f0-9]{40}", source["commit"])
            or not is_sha256(source.get("code_sha256"))
            or receipt.get("protocol_sha256") != protocol_sha256()
        ):
            raise ValueError("calibration receipt differs from the authorized TRAIN experiment")
        canonical_json(
            receipt
        )  # Reject non-finite JSON diagnostics even when the bytes are pinned.
        return expected


def _mean(values) -> float:
    values = list(values)
    return math.fsum(values) / len(values)


def _change(value, baseline) -> float:
    return (value - baseline) / max(baseline, FLOOR)


def _safe(row: dict) -> bool:
    return (
        row["length_ok"]
        and row["endpoints_ok"]
        and not row["nonfinite"]
        and not row["pcm16_out_of_range"]
        and not row["new_cap_crossings"]
        and all(math.isfinite(row[name]) for name in (*PRIMARY, *SECONDARY))
    )


def grade(baseline: dict, current: dict) -> dict:
    """Score a complete matched DEV epoch against independently frozen A rows."""
    if not baseline or baseline.keys() != current.keys():
        raise ValueError("incomplete or unmatched DEV cohort")
    groups = {}
    for uid, row in baseline.items():
        if current[uid]["speaker"] != row["speaker"]:
            raise ValueError("DEV speaker identity changed")
        groups.setdefault(row["speaker"], []).append(uid)

    def speaker_means(rows):
        return {
            speaker: {
                name: _mean(rows[uid][name] for uid in uids) for name in (*PRIMARY, *SECONDARY)
            }
            for speaker, uids in groups.items()
        }

    a, m = speaker_means(baseline), speaker_means(current)
    macro = {name: _mean(row[name] for row in m.values()) for name in (*PRIMARY, *SECONDARY)}
    base = {name: _mean(row[name] for row in a.values()) for name in (*PRIMARY, *SECONDARY)}

    def j(values, anchor):
        return _mean(values[name] / max(anchor[name], FLOOR) for name in PRIMARY)

    score, base_score = j(macro, base), j(base, base)
    change = {name: _change(macro[name], base[name]) for name in macro}
    per_speaker = {
        speaker: _change(j(m[speaker], a[speaker]), j(a[speaker], a[speaker])) for speaker in groups
    }
    gates = {
        "safety": all(_safe(row) for row in current.values()),
        "j_improvement": _change(score, base_score) <= -0.03,
        "phase_improvement": min(change["time"], change["frequency"]) <= -0.05,
        "primary_regression": max(change[name] for name in PRIMARY) <= 0.01,
        "secondary_regression": max(change[name] for name in SECONDARY) <= 0.03,
        "speaker_coverage": len(groups) == 10 and sum(v < 0 for v in per_speaker.values()) >= 7,
        "speaker_regression": max(per_speaker.values()) <= 0.05,
    }
    return {
        "J": score,
        "A_J": base_score,
        "macro": macro,
        "A_macro": base,
        "changes": change,
        "speaker_changes": per_speaker,
        "gates": gates,
        "eligible": all(gates.values()),
    }


def checkpoint_rank(epoch: int, summary: dict) -> tuple | None:
    return (summary["J"], epoch) if epoch > 0 and summary["eligible"] else None


def listening_epoch(history: list, epoch_weights: dict) -> dict | None:
    candidates = [
        entry
        for entry in history
        if entry["epoch"] > 0
        and set(epoch_weights.get(str(entry["epoch"]), ())) == set(ARMS)
        and all(entry["summary"][arm]["gates"]["safety"] for arm in ARMS)
        and all(math.isfinite(entry["summary"][arm]["J"]) for arm in ARMS)
        and any(entry["summary"][arm]["eligible"] for arm in ARMS)
    ]
    return min(
        candidates,
        key=lambda entry: (_mean(entry["summary"][arm]["J"] for arm in ARMS), entry["epoch"]),
        default=None,
    )


def _rng(device) -> dict:
    return {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def _restore_rng(state, device) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
    elif state["cuda"] is not None:
        raise ValueError("CUDA RNG state cannot resume a CPU run")


def save_state(path: Path, state: dict) -> str:
    buffer = io.BytesIO()
    torch.save(state, buffer)
    raw = buffer.getvalue()
    if len(raw) > CHECKPOINT_LIMIT:
        raise ValueError("paired checkpoint exceeds its size limit")
    pin = digest(raw)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".paired-", delete=False) as out:
            temp = Path(out.name)
            out.write(MAGIC + pin.encode() + b"\n")
            out.write(raw)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return pin


def read_state(path: Path, pin: str | None = None) -> dict:
    with path.open("rb") as stream:
        version, claimed = stream.readline(len(MAGIC) + 1), stream.readline(66).strip()
        payload = stream.read(CHECKPOINT_LIMIT + 1)
    actual = hashlib.sha256(payload).hexdigest()
    if (
        version != MAGIC
        or len(payload) > CHECKPOINT_LIMIT
        or claimed != actual.encode()
        or (pin is not None and pin != actual)
    ):
        raise ValueError("paired checkpoint integrity mismatch")
    return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)


def _checkpoint_weights(model) -> dict:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def dev_metrics(adapter, spectrum, prediction, target) -> dict:
    row = evaluate_prediction(adapter, spectrum, prediction, target)
    timing = pair_timing(target[0].cpu().numpy(), prediction.wave[0].cpu().numpy(), SAMPLE_RATE)
    row["timing"] = {key: timing[key] for key in ("peak_lag", "zero_lag_r", "passed")}
    return row


@torch.no_grad()
def _dev(cache, adapter, models, device, deadline, *, include_base) -> dict | None:
    rows = {arm: {} for arm in (("A", *ARMS) if include_base else ARMS)}
    for uid, item in sorted(cache.items.items()):
        if item.purpose != SELECT:
            continue
        if deadline():
            return None
        spectrum, target = (x.to(device) for x in cache.load(uid))
        for arm in rows:
            output = predict(adapter, spectrum, models.get(arm))
            rows[arm][uid] = {
                "speaker": item.speaker,
                **dev_metrics(adapter, spectrum, output, target),
            }
        if deadline():
            return None
    return rows


def _restore_models(state, models, optimizers, device, config, count, cache):
    progress = state["progress"]
    epoch, cursor, updates, micros = (progress[k] for k in ("epoch", "cursor", "updates", "micros"))
    groups_per_epoch = (count + ACCUMULATE - 1) // ACCUMULATE
    completed_groups = groups_per_epoch if cursor == count else cursor // ACCUMULATE
    if (
        not all(type(x) is int for x in (epoch, cursor, updates, micros))
        or not 0 <= epoch <= config.epochs
        or not 0 <= cursor <= count
        or (epoch == config.epochs and cursor != 0)
        or micros != epoch * count + cursor
        or not 0 <= updates <= config.updates
        or updates != epoch * groups_per_epoch + completed_groups
        or state["order"] != training_order(cache, config.seed, epoch)
        or len(state["events"]) != micros
        or (not state["history"] and micros)
        or [x["epoch"] for x in state["history"]]
        != (list(range(epoch + 1)) if state["history"] else [])
        or not math.isfinite(state["elapsed"])
        or state["elapsed"] < 0
    ):
        raise ValueError("paired checkpoint progress or deterministic order mismatch")
    pending = cursor % ACCUMULATE if cursor < count else 0
    for arm in ARMS:
        model, optimizer = models[arm], optimizers[arm]
        weights = state["models"][arm]
        if any(not t.isfinite().all() for t in weights.values()):
            raise ValueError("nonfinite saved expert weights")
        model.load_state_dict(weights, strict=True)
        saved = state["optimizers"][arm]
        if saved["param_groups"] != optimizer.state_dict()["param_groups"]:
            raise ValueError("paired checkpoint optimizer settings differ")
        optimizer.load_state_dict(saved)
        if len(optimizer.state) != (len(tuple(model.parameters())) if updates else 0):
            raise ValueError("paired optimizer state size differs from progress")
        for p, slot in optimizer.state.items():
            if set(slot) != {"step", "exp_avg", "exp_avg_sq"} or float(slot["step"]) != updates:
                raise ValueError("paired optimizer update count mismatch")
            for key in ("exp_avg", "exp_avg_sq"):
                if slot[key].shape != p.shape or not slot[key].isfinite().all():
                    raise ValueError("invalid paired AdamW moment")
        saved_grads = state["pending"][arm]
        params = dict(model.named_parameters())
        if saved_grads.keys() != (params.keys() if pending else set()):
            raise ValueError("paired checkpoint has incomplete accumulated gradients")
        for name, value in saved_grads.items():
            p = params[name]
            if value.shape != p.shape or value.dtype != p.dtype or not value.isfinite().all():
                raise ValueError("invalid accumulated gradient")
            p.grad = value.to(device)
    _restore_rng(state["rng"], device)


def _paired_fit(
    cache, adapter, config, output, device, deadline, pause, timing, commit, resume_pin, approval
):
    if cache.scope != "train-dev" or cache.fit_only:
        raise ValueError("fitting needs the full TRAIN/selection cache")
    deadline.require(
        "model and optimizer initialization",
        timing.get("fit_initialization_seconds", 0) if timing else 0,
    )
    adapter.to(device).eval()
    frozen = backbone_hashes(adapter)
    if cache.producer["backbone"] != frozen:
        raise ValueError("cached spectra belong to a different frozen backbone state")
    models = initialize_arms(config.seed, device)
    optimizers = {arm: torch.optim.AdamW(models[arm].parameters(), **OPTIMIZER) for arm in ARMS}
    deadline.require("checkpoint initialization")
    approved = approval.verify(cache, frozen, config, commit) if approval else None
    weights = approved["weights"].copy() if approved else WEIGHTS.copy()
    identity = {
        "commit": commit,
        "config": asdict(config),
        "optimizer": OPTIMIZER,
        "accumulate": ACCUMULATE,
        "weights": weights,
        "training_authorization_sha256": approval.sha256 if approval else None,
        "calibration_receipt_sha256": approved["calibration_receipt_sha256"] if approved else None,
        "protocol_sha256": protocol_sha256(),
        "cache_producer": cache.producer,
        "clip": 1.0,
        "cache_sha256": cache.pin,
        "cache_identity": cache.identity,
        "backbone": frozen,
        "runtime": runtime_record(),
        "device": str(device),
        "accelerator": accelerator_record(device),
        "sources": code_hashes(),
    }
    check_backbone(adapter, frozen, optimizers.values())
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / CHECKPOINT
    count = len(training_order(cache, config.seed, 0))
    dev_count = sum(item.purpose == SELECT for item in cache.items.values())
    state = {
        "identity": identity,
        "progress": {"epoch": 0, "cursor": 0, "updates": 0, "micros": 0},
        "events": [],
        "history": [],
        "baseline": {},
        "best": {},
        "epoch_weights": {},
        "elapsed": 0.0,
        "reason": "active",
    }
    if checkpoint.exists():
        state = read_state(checkpoint, resume_pin)
        if state["identity"] != identity:
            raise ValueError("paired checkpoint cache, configuration, source or runtime mismatch")
        if timing is None:
            deadline.prior = state["elapsed"]
        deadline.require("paired checkpoint restore")
        _restore_models(state, models, optimizers, device, config, count, cache)
        if state["reason"] in ("complete", "max_updates", "dev_regression", "signal_gate"):
            return state
    else:
        if resume_pin is not None:
            raise ValueError("pinned paired checkpoint is missing")
        random.seed(config.seed)
        torch.random.default_generator.manual_seed(config.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(config.seed)
        deadline.require("zero-correction initialization check")
        with torch.no_grad():
            spectrum = cache.load(training_order(cache, config.seed, 0)[0]).spectrum.to(device)
            verify_zero(adapter, spectrum, models)
    progress = state["progress"]
    first_micro = progress["micros"]
    balance = timing or dict.fromkeys(
        (
            "matched_update_seconds",
            "dev_triplet_seconds",
            "checkpoint_io_seconds",
            "cache_read_seconds",
        ),
        0.0,
    )
    checkpoint_seconds = balance["checkpoint_io_seconds"]
    dev_seconds = balance["dev_triplet_seconds"] + balance["cache_read_seconds"]
    step_seconds = balance["matched_update_seconds"] + ACCUMULATE * balance["cache_read_seconds"]

    def memory_peaks():
        if device.type == "cpu":
            return None
        record = {
            "allocated": torch.cuda.max_memory_allocated(device),
            "reserved": torch.cuda.max_memory_reserved(device),
        }
        if record["allocated"] > ALLOCATED_LIMIT or record["reserved"] > RESERVED_LIMIT:
            raise ValueError(f"N3 GPU run exceeded the admitted memory ceiling: {record}")
        return record

    def persist(reason, *, audit=True):
        nonlocal checkpoint_seconds
        started = deadline.clock()
        check_backbone(adapter, frozen, optimizers.values(), verify_bytes=audit)
        for arm in ARMS:
            if any(not p.isfinite().all() for p in models[arm].parameters()):
                raise ValueError("nonfinite expert checkpoint state")
        state.update(
            {
                "reason": reason,
                "elapsed": deadline.elapsed(),
                "order": training_order(cache, config.seed, progress["epoch"]),
                "models": {a: _checkpoint_weights(models[a]) for a in ARMS},
                "optimizers": {a: optimizers[a].state_dict() for a in ARMS},
                "rng": _rng(device),
                "pending": {
                    a: {
                        n: p.grad.detach().cpu()
                        for n, p in models[a].named_parameters()
                        if p.grad is not None
                    }
                    for a in ARMS
                },
            }
        )
        pin = save_state(checkpoint, state)
        checkpoint_seconds = max(checkpoint_seconds, deadline.clock() - started)
        return pin

    if not checkpoint.exists():
        deadline.require("initial paired checkpoint", checkpoint_seconds)
        checkpoint_pin = persist("active")
    else:
        checkpoint_pin = resume_pin
    while True:
        if not deadline.admits():
            reason = "wall_budget"
            break
        if not state["history"] or progress["cursor"] == count:
            initial = not state["history"]
            if not deadline.admits(dev_count * dev_seconds + checkpoint_seconds):
                reason = "wall_budget_incomplete_dev"
                break
            evaluation = _dev(
                cache,
                adapter,
                models,
                device,
                lambda: not deadline.admits(dev_seconds + checkpoint_seconds),
                include_base=initial,
            )
            if evaluation is None:
                reason = "wall_budget_incomplete_dev"
                break
            memory_peaks()
            if initial:
                state["baseline"] = evaluation.pop("A")
                if not all(_safe(row) for row in state["baseline"].values()):
                    raise ValueError("frozen Vocos baseline failed signal gates on selection DEV")
            else:
                progress["epoch"] += 1
                progress["cursor"] = 0
            epoch = progress["epoch"]
            summaries = {a: grade(state["baseline"], evaluation[a]) for a in ARMS}
            state["history"].append(
                {
                    "epoch": epoch,
                    "updates": progress["updates"],
                    "rows": evaluation,
                    "summary": summaries,
                }
            )
            if epoch:
                state["epoch_weights"][str(epoch)] = {
                    arm: _checkpoint_weights(models[arm]) for arm in ARMS
                }
            for arm, result in summaries.items():
                rank = checkpoint_rank(epoch, result)
                saved = state["best"].get(arm)
                if rank is not None and (saved is None or rank < tuple(saved["rank"])):
                    state["best"][arm] = {
                        "rank": rank,
                        "expert": _checkpoint_weights(models[arm]),
                        "updates": progress["updates"],
                    }
            if any(not summary["gates"]["safety"] for summary in summaries.values()):
                reason = "signal_gate"
                break
            previous = state["history"][-2:]
            if epoch >= 2 and any(
                all(_change(e["summary"][a]["J"], e["summary"][a]["A_J"]) > 0.05 for e in previous)
                for a in ARMS
            ):
                reason = "dev_regression"
                break
            if timing is not None and not deadline.admits(checkpoint_seconds):
                reason = "wall_budget_incomplete_dev"
                break
            checkpoint_pin = persist("active")
        if progress["epoch"] == config.epochs:
            reason = "complete"
            break
        if progress["updates"] == config.updates:
            reason = "max_updates"
            break
        if pause is not None and progress["micros"] - first_micro >= pause:
            reason = "paused"
            break
        if not deadline.admits(step_seconds + checkpoint_seconds):
            reason = "wall_budget"
            break
        cursor = progress["cursor"]
        uid = training_order(cache, config.seed, progress["epoch"])[cursor]
        spectrum, target = (x.to(device) for x in cache.load(uid))
        group_size = min(ACCUMULATE, count - cursor // ACCUMULATE * ACCUMULATE)
        event = {"epoch": progress["epoch"], "cursor": cursor, "uid": uid, "arms": {}}
        check_backbone(adapter, frozen, optimizers.values(), verify_bytes=False)
        for arm in ARMS:
            model = models[arm].train()
            terms = losses(adapter, predict(adapter, spectrum, model), target)
            value = weighted(terms, weights)
            raw = {name: float(t.detach()) for name, t in terms.items()}
            if not all(math.isfinite(x) for x in (*raw.values(), float(value.detach()))):
                raise ValueError(f"nonfinite N3 training loss in arm {arm}")
            (value / group_size).backward()
            norms = [p.grad.detach().norm() for p in model.parameters() if p.grad is not None]
            norm = float(torch.stack(norms).norm())
            if not math.isfinite(norm):
                raise ValueError(f"nonfinite N3 training gradient in arm {arm}")
            event["arms"][arm] = {
                "raw": raw,
                "weighted": {k: v * weights[k] for k, v in raw.items()},
                "total": float(value.detach()),
                "accumulated_gradient_norm": norm,
            }
        progress["micros"] += 1
        progress["cursor"] += 1
        state["events"].append(event)
        memory_peaks()
        if timing is not None and not deadline.admits(checkpoint_seconds):
            reason = "wall_budget"
            break
        if progress["cursor"] % ACCUMULATE == 0 or progress["cursor"] == count:
            for arm in ARMS:
                torch.nn.utils.clip_grad_norm_(
                    models[arm].parameters(), 1.0, error_if_nonfinite=True
                )
                optimizers[arm].step()
                optimizers[arm].zero_grad(set_to_none=True)
            progress["updates"] += 1
            if timing is not None and not deadline.admits(checkpoint_seconds):
                reason = "wall_budget"
                break
            checkpoint_pin = persist("active", audit=progress["updates"] % 25 == 0)
    if timing is not None and not deadline.admits(checkpoint_seconds):
        reason = "wall_budget" if not reason.startswith("wall_budget") else reason
    if timing is not None and reason.startswith("wall_budget"):
        # A budget stop retains the last atomic paired checkpoint byte for byte.
        state = read_state(checkpoint, checkpoint_pin)
        state["reason"] = reason
        progress = state["progress"]
    else:
        checkpoint_pin = persist(reason)
    common = listening_epoch(state["history"], state["epoch_weights"])
    write_json(
        output / "run.json",
        {
            "identity": state["identity"],
            "reason": reason,
            "elapsed_seconds": deadline.elapsed(),
            "deadline_seconds": deadline.limit,
            "preservation_seconds_remaining": max(0.0, deadline.limit - deadline.elapsed()),
            "progress": progress,
            "checkpoint_payload_sha256": checkpoint_pin,
            "session_memory_peaks_bytes": memory_peaks(),
            "arm_exposure": {
                arm: {"updates": progress["updates"], "micros": progress["micros"]} for arm in ARMS
            },
            "selected": {
                arm: {
                    "epoch": state["best"][arm]["rank"][1],
                    "updates": state["best"][arm]["updates"],
                }
                if arm in state["best"]
                else {"condition": "A"}
                for arm in ARMS
            },
            "listening_epoch": common["epoch"] if common else None,
        },
    )
    return state


def run_matched(
    cache,
    adapter,
    config: Config,
    output: Path,
    *,
    kind="cpu",
    pause=None,
    clock=time.monotonic,
    deadline=None,
    timing=None,
    approval=None,
    commit=None,
    resume_pin=None,
):
    if deadline is None:
        deadline = Deadline(clock(), config.wall_seconds, 0.0, clock)
    if pause is not None and (type(pause) is not int or pause < 0):
        raise ValueError("pause must specify a nonnegative paired microbatch limit")
    if output.resolve().is_relative_to(cache.root.resolve()):
        raise ValueError("training output must be separate from its cache")
    if kind == "cuda" and (
        timing is None
        or not isinstance(approval, FitApproval)
        or deadline.limit > config.wall_seconds
        or deadline.saving < SAVE_SECONDS
        or cache.producer["mode"] != "record"
        or (output / CHECKPOINT).exists() != bool(resume_pin)
    ):
        raise ValueError("CUDA fitting requires RECORD approval, shared admission and a resume pin")
    if kind == "cpu" and cache.producer["mode"] != "synthetic":
        raise ValueError("local CPU fitting accepts synthetic caches only")
    if kind == "cuda":
        approval.verify(cache, backbone_hashes(adapter), config, commit)
    deadline.require("training runtime initialization")
    with training_runtime(kind) as device:
        try:
            return _paired_fit(
                cache,
                adapter,
                config,
                output,
                device,
                deadline,
                pause,
                timing,
                commit,
                resume_pin,
                approval,
            )
        except Exception as error:
            # An arm may have failed after its partner's in-memory step. Only the
            # last atomic paired file is resumable, including any saved partial group.
            write_json(
                output / f"failure-{uuid4().hex}.json",
                {
                    "type": type(error).__name__,
                    "message": str(error),
                    "last_saved_boundary": CHECKPOINT if (output / CHECKPOINT).is_file() else None,
                },
            )
            raise


def calibrate_train(
    cache: Cache, adapter, *, code: dict, seed=20260907, checkpoint=None, pin=None
) -> dict:
    """Fixed TRAIN-only diagnostic. It reports scales without proposing new weights."""
    symbols = calibration_order(cache, seed)
    adapter.cpu().eval()
    frozen = backbone_hashes(adapter)
    if cache.producer["backbone"] != frozen:
        raise ValueError("calibration cache belongs to another frozen backbone")
    models = initialize_arms(seed, torch.device("cpu"))
    if checkpoint is not None:
        if pin is None:
            raise ValueError("calibration checkpoint requires an external pin")
        state = read_state(checkpoint, pin)
        if (
            state["identity"]["cache_sha256"] != cache.pin
            or state["identity"]["backbone"] != frozen
        ):
            raise ValueError("calibration checkpoint belongs to another cache or backbone")
        for arm in ARMS:
            models[arm].load_state_dict(state["models"][arm], strict=True)
    rows = {}
    for uid in symbols:
        spectrum, target = cache.load(uid)
        rows[uid] = {}
        for arm in ARMS:
            model = models[arm]
            terms = losses(adapter, predict(adapter, spectrum, model), target)
            rows[uid][arm] = gradient_contributions(terms, model.parameters())
    check_backbone(adapter, frozen)
    return {
        "schema": CALIBRATION_SCHEMA,
        "cache": cache_binding(cache),
        "frozen_backbone": frozen,
        "code": code,
        "protocol_sha256": protocol_sha256(),
        "runtime": runtime_record(),
        "seed": seed,
        "fit_only": symbols,
        "coefficients": WEIGHTS,
        "source": pin,
        "rows": rows,
    }
