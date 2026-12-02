"""FP32 base-model training entry point with a read-only dry-run mode."""

import argparse
import json
import math
import random
import signal
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import Tensor, nn

from .losses import ReconstructionLoss, ReconstructionTerms
from .spectral import SpectralFrontend
from .training_checkpoint import (
    initialize_backbone,
    load_base_checkpoint,
    run_provenance,
    save_base_checkpoint,
)
from .training_config import (
    BUDGET_CONFIG_SCHEMA,
    DEV_ROLE,
    ROLES,
    TRAIN_ROLE,
    TrainingConfig,
    load_training_config,
)
from .training_data import (
    GeneratorManifest,
    TrainingAudio,
    TrainingExample,
    load_manifest,
    prepare_example,
    sha256_file,
)
from .training_device import accelerator_record, training_runtime
from .training_resume import Progress, read_resume, write_resume


class BaseTrainingModel(nn.Module):
    """Run mel conditioning, base synthesis and waveform-domain objectives."""

    def __init__(self, config: TrainingConfig) -> None:
        super().__init__()
        self.frontend = SpectralFrontend()
        self.backbone = initialize_backbone(config.seed)
        self.loss = ReconstructionLoss(config.loss)

    def forward(self, waveform: Tensor) -> ReconstructionTerms:
        device = self.frontend.window.device
        example = prepare_example(self.frontend, waveform.to(device=device, dtype=torch.float32))
        return self.loss(self.synthesize(example), example.target)

    def synthesize(self, example: TrainingExample) -> Tensor:
        return self.frontend.synthesize(self.backbone(example.mel), example.length)


def base_optimizer(model: BaseTrainingModel, config: TrainingConfig) -> torch.optim.AdamW:
    spec = config.document()["optimizer"]
    return torch.optim.AdamW(
        model.backbone.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=tuple(spec["betas"]),
        eps=spec["eps"],
        foreach=spec["foreach"],
        fused=spec["fused"],
    )


def _training_parts(config: TrainingConfig, device: torch.device):
    model = BaseTrainingModel(config).to(device)
    optimizer = base_optimizer(model, config)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=config.scheduler_gamma)
    return model, optimizer, scheduler


def _train_example(
    model, optimizer, waveform: Tensor, uid: str, *, record=None, objective=None
) -> float:
    optimizer.zero_grad(set_to_none=True)
    if objective is None:
        terms = model(waveform)
        loss, extra = terms.total, {}
    else:
        terms, loss, extra = objective(model, waveform)
    if not torch.isfinite(loss):
        raise ValueError(f"nonfinite training loss for {uid}")
    loss.backward()
    if any(
        param.grad is None or not torch.isfinite(param.grad).all()
        for param in model.backbone.parameters()
    ):
        raise ValueError(f"missing or nonfinite gradient for {uid}")
    if record is not None:
        from .pilot_diagnostics import loss_metrics

        metrics = loss_metrics(terms)
        if extra:
            measured = torch.stack(tuple(extra.values())).detach().cpu().tolist()
            if not all(map(math.isfinite, measured)):
                raise ValueError(f"nonfinite auxiliary objective for {uid}")
            metrics.update(zip(extra, measured, strict=True))
        record.append(metrics)
    optimizer.step()
    return loss.item()


def _run_training(
    config: TrainingConfig,
    manifest: GeneratorManifest,
    audio: TrainingAudio,
    output: Path,
) -> dict:
    """Retain the v1 CPU inference-only output and directory contract."""
    audio.validate_headers()
    model, optimizer, scheduler = _training_parts(config, torch.device("cpu"))
    provenance = run_provenance(config, manifest)
    history = []
    best_loss = math.inf
    best_epoch = 0
    best_weights = {}
    for epoch in range(1, config.epochs + 1):
        training = manifest.examples(TRAIN_ROLE, seed=config.seed, epoch=epoch)
        model.train()
        train_totals = [
            _train_example(model, optimizer, audio.waveform(row), row.utterance_id)
            for row in training
        ]

        model.eval()
        with torch.no_grad():
            dev_totals = [
                model(audio.waveform(row)).total.item() for row in manifest.examples(DEV_ROLE)
            ]
        if not all(map(math.isfinite, dev_totals)):
            raise ValueError("nonfinite dev loss")
        dev_loss = math.fsum(dev_totals) / len(dev_totals)
        history.append(
            {
                "epoch": epoch,
                "train_total": math.fsum(train_totals) / len(train_totals),
                "dev_total": dev_loss,
            }
        )
        if dev_loss < best_loss:
            best_loss, best_epoch = dev_loss, epoch
            best_weights = {
                key: tensor.detach().clone() for key, tensor in model.backbone.state_dict().items()
            }
        scheduler.step()

    digest = save_base_checkpoint(output, config, provenance, history, best_epoch, best_weights)
    return {"best_epoch": best_epoch, "checkpoint_receipt_sha256": digest, "output": str(output)}


@contextmanager
def _graceful_stop():
    requested = False

    def receive(_signum, _frame):
        nonlocal requested
        requested = True

    previous = {
        signum: signal.signal(signum, receive) for signum in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        yield lambda: requested
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _cuda_preflight(config: TrainingConfig, device: torch.device) -> None:
    if device.type == "cuda":
        model = BaseTrainingModel(config).to(device)
        waveform = 0.1 * torch.sin(torch.arange(1025, dtype=torch.float32) * 0.11)
        loss = model(waveform).total
        loss.backward()
        if not torch.isfinite(loss) or any(
            param.grad is None or not torch.isfinite(param.grad).all()
            for param in model.backbone.parameters()
        ):
            raise RuntimeError(
                "CUDA FP32 STFT/iSTFT preflight produced nonfinite loss or gradients"
            )
        torch.cuda.synchronize(device)


def _write_summary(output: Path, record: dict) -> None:
    temp = output / "run.json.partial"
    temp.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    temp.replace(output / "run.json")


def _run_budgeted(
    config: TrainingConfig,
    manifest: GeneratorManifest,
    audio: TrainingAudio,
    output: Path,
    device: torch.device,
    *,
    resume: tuple[Path, str] | None,
    attempt_updates: int | None,
    pilot_protocol: dict | None = None,
    started_at: float | None = None,
    fine_tune=None,
) -> dict:
    start = time.monotonic() if started_at is None else started_at
    audio.validate_headers()
    model, optimizer, scheduler = _training_parts(config, device)
    run = run_provenance(config, manifest)
    train_rows = len(manifest.examples(TRAIN_ROLE))
    dev = manifest.examples(DEV_ROLE)
    progress, best = Progress(), None
    pilot = None
    train_objective = None
    if fine_tune is not None and pilot_protocol is not None:
        raise ValueError("fine-tuning and the historical pilot are separate protocols")
    if pilot_protocol is not None or fine_tune is not None:
        from .pilot_diagnostics import PilotDiagnostics, protocol_digest

        if fine_tune is None:
            pilot = PilotDiagnostics(pilot_protocol, manifest, config, audio, output)
        else:
            pilot = fine_tune.diagnostics(manifest, config, audio, output)
            pilot_protocol = fine_tune.document
            train_objective = fine_tune.train_objective
        run["pilot_protocol_sha256"] = protocol_digest(pilot_protocol)
        progress.pilot = {"train": [], "dev": [], "epochs": []}
    if resume is None:
        if fine_tune is not None:
            fine_tune.initialize(model.backbone)
        random.seed(config.seed)
        torch.random.default_generator.manual_seed(config.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(config.seed)
    else:
        progress, best = read_resume(
            resume[0],
            receipt_sha256=resume[1],
            run=run,
            config=config,
            train_rows=train_rows,
            dev_rows=len(dev),
            model=model.backbone,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
        )
        if len(progress.history) == config.epochs or (
            progress.updates == config.max_updates and len(progress.train_losses) < train_rows
        ):
            raise ValueError(
                "the pinned training plan has already exhausted its epoch or update cap"
            )

    initial_updates = progress.updates
    snapshots = 0
    best_loss = min((row["dev_total"] for row in progress.history), default=math.inf)
    output.mkdir(exist_ok=False)
    record = {
        "schema": "vocoroute-base-attempt-v1",
        "status": "running",
        "reason": None,
        "run": run,
        "convergence_claimed": False,
        "attempt_start_updates": initial_updates,
        "resume_input_sha256": resume[1] if resume else None,
        "latest_resume": None,
    }

    def report() -> None:
        record.update(
            progress.cursor(), history=progress.history, elapsed_seconds=time.monotonic() - start
        )
        _write_summary(output, record)

    def checkpoint() -> None:
        nonlocal snapshots
        snapshots += 1
        tag = f"resume-{snapshots:06d}-{progress.updates:09d}"
        digest = write_resume(
            output / tag,
            run=run,
            progress=progress,
            model=model.backbone,
            optimizer=optimizer,
            scheduler=scheduler,
            best_weights=best,
            device=device,
        )
        record["latest_resume"] = {"directory": tag, "receipt_sha256": digest}
        report()

    report()
    try:
        reason = "max_epochs"
        with _graceful_stop() as stopping:
            if pilot and initial_updates == 0 and not _budget_stop(
                config, 0, 0, None, start, stopping, fitting=False
            ):
                model.eval()
                pilot.render(model, "initialization")
                anchor_metrics = output / "anchor-metrics.json"
                if fine_tune is not None and anchor_metrics.is_file():
                    record["anchor_metrics_sha256"] = sha256_file(anchor_metrics)
            while len(progress.history) < config.epochs:
                epoch = len(progress.history) + 1
                train = manifest.examples(TRAIN_ROLE, seed=config.seed, epoch=epoch)
                for row in train[len(progress.train_losses) :]:
                    reason = _budget_stop(
                        config,
                        progress.updates,
                        initial_updates,
                        attempt_updates,
                        start,
                        stopping,
                        fitting=True,
                    )
                    if reason:
                        break
                    model.train()
                    track = {"record": progress.pilot["train"]} if pilot else {}
                    if train_objective is not None:
                        track["objective"] = train_objective
                    value = _train_example(
                        model, optimizer, audio.waveform(row), row.utterance_id, **track
                    )
                    progress.train_losses.append(value)
                    progress.updates += 1
                    if progress.updates % config.checkpoint_every_updates == 0:
                        checkpoint()
                else:
                    model.eval()
                    with torch.no_grad():
                        for row in dev[len(progress.dev_losses) :]:
                            reason = _budget_stop(
                                config,
                                progress.updates,
                                initial_updates,
                                attempt_updates,
                                start,
                                stopping,
                                fitting=False,
                            )
                            if reason:
                                break
                            waveform = audio.waveform(row)
                            if pilot:
                                measured = pilot.evaluate(model, row, waveform)
                                progress.pilot["dev"].append(measured)
                                value = measured["metrics"]["weighted_objective"]
                            else:
                                value = model(waveform).total.item()
                            if not math.isfinite(value):
                                raise ValueError(f"nonfinite dev loss for {row.utterance_id}")
                            progress.dev_losses.append(value)
                    if len(progress.dev_losses) == len(dev):
                        dev_loss = math.fsum(progress.dev_losses) / len(dev)
                        progress.history.append(
                            {
                                "epoch": epoch,
                                "train_total": math.fsum(progress.train_losses) / len(train),
                                "dev_total": dev_loss,
                            }
                        )
                        if dev_loss < best_loss:
                            best_loss = dev_loss
                            best = {
                                key: tensor.detach().cpu().clone()
                                for key, tensor in model.backbone.state_dict().items()
                            }
                        scheduler.step()
                        progress.train_losses.clear()
                        progress.dev_losses.clear()
                        if pilot:
                            pilot.finish_epoch(epoch, progress.pilot)
                            if fine_tune is not None or epoch in pilot.epochs:
                                # Persist the completed epoch before writing its listening files.
                                checkpoint()
                            if epoch in pilot.epochs:
                                pilot.render(model, f"epoch-{epoch:02d}")
                        reason = "max_epochs"
                        continue
                break

        checkpoint()
        complete = len(progress.history) == config.epochs
        if complete or (pilot and progress.history):
            best_epoch = min(progress.history, key=lambda row: row["dev_total"])["epoch"]
            digest = save_base_checkpoint(
                output / "inference", config, run, progress.history, best_epoch, best
            )
            record.update(best_epoch=best_epoch, checkpoint_receipt_sha256=digest)
            if pilot:
                # The latest training state has already been saved for resume.
                model.backbone.load_state_dict(best, strict=True)
                model.eval()
                pilot.render(model, "best")
        if pilot:
            record["pilot_metrics_sha256"] = pilot.save_metrics(progress, manifest, config)
        if complete:
            record.update(status="completed", reason="max_epochs")
        else:
            record.update(
                status="interrupted" if reason == "signal" else "budget_limited", reason=reason
            )
        report()
    except Exception as exc:
        record.update(status="failed", reason=type(exc).__name__, error=str(exc))
        report()
        raise
    return record


def _budget_stop(config, updates, initial, attempt, start, stopping, *, fitting):
    if stopping():
        return "signal"
    if time.monotonic() - start >= config.wall_time_seconds:
        return "wall_time"
    if fitting:
        if updates >= config.max_updates:
            return "max_updates"
        if attempt is not None and updates - initial >= attempt:
            return "attempt_updates"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--print-default-config", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--validate-checkpoint", type=Path, metavar="DIRECTORY")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--receipt-sha256")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-receipt-sha256")
    parser.add_argument("--attempt-updates", type=int)
    parser.add_argument("--pilot-protocol", type=Path)
    parser.add_argument("--fine-tune-protocol", type=Path)
    parser.add_argument("--fine-tune-anchor", type=Path)
    parser.add_argument("--attempt-started-at", type=float)
    args = parser.parse_args(argv)

    try:
        if args.print_default_config:
            result = _default_config(args.device).document()
        elif args.validate_checkpoint is not None:
            if args.config is None or args.receipt_sha256 is None:
                raise ValueError("checkpoint validation requires --config and --receipt-sha256")
            config = load_training_config(args.config)
            _, result = load_base_checkpoint(
                args.validate_checkpoint, config, receipt_sha256=args.receipt_sha256
            )
        else:
            config = (
                load_training_config(args.config) if args.config else _default_config(args.device)
            )
            result = _prepare_run(args, config)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


def _default_config(device: str | None) -> TrainingConfig:
    if device is None:
        return TrainingConfig()
    return TrainingConfig(
        schema=BUDGET_CONFIG_SCHEMA,
        device=device,
        max_updates=100,
        wall_time_seconds=600,
        checkpoint_every_updates=25,
    )


def _prepare_run(args: argparse.Namespace, config: TrainingConfig) -> dict:
    from .expanded import MANIFEST as EXPANDED_MANIFEST

    if args.device is not None and args.device != config.device:
        raise ValueError("--device must match the pinned training configuration")
    if (args.resume is None) != (args.resume_receipt_sha256 is None):
        raise ValueError("resume requires both --resume and --resume-receipt-sha256")
    if args.attempt_updates is not None and args.attempt_updates < 1:
        raise ValueError("--attempt-updates must be positive")
    if (args.resume is not None or args.attempt_updates is not None) and (
        not args.train or config.schema != BUDGET_CONFIG_SCHEMA
    ):
        raise ValueError("resume and per-attempt budget require --train with a v2 config")
    if args.train and (args.config is None or args.out_dir is None):
        raise ValueError("training requires explicit --config and a fresh --out-dir")
    if args.train and config.manifest_sha256 == EXPANDED_MANIFEST and not args.fine_tune_protocol:
        raise ValueError("expanded training requires the frozen fine-tuning protocol and Arm D")
    if args.dry_run and args.out_dir is not None:
        raise ValueError("dry-run has no output directory")
    if args.pilot_protocol is not None and (
        not args.train or args.config is None or config.schema != BUDGET_CONFIG_SCHEMA
    ):
        raise ValueError("pilot protocol requires explicit v2 training configuration")
    if (args.fine_tune_protocol is None) != (args.fine_tune_anchor is None) or (
        args.fine_tune_protocol is not None and (
            args.pilot_protocol is not None
            or not args.train or args.config is None or config.schema != BUDGET_CONFIG_SCHEMA
        )
    ):
        raise ValueError("fine-tuning requires an explicit v2 config, protocol and anchor")
    if args.attempt_started_at is not None and (
        (args.pilot_protocol is None and args.fine_tune_protocol is None)
        or not 0 <= args.attempt_started_at <= time.monotonic()
    ):
        raise ValueError("invalid pilot monotonic attempt start")
    with training_runtime(config.device) as device:
        _cuda_preflight(config, device)
        return _ready_run(args, config, device)


def _ready_run(args: argparse.Namespace, config: TrainingConfig, device: torch.device) -> dict:
    requested = args.manifest is not None or args.data_root is not None or args.train
    if requested:
        if args.manifest is None or args.data_root is None or config.manifest_sha256 is None:
            raise ValueError("real data needs --manifest, --data-root, and an approved config pin")
        manifest = load_manifest(args.manifest, config.manifest_sha256)
        pilot = None
        fine_tune = None
        if args.pilot_protocol is not None:
            from .pilot_diagnostics import pilot_protocol, validate_attachment
            from .training_config import parse_json

            pilot = parse_json(args.pilot_protocol.read_bytes())
            if pilot != pilot_protocol(manifest, config):
                raise ValueError("pilot protocol or fixed listening panel disagrees")
            validate_attachment(args.data_root, manifest)
        if args.fine_tune_protocol is not None:
            from .fine_tune import FineTune, fine_tune_config, fine_tune_protocol, load_anchor
            from .pilot_diagnostics import validate_attachment
            from .training_config import canonical_json, parse_json

            document = parse_json(args.fine_tune_protocol.read_bytes())
            started = (
                time.monotonic() if args.attempt_started_at is None else args.attempt_started_at
            )
            args.attempt_started_at = started
            if config.manifest_sha256 == fine_tune_config().manifest_sha256:
                if config != fine_tune_config() or canonical_json(document) != canonical_json(
                    fine_tune_protocol(manifest, document.get("arm"))
                ):
                    raise ValueError("fine-tuning protocol or configuration disagrees")
                fine_tune = FineTune(
                    document, args.fine_tune_anchor, started + config.wall_time_seconds
                )
                if args.resume is not None:
                    load_anchor(fine_tune.anchor)
                validate_attachment(args.data_root, manifest)
            else:
                from .expanded import (
                    ExpandedFineTune,
                    expanded_config,
                    expanded_protocol,
                    load_expanded_anchor,
                    validate_expanded_attachment,
                )

                if config != expanded_config() or canonical_json(document) != canonical_json(
                    expanded_protocol(manifest)
                ):
                    raise ValueError("expanded protocol or configuration disagrees")
                fine_tune = ExpandedFineTune(
                    document, args.fine_tune_anchor, started + config.wall_time_seconds
                )
                if args.resume is not None:
                    load_expanded_anchor(fine_tune.anchor)
                validate_expanded_attachment(args.data_root, manifest)
        audio = TrainingAudio(manifest, args.data_root)
        if args.train:
            output = args.out_dir.resolve()
            if output.exists() or not output.parent.is_dir() or output.is_relative_to(audio.root):
                raise ValueError("use a fresh output with an existing parent outside the data root")
            if config.schema == BUDGET_CONFIG_SCHEMA:
                resume = (args.resume, args.resume_receipt_sha256) if args.resume else None
                rng = random.getstate()
                try:
                    with torch.random.fork_rng(
                        devices=[device.index] if device.type == "cuda" else []
                    ):
                        return _run_budgeted(
                            config,
                            manifest,
                            audio,
                            output,
                            device,
                            resume=resume,
                            attempt_updates=args.attempt_updates,
                            pilot_protocol=pilot,
                            started_at=args.attempt_started_at,
                            fine_tune=fine_tune,
                        )
                finally:
                    random.setstate(rng)
            return _run_training(config, manifest, audio, output)
        data = {
            "dataset_id": manifest.dataset_id,
            "manifest_sha256": manifest.sha256,
            "role_counts": {role: sum(row.role == role for row in manifest.rows) for role in ROLES},
            "train_dev_file_hashes_verified": True,
        }
    else:
        if config.manifest_sha256 is not None:
            raise ValueError("a pinned data configuration requires --manifest and --data-root")
        data = None

    model = initialize_backbone(config.seed)
    return {
        "mode": "dry-run",
        "device": config.device,
        "accelerator": accelerator_record(device),
        "config_sha256": config.sha256,
        "base_parameters": sum(param.numel() for param in model.parameters()),
        "data": data,
    }


if __name__ == "__main__":
    raise SystemExit(main())
