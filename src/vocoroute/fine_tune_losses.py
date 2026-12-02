"""Training-only N2B.4 objectives on the raw complex STFT grid."""

from dataclasses import dataclass

import torch
from torch import Tensor

from .training_config import SPECTRAL_FLOOR, finite_number

RAW_MAGNITUDE_FLOOR = 0.01


@dataclass(frozen=True)
class AuxiliaryWeights:
    magnitude: float = 0.0
    consistency: float = 0.0

    def __post_init__(self):
        if any(not finite_number(x) or x < 0 for x in (self.magnitude, self.consistency)):
            raise ValueError("auxiliary weights must be finite and nonnegative")


def raw_magnitude_loss(raw: Tensor, reference: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return the magnitude objective and its normalized linear and soft-log terms."""
    scale = RAW_MAGNITUDE_FLOOR
    pred, ref = raw.abs(), reference.detach().abs()
    linear = ((pred - ref).abs().mean(dim=(1, 2)) / ref.mean(dim=(1, 2)).clamp_min(scale)).mean()
    log = (torch.log1p(pred / scale) - torch.log1p(ref / scale)).abs().mean()
    return 0.5 * (linear + log), linear, log


def spectral_consistency(raw: Tensor, projected: Tensor, reference: Tensor) -> Tensor:
    """Normalize the complex projection residual by reference RMS with a silence floor."""
    norm = torch.linalg.vector_norm
    floor = RAW_MAGNITUDE_FLOOR * (reference.shape[1] * reference.shape[2]) ** 0.5
    return (
        norm(raw - projected, dim=(1, 2)) / norm(reference.detach(), dim=(1, 2)).clamp_min(floor)
    ).mean()


def raw_consistency_residual(raw: Tensor, projected: Tensor) -> Tensor:
    norm = torch.linalg.vector_norm
    return (norm(raw - projected, dim=(1, 2)) / norm(raw, dim=(1, 2)).clamp_min(
        SPECTRAL_FLOOR
    )).mean()


def objective(model, waveform: Tensor, weights: AuxiliaryWeights):
    """Return original terms, the optimized sum, and only the enabled training terms."""
    if weights == AuxiliaryWeights():
        existing = model(waveform)
        return existing, existing.total, {}
    target = waveform.to(device=model.frontend.window.device, dtype=torch.float32).detach()
    if target.ndim != 1 or not target.numel() or not torch.isfinite(target).all():
        raise ValueError("expected a finite, nonempty mono waveform")
    target = target.unsqueeze(0)
    reference = model.frontend.analyze(target)
    raw = model.backbone(model.frontend.condition(reference))
    prediction = model.frontend.synthesize(raw, target.shape[-1])
    existing = model.loss(prediction, target)
    total, extra = existing.total, {}
    if weights.magnitude:
        magnitude, linear, log = raw_magnitude_loss(raw, reference)
        total = total + weights.magnitude * magnitude
        extra.update(raw_magnitude=magnitude, raw_linear=linear, raw_log=log)
    if weights.consistency:
        consistency = spectral_consistency(raw, model.frontend.analyze(prediction), reference)
        total = total + weights.consistency * consistency
        extra["spectral_consistency"] = consistency
    extra["optimization_objective"] = total
    return existing, total, extra
