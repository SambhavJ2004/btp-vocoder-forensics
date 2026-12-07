"""N3 dense experts, native reconstruction losses, and frozen-model admission."""

import hashlib
import math
from itertools import combinations
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .refinement import (
    FREQ_OVERLAP,
    HALO,
    LOG_GAIN_LIMIT,
    PHASE_LIMIT,
    PREDICTED_BINS,
    TIME_OVERLAP,
    PhaseExpert,
    SelectiveRefiner,
    _feature_canvas,
)
from .spectral import validate_spectrum
from .training_config import SPECTRAL_FLOOR as FLOOR
from .vocos_adapter import FFT, HOP, MAGNITUDE_CAP
from .vocos_feasibility import native_analysis, native_consistency, phase_metrics, waveform_stats

WEIGHTS = {"sc": 1.0, "log_magnitude": 0.5, "time": 0.5, "frequency": 0.5, "residual": 0.01}
CAP = MAGNITUDE_CAP + 4 * torch.finfo(torch.float32).eps * MAGNITUDE_CAP
GAIN_POLICY = "vocos-native-cap-post-fusion-v1"
EXPERT_PARAMETERS = 21_098


def _tensor_hash(tensors) -> str:
    sha = hashlib.sha256()
    for name, value in sorted(tensors, key=lambda entry: entry[0]):
        sha.update(repr((name, str(value.dtype), tuple(value.shape))).encode() + b"\0")
        raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        sha.update(raw.numpy())
    return sha.hexdigest()


def backbone_hashes(adapter) -> dict:
    return {
        "parameters": _tensor_hash(adapter.official.named_parameters()),
        "buffers": _tensor_hash(adapter.official.named_buffers()),
    }


def check_backbone(adapter, hashes: dict, optimizers=(), *, verify_bytes=True) -> None:
    official = adapter.official
    if any(module.training for module in official.modules()):
        raise ValueError("frozen Vocos is outside evaluation mode")
    params = tuple(official.parameters())
    if any(p.requires_grad or p.grad is not None for p in params):
        raise ValueError("frozen Vocos has trainable parameters or gradients")
    forbidden = {id(p) for p in params}
    if forbidden.intersection(
        id(p)
        for optimizer in optimizers
        for group in optimizer.param_groups
        for p in group["params"]
    ):
        raise ValueError("Vocos parameter entered an expert optimizer")
    if verify_bytes and backbone_hashes(adapter) != hashes:
        raise ValueError("frozen Vocos parameters or buffers changed")


class MaskedExpert(PhaseExpert):
    def __init__(self, phase_only: bool):
        super().__init__()
        self.phase_only = phase_only
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.zero_()

    def forward(self, features: Tensor) -> Tensor:
        residual = super().forward(features)
        if self.phase_only:
            phase = residual[:, 1:2]
            return torch.cat((torch.zeros_like(phase), phase), dim=1)
        return residual


class DenseExpert(SelectiveRefiner):
    """Use the N1 geometry for dense training and sparse equivalence checks."""

    _magnitude_cap = (MAGNITUDE_CAP, CAP)

    def __init__(self, phase_only: bool):
        nn.Module.__init__(self)
        self.expert = MaskedExpert(phase_only)

    def dense_residual(self, spectrum: Tensor) -> Tensor:
        validate_spectrum(spectrum)
        t, f = TIME_OVERLAP + HALO, FREQ_OVERLAP + HALO
        output = self.expert(_feature_canvas(spectrum))
        return output[:, :, t : t + spectrum.shape[-1], f : f + PREDICTED_BINS]

    def dense(self, spectrum: Tensor) -> Tensor:
        return self._apply_residual(spectrum, self.dense_residual(spectrum))


def initialize_arms(seed: int, device: torch.device) -> dict[str, DenseExpert]:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        models = {"B": DenseExpert(True), "C": DenseExpert(False)}
        models["C"].load_state_dict(models["B"].state_dict(), strict=True)
    if any(
        sum(p.numel() for p in arm.parameters()) != EXPERT_PARAMETERS for arm in models.values()
    ):
        raise ValueError("unexpected N3 expert parameter count")
    return {arm: model.to(device) for arm, model in models.items()}


class Prediction(NamedTuple):
    spectrum: Tensor
    wave: Tensor
    residual: Tensor | None


def predict(adapter, spectrum: Tensor, expert: DenseExpert | None = None) -> Prediction:
    """Inference API accepts only the base spectrum. Targets are loss inputs."""
    validate_spectrum(spectrum)
    residual = expert.dense_residual(spectrum) if expert is not None else None
    # Keep the head proposal for the original residual penalty. Synthesis uses
    # the effective constraint shared by dense and sparse refinement.
    corrected = expert._apply_residual(spectrum, residual) if expert is not None else spectrum
    wave = adapter.synthesize(corrected)
    return Prediction(corrected, wave, residual)


@torch.no_grad()
def verify_zero(adapter, spectrum: Tensor, experts: dict[str, DenseExpert]) -> None:
    base = predict(adapter, spectrum)
    for expert in experts.values():
        other = predict(adapter, spectrum, expert)
        if (
            other.residual.count_nonzero()
            or not torch.equal(other.spectrum, base.spectrum)
            or not torch.equal(other.wave, base.wave)
        ):
            raise ValueError("dense zero correction diverged from unmodified Vocos")


def magnitude_terms(analyzed: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    mag, ref = analyzed.abs(), target.abs()
    sc = torch.linalg.vector_norm(mag - ref) / torch.linalg.vector_norm(ref).clamp_min(FLOOR)
    log = (mag.clamp_min(FLOOR).log() - ref.clamp_min(FLOOR).log()).abs().mean()
    return sc, log


def phase_loss(analyzed: Tensor, target: Tensor, dim: int) -> Tensor:
    pred, ref = analyzed[:, 1:-1], target[:, 1:-1]
    ref_mag = ref.abs()
    p = pred / pred.abs().clamp_min(FLOOR)
    r = ref / ref_mag.clamp_min(FLOOR)
    before = [slice(None)] * 3
    after = before.copy()
    before[dim], after[dim] = slice(None, -1), slice(1, None)
    i, j = tuple(before), tuple(after)
    smaller = torch.minimum(ref_mag[i], ref_mag[j])
    weights = torch.where(smaller >= FLOOR, smaller.square(), 0)
    delta = (p[j] * p[i].conj()) * (r[j] * r[i].conj()).conj()
    return ((1 - delta.real.clamp(-1, 1)) * weights).sum() / weights.sum().clamp_min(FLOOR**2)


def _differentiable_native_analysis(waveform: Tensor, adapter) -> Tensor:
    """Match centered native analysis without the CUDA reflection-pad backward op."""
    pad = FFT // 2
    if waveform.ndim not in (1, 2) or waveform.shape[-1] <= pad:
        raise ValueError(f"N3 reanalysis needs a waveform longer than {pad} samples")
    left = waveform[..., 1 : pad + 1].flip(-1)
    right = waveform[..., -pad - 1 : -1].flip(-1)
    return torch.stft(
        torch.cat((left, waveform, right), dim=-1),
        FFT,
        HOP,
        window=adapter.official.head.istft.window,
        center=False,
        normalized=False,
        onesided=True,
        return_complex=True,
    )


def losses(adapter, prediction: Prediction, target: Tensor) -> dict[str, Tensor]:
    if prediction.wave.shape != target.shape or target.shape[0] != 1:
        raise ValueError("N3 loss expects one matched native waveform")
    analyzed = _differentiable_native_analysis(prediction.wave, adapter)
    reference = native_analysis(target.detach(), adapter)
    sc, log = magnitude_terms(analyzed, reference)
    gain, phase = prediction.residual.unbind(dim=1)
    return {
        "sc": sc,
        "log_magnitude": log,
        "time": phase_loss(analyzed, reference, 2),
        "frequency": phase_loss(analyzed, reference, 1),
        "residual": ((gain / LOG_GAIN_LIMIT).square() + (phase / PHASE_LIMIT).square()).mean(),
    }


def weighted(terms: dict[str, Tensor], weights=WEIGHTS) -> Tensor:
    return sum(weights[name] * terms[name] for name in weights)


def gradient_contributions(terms: dict[str, Tensor], parameters) -> dict:
    params = tuple(parameters)
    flattened = {}
    for name in WEIGHTS:
        grads = torch.autograd.grad(terms[name], params, retain_graph=True, allow_unused=True)
        flattened[name] = torch.cat(
            [
                (torch.zeros_like(p) if g is None else g).detach().reshape(-1)
                for p, g in zip(params, grads, strict=True)
            ]
        ).double()
    norms = {name: float(vec.norm()) for name, vec in flattened.items()}
    combined = sum(WEIGHTS[name] * vec for name, vec in flattened.items())
    if not all(math.isfinite(value) for value in (*norms.values(), float(combined.norm()))):
        raise ValueError("nonfinite loss contribution gradient")
    return {
        "raw_losses": {name: float(t.detach()) for name, t in terms.items()},
        "weighted_losses": {name: float(t.detach()) * WEIGHTS[name] for name, t in terms.items()},
        "gradient_norms": norms,
        "weighted_gradient_norms": {name: n * WEIGHTS[name] for name, n in norms.items()},
        "combined_gradient_norm": float(combined.norm()),
        "cosines": {
            f"{a}/{b}": float((flattened[a] @ flattened[b]) / (norms[a] * norms[b]))
            if norms[a] and norms[b]
            else None
            for a, b in combinations(WEIGHTS, 2)
        },
    }


@torch.no_grad()
def evaluate_prediction(adapter, base: Tensor, output: Prediction, target: Tensor) -> dict:
    length_ok = output.wave.shape == target.shape
    endpoints_ok = torch.equal(output.spectrum[:, [0, -1]], base[:, [0, -1]])
    if not length_ok or not endpoints_ok:
        # No objective score can legitimize a fundamentally unmatched waveform.
        raise ValueError("N3 evaluation waveform length or raw endpoint mismatch")
    if not torch.isfinite(output.spectrum).all() or not torch.isfinite(output.wave).all():
        raise ValueError("nonfinite N3 evaluation output")
    analyzed = native_analysis(output.wave, adapter)
    reference = native_analysis(target, adapter)
    if not analyzed.isfinite().all() or not reference.isfinite().all():
        raise ValueError("nonfinite N3 evaluation reanalysis")
    sc, log = magnitude_terms(analyzed, reference)
    phase = phase_metrics(analyzed, reference)
    consistency = native_consistency(output.spectrum, analyzed)
    return {
        "sc": float(sc),
        "log_magnitude": float(log),
        "time": phase["phase_time"],
        "frequency": phase["phase_frequency"],
        "absolute_phase": phase["phase_absolute"],
        "consistency": consistency["all"],
        "consistency_edge": consistency["edge"],
        "consistency_interior": consistency["interior"],
        "waveform_mae": float((output.wave - target).abs().mean()),
        "linear_magnitude": float((analyzed.abs() - reference.abs()).abs().mean()),
        "phase_coverage": phase,
        **waveform_stats(output.wave[0].cpu().numpy()),
        "new_cap_crossings": int(((output.spectrum.abs() > CAP) & (base.abs() <= CAP)).sum()),
        "length_ok": length_ok,
        "endpoints_ok": endpoints_ok,
    }
