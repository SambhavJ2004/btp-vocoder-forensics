"""Standalone native Vocos mel-to-waveform inference for the N4.3 router."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor

from ..n3_expert import CAP, DenseExpert
from ..vocos_adapter import FFT, HOP, SAMPLE_RATE, VocosAdapter
from .inference import from_spectrum
from .router import BenefitRouter

PCM16_LOW, PCM16_HIGH = -1.0, 32767 / 32768


@dataclass(frozen=True)
class NativeMelConfig:
    sample_rate: int = SAMPLE_RATE
    n_fft: int = FFT
    hop: int = HOP
    n_mels: int = 100
    padding: str = "center"
    convention: str = "vocos-mel-24khz-0.1.0-log-amplitude"


NATIVE_MEL = NativeMelConfig()


class MelOutput(NamedTuple):
    waveform: Tensor
    spectrum: Tensor
    patch_ids: Tensor
    sample_rate: int
    requested_patches: int | None


def output_safety(base: Tensor, corrected: Tensor, waveform: Tensor) -> None:
    if (
        waveform.shape != (base.shape[0], (base.shape[-1] - 1) * HOP)
        or corrected.shape != base.shape
    ):
        raise ValueError("native inference changed sample support")
    if not corrected.isfinite().all() or not waveform.isfinite().all():
        raise ValueError("native inference produced nonfinite output")
    if not torch.equal(corrected[:, [0, -1]], base[:, [0, -1]]):
        raise ValueError("native complex endpoints changed")
    crossings = int(((corrected.abs() > CAP) & (base.abs() <= CAP)).sum())
    excursions = int(((waveform < PCM16_LOW) | (waveform > PCM16_HIGH)).sum())
    if crossings or excursions:
        raise ValueError(
            f"unsafe native output ({crossings} new cap crossings, {excursions} PCM16 excursions)"
        )


@torch.inference_mode()
def synthesize_mel(
    adapter: VocosAdapter,
    expert: DenseExpert,
    mel: Tensor,
    *,
    config: NativeMelConfig = NATIVE_MEL,
    mode: str = "baseline",
    budget: int = 0,
    router: BenefitRouter | None = None,
) -> MelOutput:
    """Synthesize from official log-mel frames without a reference or waveform input."""
    if (
        type(config) is not NativeMelConfig
        or config != NATIVE_MEL
        or mel.ndim != 3
        or mel.shape[0] != 1
        or mel.shape[1] != NATIVE_MEL.n_mels
        or mel.shape[-1] < 2
        or mel.dtype != torch.float32
        or not mel.isfinite().all()
    ):
        raise ValueError("expected native Vocos 24 kHz FP32 log-mel frames [1, 100, T]")
    if mode not in ("baseline", "dense", "fixed", "adaptive"):
        raise ValueError("unknown native vocoder mode")
    if mode in ("baseline", "dense") and budget != 0:
        raise ValueError("baseline and dense modes do not take a sparse patch budget")
    if mode == "dense" or (mode in ("fixed", "adaptive") and budget):
        if not isinstance(expert, DenseExpert) or expert._magnitude_cap is None:
            raise ValueError("refinement requires the cap-aware expert")
    base = adapter.spectrum(mel)
    selected_mode = "learned" if mode in ("fixed", "adaptive") else mode
    wave, ids, corrected = from_spectrum(
        adapter,
        expert,
        base,
        selected_mode,
        budget,
        router=router,
        positive_only=mode == "adaptive",
    )
    output_safety(base, corrected, wave)
    return MelOutput(wave, corrected, ids, SAMPLE_RATE, None if mode == "dense" else budget)
