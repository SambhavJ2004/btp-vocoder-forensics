"""Native 24 kHz spectral interface to the pinned Vocos mel release."""

import hashlib
import io
from importlib.metadata import version
from pathlib import Path

import torch
from torch import Tensor, nn

from .model import Synthesis
from .refinement import SelectiveRefiner

MODEL_ID = "charactr/vocos-mel-24khz"
REVISION = "0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21"
VOCOS_RELEASE = "0.1.0"
SAMPLE_RATE = 24_000
FFT = 1024
HOP = 256
PARAMETERS = 13_531_650
MAGNITUDE_CAP = 100.0  # Pinned official ISTFTHead magnitude clamp, before complex assembly.
FILES = {
    "config.yaml": (461, "da9033922f969a47f0c160010226919e59f27761fd5066f3828d46de6650b0fc"),
    "pytorch_model.bin": (
        54_365_991,
        "97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a",
    ),
}
_ALLOWED_CONFIG = {
    "feature_extractor": {
        "class_path": "vocos.feature_extractors.MelSpectrogramFeatures",
        "init_args": {
            "sample_rate": SAMPLE_RATE,
            "n_fft": FFT,
            "hop_length": HOP,
            "n_mels": 100,
            "padding": "center",
        },
    },
    "backbone": {
        "class_path": "vocos.models.VocosBackbone",
        "init_args": {
            "input_channels": 100,
            "dim": 512,
            "intermediate_dim": 1536,
            "num_layers": 8,
        },
    },
    "head": {
        "class_path": "vocos.heads.ISTFTHead",
        "init_args": {"dim": 512, "n_fft": FFT, "hop_length": HOP, "padding": "center"},
    },
}


def _verified_bytes(directory: Path, name: str) -> bytes:
    size, sha = FILES[name]
    with (directory / name).open("rb") as stream:
        data = stream.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"pinned Vocos file identity mismatch: {name}")
    return data


def _validate_config(raw: bytes) -> dict:
    import yaml

    data = yaml.safe_load(raw)
    if data != _ALLOWED_CONFIG:
        raise ValueError("unexpected Vocos configuration classes or arguments")
    return data


def validate_model_files(directory: Path) -> dict:
    config = _verified_bytes(directory, "config.yaml")
    _verified_bytes(directory, "pytorch_model.bin")
    return _validate_config(config)


def load_vocos(directory: Path) -> nn.Module:
    """Load local verified files exclusively, with no network or code deserialization."""
    config = _verified_bytes(directory, "config.yaml")
    weights = _verified_bytes(directory, "pytorch_model.bin")
    cfg = _validate_config(config)
    if version("vocos") != VOCOS_RELEASE:
        raise ValueError(f"N2C requires Vocos {VOCOS_RELEASE}")
    from vocos import Vocos
    from vocos.feature_extractors import MelSpectrogramFeatures
    from vocos.heads import ISTFTHead
    from vocos.models import VocosBackbone

    model = Vocos(
        MelSpectrogramFeatures(**cfg["feature_extractor"]["init_args"]),
        VocosBackbone(**cfg["backbone"]["init_args"]),
        ISTFTHead(**cfg["head"]["init_args"]),
    )
    model.load_state_dict(
        torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True),
        strict=True,
    )
    if sum(param.numel() for param in model.parameters()) != PARAMETERS:
        raise ValueError("unexpected Vocos generator parameter count")
    return model.eval().requires_grad_(False)


class VocosAdapter(nn.Module):
    """Expose raw complex endpoints and reuse the released centered iSTFT."""

    def __init__(self, official: nn.Module, refiner: SelectiveRefiner | None = None):
        super().__init__()
        self.official = official.eval().requires_grad_(False)
        self.refiner = refiner

    def train(self, mode: bool = True):
        if not isinstance(mode, bool):
            raise ValueError("training mode must be boolean")
        self.training = mode
        if self.refiner is not None:
            self.refiner.train(mode)
        self.official.eval()
        return self

    def spectrum(self, mel: Tensor) -> Tensor:
        hidden = self.official.backbone(mel)
        log_magnitude, phase = self.official.head.out(hidden).transpose(1, 2).chunk(2, dim=1)
        magnitude = torch.clip(torch.exp(log_magnitude), max=MAGNITUDE_CAP)
        return magnitude * (torch.cos(phase) + 1j * torch.sin(phase))

    def synthesize(self, spectrum: Tensor) -> Tensor:
        return self.official.head.istft(spectrum)

    def decode(self, mel: Tensor, *, k: int = 0, scores: Tensor | None = None) -> Synthesis:
        if type(k) is not int or k < 0:
            raise ValueError("patch budget must be a nonnegative integer")
        spectrum = self.spectrum(mel)
        if k == 0:
            ids = torch.empty((mel.shape[0], 0), dtype=torch.long, device=mel.device)
        else:
            if self.refiner is None:
                raise ValueError("positive patch budget requires an explicit refiner")
            spectrum, ids = self.refiner(spectrum, scores, k)
        return Synthesis(self.synthesize(spectrum), spectrum, ids)

    def forward(self, waveform: Tensor, *, k: int = 0, scores: Tensor | None = None) -> Synthesis:
        return self.decode(self.official.feature_extractor(waveform), k=k, scores=scores)


@torch.inference_mode()
def verify_native_parity(adapter: VocosAdapter, waveform: Tensor) -> dict:
    """Compare both official entry points against their zero-budget adapter paths."""
    captured = []
    handle = adapter.official.head.istft.register_forward_pre_hook(
        lambda _module, args: captured.append(args[0]),
    )

    def check(official_call, adapter_call):
        captured.clear()
        expected = official_call()
        if len(captured) != 1:
            raise ValueError("official Vocos must synthesize exactly once")
        reference = captured.pop()
        actual = adapter_call()
        if len(captured) != 1 or captured[0] is not actual.spectrum:
            raise ValueError("adapter must pass its raw spectrum to exactly one iSTFT")
        if not torch.equal(reference, actual.spectrum) or not torch.equal(
            expected, actual.waveform
        ):
            raise ValueError("official/adapter spectrum or waveform failed exact parity")
        if not actual.spectrum.isfinite().all() or not actual.waveform.isfinite().all():
            raise ValueError("nonfinite Vocos output")
        if actual.patch_ids.shape != (waveform.shape[0], 0):
            raise ValueError("native parity requires no selected patches")
        return actual

    try:
        actual = check(lambda: adapter.official(waveform), lambda: adapter(waveform))
        mel = adapter.official.feature_extractor(waveform)
        check(lambda: adapter.official.decode(mel), lambda: adapter.decode(mel))
    finally:
        handle.remove()
    length = waveform.shape[-1]
    frames = 1 + length // HOP
    if actual.spectrum.shape != (waveform.shape[0], 513, frames):
        raise ValueError("unexpected native Vocos spectrum shape")
    if actual.waveform.shape != (waveform.shape[0], (frames - 1) * HOP):
        raise ValueError("unexpected native Vocos waveform length")
    return {
        "input_samples": length,
        "output_samples": actual.waveform.shape[-1],
        "spectrum_shape": list(actual.spectrum.shape),
        "max_spectrum_difference": 0.0,
        "max_waveform_difference": 0.0,
        "nonzero_endpoint_imaginary_count": int(actual.spectrum[:, [0, -1]].imag.count_nonzero()),
        "istft_calls_per_path": 1,
        "expert_patches": 0,
    }
