"""Exact native Vocos behavior with an explicitly supplied verified checkpoint."""

import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")

from vocoroute import refinement, vocos_adapter  # noqa: E402


@pytest.fixture(scope="module")
def adapter():
    directory = os.environ.get("VOCOROUTE_VOCOS_MODEL")
    if not directory:
        pytest.skip("set VOCOROUTE_VOCOS_MODEL to run the opt-in pinned-weight parity tests")
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        official = vocos_adapter.load_vocos(Path(directory))
        assert sum(p.numel() for p in official.parameters()) == 13_531_650
        assert all(not p.requires_grad for p in official.parameters())
        yield vocos_adapter.VocosAdapter(official, refinement.SelectiveRefiner())
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize(
    "kind,length",
    [
        ("silence", 513),
        ("impulse", 1024),
        ("sinusoid", 1025),
        ("transient", 4097),
    ],
)
def test_exact_native_parity(adapter, monkeypatch, kind, length):
    def skipped(*args, **kwargs):
        pytest.fail("K=0 entered refinement or routing")

    for name in ("_feature_canvas", "top_k_patches", "apply_residual"):
        monkeypatch.setattr(refinement, name, skipped)
    monkeypatch.setattr(adapter.refiner, "forward", skipped)
    samples = torch.arange(length, dtype=torch.float32)
    wave = torch.zeros(length)
    if kind == "impulse":
        wave[0] = 1
    elif kind == "sinusoid":
        wave = 0.2 * torch.sin(2 * torch.pi * 440 * samples / 24_000)
    elif kind == "transient":
        wave = torch.cos(0.3 * samples) * torch.exp(-(((samples - length / 2) / 13) ** 2))
    parity = vocos_adapter.verify_native_parity(adapter, wave[None])
    assert parity["output_samples"] == length // 256 * 256
    assert parity["nonzero_endpoint_imaginary_count"] > 0
    assert parity["expert_patches"] == 0


@pytest.mark.parametrize("length", [1, 512])
def test_reflection_padding_rejects_same_lengths(adapter, length):
    message = "Padding size should be less than the corresponding input dimension"
    for model in (adapter, adapter.official):
        with pytest.raises(RuntimeError, match=message):
            model(torch.zeros(1, length))


def test_loader_checks_bytes_before_parsing(tmp_path):
    pytest.importorskip("yaml")
    (tmp_path / "config.yaml").write_text("not the official YAML", encoding="utf-8")
    with pytest.raises(ValueError, match="identity mismatch: config.yaml"):
        vocos_adapter.load_vocos(tmp_path)
