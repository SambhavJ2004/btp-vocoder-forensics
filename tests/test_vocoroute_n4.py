import base64
import hashlib
import io
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import soundfile as sf  # noqa: E402

from vocoroute.n3_expert import CAP, DenseExpert  # noqa: E402
from vocoroute.n4.demo import inference_response, wav64  # noqa: E402
from vocoroute.n4.experiment import fixture, label_document, label_record  # noqa: E402
from vocoroute.n4.fit import fit_router, load_router, save_router  # noqa: E402
from vocoroute.n4.inference import choose_patches, from_spectrum, load_expert  # noqa: E402
from vocoroute.n4.router import BenefitRouter, patch_descriptors  # noqa: E402
from vocoroute.n4.utility import candidate_pool, evaluate_policies, label_patches  # noqa: E402
from vocoroute.refinement import FREQ_TILES, patch_count  # noqa: E402
from vocoroute.vocos_adapter import VocosAdapter  # noqa: E402
from vocoroute.vocos_feasibility import native_analysis  # noqa: E402


class NativeSynthesis(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(1024))

    def forward(self, spectrum):
        return torch.istft(spectrum, 1024, 256, window=self.window)


class FixtureAdapter(VocosAdapter):
    def __init__(self):
        official = torch.nn.Module()
        official.head = torch.nn.Module()
        official.head.istft = NativeSynthesis()
        official.feature_extractor = torch.nn.Identity()
        super().__init__(official)

    def spectrum(self, waveform):
        return native_analysis(waveform, self)


@pytest.fixture(scope="module", autouse=True)
def threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def models():
    adapter = FixtureAdapter()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(23)
        expert = DenseExpert(phase_only=False).eval()
    with torch.no_grad():
        expert.expert.head.bias.copy_(torch.tensor([0.35, 0.3]))
    return adapter, expert.requires_grad_(False)


def test_features_mask_partial_cores_and_sample_diverse_candidates():
    grid = torch.full((1, 513, 33), 2 + 0j, dtype=torch.complex64)
    features, energy = patch_descriptors(grid)
    assert features.shape == (1, patch_count(33), 16)
    assert torch.allclose(features[..., 0], torch.full_like(energy, torch.tensor(2.0).log()))
    assert torch.equal(energy, torch.full_like(energy, 4))
    assert torch.allclose(features[..., 8], torch.zeros_like(energy), atol=1e-6)
    pool = candidate_pool(torch.arange(8 * FREQ_TILES, dtype=torch.float32), "fixture", limit=24)
    assert pool == candidate_pool(
        torch.arange(8 * FREQ_TILES, dtype=torch.float32), "fixture", limit=24
    )
    assert [len(c) for c in pool.coverage()["strata_in_pool"]] == [3, 4, 3, 2]
    assert pool.coverage()["scope"] == "restricted_pool"
    count = patch_count(33)
    assert candidate_pool(torch.ones(count), "fixture").coverage()["scope"] == "full_grid"


def test_labels_use_actual_synthesis_and_joint_evaluation(models):
    adapter, expert = models
    base = adapter(fixture(0)).spectrum
    pool = candidate_pool(patch_descriptors(base)[1][0], "fixture", limit=12)
    tile = max(
        pool.ids,
        key=lambda i: float(base[:, 1 + 32 * (i % 16) : 1 + 32 * (i % 16 + 1)].abs().sum()),
    )
    zero = adapter.synthesize(base)
    refined = expert.refine_selected(base, torch.tensor([[tile]]))
    target = adapter.synthesize(refined)
    before, labels = label_patches(adapter, expert, base, target, pool)
    row = next(row for row in labels if row["tile"] == tile)
    assert row["utility"] == pytest.approx(before["loss"] - row["loss"])
    assert row["loss"] < 1e-7 and row["utility"] > 0
    _, negative = label_patches(adapter, expert, base, zero, pool)
    assert next(row for row in negative if row["tile"] == tile)["utility"] < 0
    output = evaluate_policies(adapter, expert, base, target, pool, "fixture")
    assert output["signs"]["positive"] > 0
    assert len(output["policies"]) == 16
    for row in output["policies"]:
        assert len(row["tiles"]) == row["k"] and set(row["tiles"]).issubset(pool.ids)
        assert row["interaction"] == pytest.approx(row["utility"] - row["isolated_sum"])
        assert row["new_cap_crossings"] == row["pcm16_out_of_range"] == 0 and row["endpoints_exact"]


def test_router_fit_serialization_and_role_check(models, tmp_path):
    adapter, expert = models
    records = []
    for idx in range(2):
        base = adapter(fixture(idx)).spectrum
        features, energy = patch_descriptors(base)
        pool = candidate_pool(energy[0], f"test-{idx}", limit=12)
        ids = [] if idx else [max(pool.ids, key=lambda i: float(energy[0, i]))]
        target = adapter.synthesize(
            expert.refine_selected(base, torch.tensor([ids], dtype=torch.long))
        )
        records.append(
            label_record(adapter, expert, base, target, pool, f"test-{idx}", "synthetic")
        )
    doc = label_document("synthetic", records)
    with pytest.raises(ValueError, match="only TRAIN or synthetic"):
        fit_router(dict(doc, role="select"))
    router, metrics = fit_router(doc, steps=120)
    assert metrics["final_scaled_mse"] < 0.35 * metrics["initial_scaled_mse"]
    assert sum(p.numel() for p in router.parameters()) == 577
    path = tmp_path / "router.pt"
    sha = save_router(path, router, metrics)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    loaded, restored = load_router(path, sha)
    assert restored == metrics and torch.equal(router(features), loaded(features))
    with pytest.raises(ValueError, match="SHA-256"):
        load_router(path, "0" * 64)


def test_sparse_dispatch_k_zero_cap_and_all_tile_parity(models):
    adapter, expert = models
    base = adapter(fixture(0)).spectrum
    base[:, 100] = 99.7
    calls = []
    hook = expert.expert.register_forward_hook(lambda _, args, __: calls.append(args[0].shape))
    try:
        wave, ids, spectrum = from_spectrum(adapter, expert, base, "learned", 0)
        assert not calls and ids.numel() == 0 and spectrum is base
        assert torch.equal(wave, adapter.synthesize(base))
        router = BenefitRouter().eval()
        probe, ids, spectrum = from_spectrum(adapter, expert, base, "learned", 4, router=router)
        again, same_ids, _ = from_spectrum(adapter, expert, base, "learned", 4, router=router)
        assert torch.equal(probe, again) and torch.equal(ids, same_ids)
        assert calls[0] == calls[1] == (4, 8, 28, 48)
        assert torch.equal(spectrum[:, [0, -1]], base[:, [0, -1]])
        assert not ((spectrum.abs() > CAP) & (base.abs() <= CAP)).any()
        _, _, dense = from_spectrum(adapter, expert, base, "dense")
        n = patch_count(base.shape[-1])
        _, _, tiled = from_spectrum(adapter, expert, base, "energy", n)
        assert calls[-1][0] == n
        torch.testing.assert_close(dense, tiled, rtol=3e-5, atol=2e-5)
        torch.testing.assert_close(
            adapter.synthesize(dense), adapter.synthesize(tiled), rtol=3e-5, atol=2e-6
        )
    finally:
        hook.remove()
    scores = torch.tensor([[0.3, 0, -1, 0.3, 0.3]])
    assert choose_patches(scores, 5).tolist() == [[0, 3, 4, 1, 2]]
    assert choose_patches(scores, 5, True).tolist() == [[0, 3, 4]]


def test_dashboard_response_uses_native_audio_and_actual_patches(models):
    adapter, expert = models
    body = base64.b64decode(wav64(fixture(0)))
    result = inference_response(
        adapter, expert, None, ("energy",), body, {"mode": ["energy"], "k": ["4"]}
    )
    wave, rate = sf.read(io.BytesIO(base64.b64decode(result["wave"])))
    assert rate == 24000 and wave.shape == (fixture(0).shape[-1],)
    assert result["sparse_count"] == len(result["patches"]) == 4 and result["dense_calls"] == 0
    assert result["latency_ms"] > 0 and len(result["spectrogram"]) == 96
    assert result["stats"]["new_cap_crossings"] == 0


def test_frozen_epoch4_checkpoint_is_optional_and_hash_gated(tmp_path):
    invalid = tmp_path / "paired-state.bin"
    invalid.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="independent N3.2C.6 file pin"):
        load_expert(invalid)
    path = Path("runs/vocoroute-n3.2c6/manual-150516018-v1/paired-state.bin")
    if path.is_file():
        expert = load_expert(path)
        assert not expert.training and not any(p.requires_grad for p in expert.parameters())
        assert sum(p.numel() for p in expert.parameters()) == 21098
