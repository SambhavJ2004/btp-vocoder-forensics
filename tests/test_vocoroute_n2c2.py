"""Pair-level playback timing and bounded intervention geometry."""

from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")
pytest.importorskip("pyloudnorm")

from vocoroute.vocos_feasibility import PRIMARY  # noqa: E402
from vocoroute.vocos_headroom import (  # noqa: E402
    bounded_corrections,
    candidate_energy,
    render_spectrum,
    sample_support,
    seeded_order,
)
from vocoroute.vocos_listening import balanced_pairs, pair_timing, write_clip  # noqa: E402


def test_alignment_detects_delay_and_insufficient_active_quarters():
    n, rate = 8192, 24_000
    t = np.arange(n, dtype=np.float32)
    chunks = [np.exp(-(((t - (i + 0.5) * n / 4) / 100) ** 2)) for i in range(4)]
    wave = sum(chunks)
    assert pair_timing(wave, wave, rate)["passed"]
    delayed = np.concatenate((np.zeros(160), wave[:-160]))
    report = pair_timing(wave, delayed, rate)
    assert not report["passed"]
    assert report["peak_lag"] > 128
    report = pair_timing(chunks[1] + chunks[2], chunks[1] + chunks[2], rate)
    assert report["peak_lag"] == 0
    assert report["zero_lag_r"] == pytest.approx(1)
    assert sum(item["active"] for item in report["quarters"]) == 2
    assert not report["passed"]


def test_balanced_pair_order_and_native_float_identity(tmp_path):
    order = balanced_pairs(9)
    assert order == balanced_pairs(9)
    assert Counter(labels[0] for labels in order.values()) == {"vocos": 10, "reference": 10}
    assert Counter(order[uid][0] for uid in PRIMARY) == {"vocos": 5, "reference": 5}
    wave = np.array([-0.2, 0.12, 0.0, -0.2], dtype=np.float32)
    result = write_clip(tmp_path / "example.wav", wave, 24_000, pcm16=False)
    assert result["rate"] == 24_000 and result["samples"] == len(wave)


def test_candidate_pool_is_bounded_deterministic_and_controls_ties():
    empty = torch.zeros(1, 513, 33, dtype=torch.complex64)
    assert candidate_energy(empty) == [(i, 0) for i in range(16)]
    ordered = seeded_order("example", list(range(16)))
    assert ordered == seeded_order("example", list(reversed(range(16))))
    assert set(ordered) == set(range(16))
    empty[0, 420, 32] = 10
    assert candidate_energy(empty)[0][0] == 45


def test_bounds_partial_tiles_raw_endpoints_and_zero_control():
    base = torch.full((1, 513, 33), complex(1, 0.25), dtype=torch.complex64)
    target = 10j * base
    target[:, 12, 3] = 0
    ids = torch.tensor([0, 47])
    delta = bounded_corrections(base, target, ids)
    assert delta.shape == (2, 2, 20, 40)
    assert delta[:, 0].abs().max() == pytest.approx(0.35)
    assert delta[:, 1].abs().max() == pytest.approx(torch.pi / 4)
    assert not delta[0, :, 5, 15].any()
    assert torch.equal(render_spectrum(base, ids, delta, "zero"), base)
    phase = render_spectrum(base, ids, delta, "phase")
    torch.testing.assert_close(phase.abs(), base.abs())
    joint = render_spectrum(base, ids, delta, "joint")
    assert torch.equal(joint[:, [0, -1]], base[:, [0, -1]])
    assert torch.equal(joint[0, 256], base[0, 256])
    length = 32 * 256
    assert sample_support(0, length, 33) == (0, 4864)
    assert sample_support(47, length, 33) == (7168, length)
