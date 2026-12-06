"""DEV panel controls and spectral diagnostics on in-memory fixtures."""

from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")
pytest.importorskip("pyloudnorm")

from vocoroute.vocos_feasibility import (  # noqa: E402
    CONDITIONS,
    PANEL,
    PRIMARY,
    native_consistency,
    panel_order,
    phase_metrics,
    waveform_stats,
    write_listening,
)


def test_frozen_primary_and_balancing():
    assert len(PRIMARY) == len({uid.split("_")[0] for uid in PRIMARY}) == 10
    assert {"p227_033", "p250_314", "p308_132"} <= set(PRIMARY)
    assert set(Counter(uid.split("_")[0] for uid in PANEL).values()) == {2}
    order = list(panel_order(2))
    assert order == list(panel_order(2))
    assert {uid for uid, _ in order[:10]} == set(PRIMARY)
    for subset, bounds in ((order[:10], {3, 4}), (order, {6, 7})):
        counts = Counter(
            (position, label) for _, labels in subset for position, label in enumerate(labels)
        )
        assert len(counts) == 9 and set(counts.values()) == bounds


def test_zero_energy_and_defined_phase():
    value = torch.ones((1, 513, 7), dtype=torch.complex64)
    same = phase_metrics(value, value)
    opposite = phase_metrics(-value, value)
    silence = phase_metrics(torch.zeros_like(value), torch.zeros_like(value))
    assert same["phase_absolute"] == 0
    assert opposite["phase_absolute"] == pytest.approx(2)
    assert opposite["phase_frequency"] == opposite["phase_time"] == 0
    assert phase_metrics(torch.zeros_like(value), value)["phase_absolute"] == pytest.approx(1)
    assert all(item == 0 for item in silence.values())


def test_consistency_reports_only_real_endpoints_and_keeps_input():
    spectrum = torch.ones((1, 513, 7), dtype=torch.complex64)
    actual = spectrum.clone()
    actual[:, [0, -1]] += 4j
    assert all(x == 0 for x in native_consistency(actual, spectrum).values())
    assert actual[:, [0, -1]].imag.min() == 4
    actual[:, 1, 0] += 1
    values = native_consistency(actual, spectrum)
    assert values["edge"] > values["all"] > values["interior"] == 0


def test_audio_stats_expose_clipping_and_nonfinite():
    stats = waveform_stats(np.array([1, -1, -1.1, np.inf, np.nan], dtype=np.float32))
    assert stats["pcm16_out_of_range"] == stats["nonfinite"] == 2


def test_blind_export_includes_ratings_and_separate_keys(tmp_path):
    waveforms = {
        uid: {
            name: np.full(1025, 0.125 + j / 8192, dtype=np.float32)
            for j, name in enumerate(CONDITIONS)
        }
        for uid in PANEL
    }
    result = write_listening(tmp_path, waveforms, seed=20260907)
    for group, n in (("full", 60), ("primary", 30)):
        assert result[group]["wavs"] == n
        assert len(list((tmp_path / group).rglob("*.wav"))) == n
        assert len((tmp_path / group / "ratings.csv").read_text().splitlines()) == n + 1
        assert (tmp_path / "keys" / f"{group}-condition-key.json").is_file()
