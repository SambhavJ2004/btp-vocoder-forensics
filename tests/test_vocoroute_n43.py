import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from vocoroute.n3_expert import DenseExpert  # noqa: E402
from vocoroute.n4 import baseline_safe, demo  # noqa: E402
from vocoroute.n4.adaptive_demo import comparison_page  # noqa: E402
from vocoroute.n4.budget_sweep import (  # noqa: E402
    BUDGETS,
    Policy,
    aggregate,
    evaluate_case,
    excursion_evidence,
    selected_ids,
)
from vocoroute.n4.mel_api import NATIVE_MEL, synthesize_mel  # noqa: E402
from vocoroute.n4.utility import CandidatePool  # noqa: E402


def scores(loss=0.5, excursions=0):
    return dict.fromkeys(baseline_safe.METRICS, loss) | {
        "endpoints_exact": True,
        "pcm16_out_of_range": excursions,
        "new_cap_crossings": 0,
    }


def label_rows(unsafe=False):
    records, roster = [], []
    for i in range(2):
        uid = f"fit-{i}"
        records.append(
            {
                "uid": uid,
                "speaker": f"s{i}",
                "role": "fit",
                "baseline": scores(excursions=2 if i else 0),
                "patches": [
                    dict(
                        scores(0.75, excursions=int(unsafe or i)),
                        tile=2,
                        features=[0] * 16,
                        utility=-0.25,
                    )
                ],
            }
        )
        roster.append({"uid": uid, "speaker": f"s{i}", "ids": [2]})
    return records, roster


def test_baseline_only_screen_keeps_negative_utility_and_excludes_whole_record():
    rows, roster = label_rows()
    keep, excluded, unsafe = baseline_safe.screen_labels(rows, roster)
    assert (
        keep == rows[:1]
        and excluded[0]["uid"] == rows[1]["uid"]
        and excluded[0]["removed_labels"] == 1
    )
    assert (
        not unsafe
        and baseline_safe.distributions([keep[0]["patches"][0]["utility"]])["negative"] == 1
    )
    with pytest.raises(ValueError, match="replacements"):
        baseline_safe.screen_labels(rows[::-1], roster)
    rows[0]["role"] = "select"
    with pytest.raises(ValueError, match="TRAIN source"):
        baseline_safe.screen_labels(rows, roster)


def test_retained_patch_safety_refuses_fit_and_checks_receipt_pin(monkeypatch, tmp_path):
    rows, roster = label_rows(unsafe=True)
    kept, excluded, unsafe = baseline_safe.screen_labels(rows, roster)
    assert kept[0] == rows[0] and excluded[0]["uid"] == rows[1]["uid"]
    assert len(unsafe) == 1 and unsafe[0]["uid"] == rows[0]["uid"]
    admission = {"schema": baseline_safe.SCHEMA, "fit_allowed": False}
    monkeypatch.setattr(baseline_safe, "derive", lambda *_: (admission, {}))

    def optimizer(*_):
        pytest.fail("optimizer entered with unsafe TRAIN labels")

    monkeypatch.setattr(baseline_safe, "fit_router", optimizer)
    receipt = tmp_path / "receipt.json"
    pin = baseline_safe.write_json(receipt, admission)
    with pytest.raises(ValueError, match="SHA|identity"):
        baseline_safe.fit_admitted(tmp_path, tmp_path, receipt, "0" * 64, tmp_path / "router.pt")
    with pytest.raises(ValueError, match="failed safety"):
        baseline_safe.fit_admitted(tmp_path, tmp_path, receipt, pin, tmp_path / "router.pt")
    assert not (tmp_path / "router.pt").exists()


def test_amended_receipt_is_rederived_before_adamw(monkeypatch, tmp_path):
    admission = {
        "schema": baseline_safe.SCHEMA,
        "fit_allowed": True,
        "revised_cohort_sha256": "a" * 64,
        "revised_labels_sha256": "b" * 64,
        "label_distribution": {"positive": 1, "negative": 1, "near_zero": 0},
    }
    monkeypatch.setattr(baseline_safe, "derive", lambda *_: (admission, {}))
    receipt = tmp_path / "receipt.json"
    wrong = baseline_safe.write_json(receipt, dict(admission, revised_labels_sha256="c" * 64))
    with pytest.raises(ValueError, match="independently replayed"):
        baseline_safe.fit_admitted(tmp_path, tmp_path, receipt, wrong, tmp_path / "router.pt")


def test_successful_fit_can_reload_weights_only(monkeypatch, tmp_path):
    rows, _ = label_rows()
    rows[0]["patches"].append(dict(scores(0.25), tile=3, features=[1] * 16, utility=0.25))
    labels = baseline_safe.label_document("fit", rows[:1])
    admission = {
        "schema": baseline_safe.SCHEMA,
        "fit_allowed": True,
        "revised_cohort_sha256": "a" * 64,
        "revised_labels_sha256": "b" * 64,
        "label_distribution": {"positive": 1, "negative": 1, "near_zero": 0},
    }
    monkeypatch.setattr(baseline_safe, "derive", lambda *_: (admission, labels))
    receipt, checkpoint = tmp_path / "admission.json", tmp_path / "router.pt"
    pin = baseline_safe.write_json(receipt, admission)
    result = baseline_safe.fit_admitted(tmp_path, tmp_path, receipt, pin, checkpoint)
    model, meta = baseline_safe.load_router(checkpoint, result["router_sha256"])
    assert type(meta["fit_runtime"]["torch"]) is str
    assert sum(x.numel() for x in model.parameters()) == 577 and result["steps"] == 200
    assert result["initial_scaled_mse"] > result["final_scaled_mse"]


@pytest.fixture(scope="module", autouse=True)
def compact_cpu():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


@pytest.fixture
def audio():
    window = torch.hann_window(1024)
    t = torch.arange(17 * 256, dtype=torch.float32)
    wave = (0.11 * (t * 0.03).sin() + 0.03 * (t * 0.13).cos())[None]
    base = torch.stft(wave, 1024, 256, window=window, return_complex=True)

    class Adapter:
        official = SimpleNamespace(head=SimpleNamespace(istft=SimpleNamespace(window=window)))

        def spectrum(self, mel):
            assert mel.shape[-1] == base.shape[-1]
            return base

        def synthesize(self, z):
            return torch.istft(z, 1024, 256, window=window)

    expert = DenseExpert(phase_only=False).eval()
    with torch.no_grad():
        expert.expert.head.bias.copy_(torch.tensor([0.25, 0.15]))
    return Adapter(), expert, base, wave


def test_strict_positive_ties_and_native_mel_paths(audio):
    adapter, expert, base, _ = audio
    mel = torch.zeros((1, 100, base.shape[-1]))

    def router(features):
        scores = features.new_full(features.shape[:2], -0.01)
        scores[:, 0] = 0
        scores[:, [3, 4, 5]] = 0.04
        return scores

    hooks = []
    handle = expert.expert.register_forward_hook(
        lambda _, inputs, __: hooks.append(list(inputs[0].shape))
    )
    try:
        bypass = synthesize_mel(adapter, expert, mel, mode="adaptive")
        base_wave = synthesize_mel(adapter, expert, mel)
        assert (
            not hooks
            and torch.equal(bypass.waveform, base_wave.waveform)
            and bypass.spectrum is base
        )
        fixed = synthesize_mel(adapter, expert, mel, mode="fixed", budget=4, router=router)
        adaptive = synthesize_mel(adapter, expert, mel, mode="adaptive", budget=4, router=router)
        assert fixed.patch_ids.tolist() == [[3, 4, 5, 0]] and adaptive.patch_ids.tolist() == [
            [3, 4, 5]
        ]
        assert hooks == [[4, 8, 28, 48], [3, 8, 28, 48]]
        assert torch.equal(adaptive.spectrum[:, [0, -1]], base[:, [0, -1]])
        none = synthesize_mel(
            adapter,
            expert,
            mel,
            mode="adaptive",
            budget=16,
            router=lambda x: torch.zeros(x.shape[:2]),
        )
        assert len(hooks) == 2 and torch.equal(none.waveform, base_wave.waveform)
        with pytest.raises(ValueError, match="native Vocos"):
            synthesize_mel(adapter, expert, mel, config=replace(NATIVE_MEL, hop=200))
        with pytest.raises(ValueError, match="native Vocos"):
            synthesize_mel(adapter, expert, mel[:, :80])
        with pytest.raises(ValueError, match="unsafe native output"):
            synthesize_mel(
                SimpleNamespace(spectrum=lambda _: base * 12, synthesize=adapter.synthesize),
                expert,
                mel,
            )
    finally:
        handle.remove()


def test_matched_sweeps_keep_oracle_out_of_deployable_scope(audio):
    adapter, expert, base, target = audio
    pool = tuple(range(16))
    labels = {i: float(i) * 1e-6 for i in pool}
    router = lambda x: torch.zeros(x.shape[:2])  # noqa: E731
    rows = evaluate_case(
        adapter,
        expert,
        router,
        uid="tone",
        speaker="synthetic",
        base=base,
        target=target,
        restricted=pool,
        isolated=labels,
        benchmark=True,
    )
    adaptive = [r for r in rows if r["name"] == "learned-adaptive"]
    assert {r["budget"] for r in adaptive} == set(BUDGETS) - {0}
    assert all(
        r["actual_patches"] == 0 and r["expert_inputs"] == [] and r["utility"] == 0
        for r in adaptive
    )
    oracle = [r for r in rows if r["name"] == "oracle"]
    assert all(
        r["scope"] == "restricted"
        and "warm_time_ms" not in r
        and r["actual_patches"] == r["budget"]
        for r in oracle
    )
    assert all(r["signal_safe"] for r in rows)
    assert (
        selected_ids(
            base, CandidatePool(pool, 32, {}), Policy("restricted", "energy", 0), "tone", None, {}
        ).numel()
        == 0
    )
    result = aggregate(rows, ["tone"])
    assert all(result["nondominated_by_scope"][scope] for scope in ("restricted", "unrestricted"))
    assert all(
        r["uids"] == ["tone"] and r["timed_trials"] == 3 for r in result["matched_quality_latency"]
    )
    assert all(r["zero_patch_fraction"] == 1 for r in result["adaptive_vs_fixed"])


def test_pcm16_excursion_locations_track_new_and_worse():
    adapter = SimpleNamespace(synthesize=lambda w: w)
    expert = SimpleNamespace(
        refine_selected=lambda _base, _ids: torch.tensor([[1.2, -1.1, 0.0, 0.0]])
    )
    evidence = excursion_evidence(adapter, expert, torch.tensor([[1.01, 0.0, -1.02, 0.0]]), [0])
    (trial,) = evidence["single_patch_interventions"]
    assert set(evidence["frozen_base_excursions"]) == {0, 2}
    assert (
        trial["new_positions"] == [1]
        and trial["removed_positions"] == [2]
        and trial["worsened_positions"] == [0]
    )


def test_comparison_page_uses_both_actual_inference_responses():
    page = comparison_page(demo.PAGE, [(3, "<selection>")])
    assert 'id="baseline-audio"' in page and "baseline.stats.loss-metrics.loss" in page
    assert "&lt;selection&gt;" in page and "positive scores only" in page


def test_local_parent_if_available_preserves_39_record_admission():
    parent = Path("runs/vocoroute-n4.2/manual-150694805-v1")
    seal = Path("runs/vocoroute-n3.2c3/fit-metadata/cache.json")
    if not (parent / "run-receipt.json").is_file() or not seal.is_file():
        pytest.skip("local independently verified N4.2 artifacts are unavailable")
    evidence, labels = baseline_safe.derive(parent, seal)
    assert evidence["fit_allowed"] and (
        evidence["retained_recordings"],
        evidence["retained_labels"],
    ) == (39, 1872)
    assert [x["uid"] for x in evidence["cohort"]["baseline_exclusions"]] == ["p230_044"]
    assert len(labels["records"]) == 39 and labels["role"] == "fit"
    assert json.loads((parent / "run-receipt.json").read_bytes())["outcome"]["decision"].startswith(
        "unsafe_train_labels"
    )
