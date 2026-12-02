import json
import time
import zipfile
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")

from test_vocoroute_n2k import corpus as corpus  # noqa: E402
from test_vocoroute_n2k import digest, put_json, same, spec_document, state  # noqa: E402

from experiments import vocoroute_kaggle as kaggle  # noqa: E402
from experiments.kaggle_harness import SNAPSHOT_ROOT_IN_ZIP, Snapshot, _tree_sha256  # noqa: E402
from scripts.vocoroute_n2b5_listening import panel_order  # noqa: E402
from vocoroute import expanded, fine_tune, train_base  # noqa: E402
from vocoroute.pilot_diagnostics import protocol_digest  # noqa: E402
from vocoroute.training_checkpoint import initialize_backbone  # noqa: E402
from vocoroute.training_data import TrainingAudio, load_manifest  # noqa: E402
from vocoroute.training_device import training_runtime  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(count)


def test_expanded_objective_exactly_matches_arm_d(monkeypatch):
    monkeypatch.setattr(fine_tune, "pilot_protocol", lambda *args: {
        "panel_utterance_ids": list(expanded.PILOT_PANEL), "accelerator": {},
    })
    original = fine_tune.fine_tune_protocol(None, "D")
    config = expanded.expanded_config()
    assert config == replace(
        fine_tune.fine_tune_config(), manifest_sha256=expanded.MANIFEST,
        epochs=4, max_updates=48000, wall_time_seconds=expanded.ADMISSION_SECONDS,
    )
    assert config.loss.phase_enabled
    assert config.loss.phase_time == config.loss.phase_frequency == 0.05
    expected = fine_tune.FineTune(original, None, 0).train_objective
    candidate = expanded.ExpandedFineTune({
        "auxiliary_weights": {"magnitude": 0.069207, "consistency": 0.007811},
    }, None, 0).train_objective
    assert expected.func is candidate.func and expected.keywords == candidate.keywords
    samples = 0.1 * torch.sin(torch.arange(1001) * 0.13)
    a = train_base.BaseTrainingModel(fine_tune.fine_tune_config())
    b = train_base.BaseTrainingModel(config)
    common_a, total_a, extra_a = expected(a, samples)
    common_b, total_b, extra_b = candidate(b, samples)
    assert torch.equal(common_a.total, common_b.total)
    assert torch.equal(total_a, total_b)
    assert all(torch.equal(extra_a[k], extra_b[k]) for k in extra_a)
    total_a.backward()
    total_b.backward()
    assert all(torch.equal(x.grad, y.grad)
               for x, y in zip(a.parameters(), b.parameters(), strict=True))


def test_expanded_project_checks_bytes_and_excludes_unapproved_audio(corpus, tmp_path, monkeypatch):
    release, manifest_file, config = corpus
    source = tmp_path / "saved"
    source.mkdir()
    release.rename(source / "expanded")
    (source / "freeze.json").write_bytes(b"frozen receipt")
    metadata = {
        manifest_file.name: config.manifest_sha256, "freeze.json": digest(b"frozen receipt"),
    }
    path = source / "expanded" / manifest_file.name
    manifest = load_manifest(path, config.manifest_sha256)
    names = {r.prepared_path for role in ("train", "dev") for r in manifest.examples(role)}
    size = sum((source / "expanded" / name).stat().st_size for name in names | {path.name})
    size += (source / "freeze.json").stat().st_size
    monkeypatch.setattr(expanded, "METADATA", metadata)
    monkeypatch.setattr(expanded, "ATTACHMENT_BYTES", size)
    monkeypatch.setattr(expanded, "ATTACHMENT_FILES", len(names) + 2)
    forbidden = source / "expanded/example-5.wav"
    forbidden.write_bytes(b"eval placeholder")
    out = tmp_path / "projection"
    receipt = expanded.project_expanded_attachment(source, out)
    assert receipt["bytes"] == size and not (out / forbidden.name).exists()
    expanded.validate_expanded_attachment(out, manifest)
    (out / forbidden.name).write_bytes(b"extra")
    with pytest.raises(ValueError, match="exact train/dev projection"):
        expanded.validate_expanded_attachment(out, manifest)
    (out / forbidden.name).unlink()
    (out / min(names)).write_bytes(b"wrong bytes")
    with pytest.raises(ValueError, match="byte count"):
        expanded.validate_expanded_attachment(out, manifest)
    (source / "expanded" / min(names)).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        expanded.project_expanded_attachment(source, tmp_path / "refused")


def test_panel_freezes_legacy_ids_covers_10_dev_speakers_and_balances_positions():
    rows = [SimpleNamespace(utterance_id=uid, speaker_id=uid.split("_")[0])
            for uid in expanded.PILOT_PANEL]
    rows.extend(SimpleNamespace(utterance_id=f"speaker{i}_{j}", speaker_id=f"speaker{i}")
                for i in range(6) for j in range(5))
    selection = expanded.listening_panel(rows, 20260907)
    assert expanded.listening_panel(rows[::-1], 20260907) == selection
    full, primary = selection
    assert full[:12] == list(expanded.PILOT_PANEL)
    assert len(full) == 30 and len(primary) == 10
    assert len({uid.split("_")[0] for uid in primary}) == 10
    order = list(panel_order(primary, full, 20260907))
    assert {uid for uid, _ in order[:10]} == set(primary)
    for positions, count in ((order[:10], 2), (order, 6)):
        for slot in range(5):
            assert Counter(labels[slot] for _, labels in positions) == {
                condition: count for condition in expanded.LISTENING_CONDITIONS
            }


def test_expanded_full_dev_anchor_budget_and_synthetic_resume(corpus, tmp_path, monkeypatch):
    root, path, config = corpus
    manifest = load_manifest(path, config.manifest_sha256)
    audio = TrainingAudio(manifest, root)
    panel = [r.utterance_id for r in manifest.examples("dev")]
    document = {
        "schema": expanded.SCHEMA, "arm": "D", "anchor": {"epoch": 10},
        "panel_utterance_ids": panel, "panel_epochs": [1, 2],
        "auxiliary_weights": {"magnitude": 0.069207, "consistency": 0.007811},
    }
    anchor = initialize_backbone(902)
    monkeypatch.setattr(expanded, "load_expanded_anchor", lambda path: anchor)
    original_eval = expanded.ExpandedDiagnostics.evaluate

    def tied_dev(self, model, row, waveform):
        result = original_eval(self, model, row, waveform)
        result["metrics"]["weighted_objective"] = 0.5
        return result

    monkeypatch.setattr(expanded.ExpandedDiagnostics, "evaluate", tied_dev)

    def run(name, resume=None, limit=None, period=120, document=document):
        path = tmp_path / name
        spec = expanded.ExpandedFineTune(document, tmp_path, time.monotonic() + period)
        with training_runtime("cpu") as device:
            report = train_base._run_budgeted(
                config, manifest, audio, path, device, fine_tune=spec,
                resume=resume, attempt_updates=limit,
            )
        return path, report

    full_root, full = run("full")
    _, first = run("first", limit=2)
    last = first["latest_resume"]
    resume = (tmp_path / "first" / last["directory"], last["receipt_sha256"])
    with pytest.raises(ValueError, match="resume config, manifest, code or runtime"):
        run("bad-resume", resume=resume, document={**document, "panel_epochs": []})
    resumed_root, resumed = run("resumed", resume=resume)
    assert full["status"] == resumed["status"] == "completed"
    assert full["best_epoch"] == resumed["best_epoch"] == 1
    same(state(full_root, full), state(resumed_root, resumed))
    anchor_metrics = json.loads((full_root / "anchor-metrics.json").read_bytes())
    assert [r["utterance_id"] for r in anchor_metrics["metrics"]["dev_utterances"]] == panel
    assert (full_root / "listening/initialization-key.json").exists()
    assert (full_root / "listening/epoch-02-key.json").exists()
    assert not (resumed_root / "anchor-metrics.json").exists()
    with pytest.raises(TimeoutError, match="complete DEV anchor"):
        run("anchor-timeout", period=-1)
    blocked = json.loads((tmp_path / "anchor-timeout/run.json").read_bytes())
    assert blocked["status"] == "failed" and blocked["updates"] == 0


def test_record_staging_requires_expanded_source_and_dataset(tmp_path, monkeypatch):
    spec = spec_document()
    config = expanded.expanded_config()
    spec["data"].update(ref=expanded.DATA_REF, version=1,
                        receipt_sha256=expanded.METADATA["dataset-receipt.json"])
    protocol = {"schema": expanded.SCHEMA, "arm": "D", "training_config_sha256": config.sha256}
    spec["fine_tune"] = {
        "protocol": protocol, "sha256": protocol_digest(protocol),
        "anchor": {"ref": expanded.ANCHOR_REF, "version": 1, "mount": "anchor",
                   "receipt_sha256": expanded.ANCHOR_RECEIPT},
    }
    bad = {**spec, "data": {**spec["data"], "version": 2}}
    with pytest.raises(ValueError, match="frozen expanded attachment"):
        kaggle._validate_spec(bad)
    bad = {**spec, "fine_tune": {**spec["fine_tune"], "anchor": {
        **spec["fine_tune"]["anchor"], "receipt_sha256": fine_tune.ANCHOR_RECEIPT,
    }}}
    with pytest.raises(ValueError, match="pinned Arm D anchor mount"):
        kaggle._validate_spec(bad)

    files = {
        f"src/{name}": b"" for name in (
            "experiments/vocoroute_kaggle.py", "vocoroute/training_resume.py",
            "vocoroute/pilot_diagnostics.py", "vocoroute/fine_tune.py",
            "vocoroute/fine_tune_losses.py",
        )
    }

    def snapshot(path, *, mode, sha):
        path.mkdir()
        record = Snapshot(mode, sha + "0" * 33, _tree_sha256(files), len(files), 0, "test")
        with zipfile.ZipFile(path / record.archive, "w") as archive:
            for name, content in files.items():
                archive.writestr(f"{SNAPSHOT_ROOT_IN_ZIP}/{name}", content)
        return record

    monkeypatch.setattr(kaggle, "stage_snapshot", snapshot)
    spec_path = put_json(tmp_path / "spec.json", spec)
    config_path = put_json(tmp_path / "config.json", config.document())
    with pytest.raises(ValueError, match="does not contain N2B.5 expanded"):
        kaggle.stage_vocoroute_plan("1234567", spec_path, config_path, tmp_path / "old")
    files["src/vocoroute/expanded.py"] = b""
    stage = tmp_path / "record"
    kaggle.stage_vocoroute_plan("1234567", spec_path, config_path, stage)
    metadata = json.loads((stage / "kernel/kernel-metadata.json").read_bytes())
    assert metadata["is_private"] == "true" and metadata["enable_internet"] == "false"
    assert metadata["machine_shape"] == "NvidiaTeslaT4"
    assert metadata["dataset_sources"] == [
        spec["code"]["ref"], expanded.DATA_REF, expanded.ANCHOR_REF,
    ]


def test_runner_refuses_expanded_manifest_without_fine_tune(tmp_path, capsys):
    path = put_json(tmp_path / "config.json", expanded.expanded_config().document())
    with pytest.raises(SystemExit, match="2"):
        train_base.main(["--train", "--config", str(path), "--out-dir", str(tmp_path / "run")])
    assert "expanded training requires the frozen fine-tuning protocol" in capsys.readouterr().err
