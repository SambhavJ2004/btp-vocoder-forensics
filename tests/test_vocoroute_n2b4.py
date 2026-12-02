import hashlib
import json
import time
import zipfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")

from test_vocoroute_n2k import args, put_json, same, state  # noqa: E402
from test_vocoroute_n2k import corpus as corpus  # noqa: E402

from experiments import vocoroute_kaggle as kaggle  # noqa: E402
from experiments.kaggle_harness import SNAPSHOT_ROOT_IN_ZIP, Snapshot, _tree_sha256  # noqa: E402
from scripts.vocoroute_n2b4_listening import LABELS, panel_order  # noqa: E402
from vocoroute import fine_tune, train_base, training_checkpoint  # noqa: E402
from vocoroute.fine_tune_losses import (  # noqa: E402
    AuxiliaryWeights,
    objective,
    raw_consistency_residual,
    raw_magnitude_loss,
    spectral_consistency,
)
from vocoroute.pilot_diagnostics import PilotDiagnostics, protocol_digest  # noqa: E402
from vocoroute.spectral import SpectralFrontend  # noqa: E402
from vocoroute.training_config import TrainingConfig  # noqa: E402
from vocoroute.training_data import TrainingAudio, load_manifest  # noqa: E402
from vocoroute.training_device import training_runtime  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(count)


def test_projection_gradient_and_exact_length():
    frontend = SpectralFrontend()
    length = 2597
    target = (0.1 * torch.sin(torch.arange(length) * 0.17))[None]
    reference = frontend.analyze(target)
    consistent = frontend.analyze(frontend.synthesize(reference, length))
    assert raw_consistency_residual(reference, consistent).item() < 1e-6
    assert raw_magnitude_loss(reference, reference)[0].item() == 0.0

    perturbation = torch.zeros_like(reference)
    perturbation[:, 100, 3] = 1 + 2j
    raw = (reference + perturbation).requires_grad_(True)
    waveform = frontend.synthesize(raw, length)
    projected = frontend.analyze(waveform)
    assert waveform.shape == target.shape and torch.count_nonzero(projected[:, (0, -1)].imag) == 0
    loss = spectral_consistency(raw, projected, reference)
    derivative, projection_derivative = torch.autograd.grad(loss, (raw, projected))
    assert loss.item() > 1e-5 and torch.isfinite(derivative).all()
    assert torch.linalg.vector_norm(derivative) > 0
    assert torch.isfinite(projection_derivative).all()
    assert torch.linalg.vector_norm(projection_derivative) > 0 and projected.grad_fn is not None

    zero = torch.zeros_like(reference)
    assert spectral_consistency(zero, zero, reference).item() == 0
    assert raw_magnitude_loss(zero, reference)[0].item() > 0


@pytest.mark.parametrize("amplitude", [0, 1e-8, 0.1])
def test_auxiliary_gradients_and_quiet_signal(amplitude):
    model = train_base.BaseTrainingModel(TrainingConfig())
    samples = amplitude * torch.sin(torch.arange(1025) * 0.14)
    _, total, extra = objective(model, samples, AuxiliaryWeights(1, 1))
    assert torch.isfinite(total)
    for key in ("raw_magnitude", "spectral_consistency"):
        derivatives = torch.autograd.grad(
            extra[key], tuple(model.backbone.parameters()), retain_graph=True
        )
        assert all(torch.isfinite(gradient).all() for gradient in derivatives)
        assert any(torch.count_nonzero(gradient) > 0 for gradient in derivatives)
    total.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.backbone.parameters())


def test_disabled_objectives_use_the_same_optimizer_path():
    config = TrainingConfig()
    device = torch.device("cpu")
    samples = torch.sin(torch.arange(1501) * 0.24) * 0.1
    legacy, optim_legacy, _ = train_base._training_parts(config, device)
    control, optim_control, _ = train_base._training_parts(config, device)
    expected = train_base._train_example(legacy, optim_legacy, samples, "unit")
    control_terms, total, aux = objective(control, samples, AuxiliaryWeights())
    assert control_terms.total is total and aux == {}
    measured = train_base._train_example(
        control, optim_control, samples, "unit",
        objective=lambda m, w: objective(m, w, AuxiliaryWeights()),
    )
    assert expected == measured
    same(legacy.backbone.state_dict(), control.backbone.state_dict())
    same(optim_legacy.state_dict(), optim_control.state_dict())


def _doc(arm, panel, **weights):
    return {
        "arm": arm, "anchor": {"epoch": 19}, "panel_utterance_ids": panel, "panel_epochs": [],
        "auxiliary_weights": weights,
    }


def test_arm_starts_order_dev_selection_resume_and_identity(corpus, tmp_path, monkeypatch):
    root, path, config = corpus
    manifest = load_manifest(path, config.manifest_sha256)
    audio = TrainingAudio(manifest, root)
    panel = [r.utterance_id for r in manifest.examples("dev")]
    anchor = training_checkpoint.initialize_backbone(902)
    monkeypatch.setattr(fine_tune, "load_anchor", lambda path: anchor)
    documents = [
        _doc("A", panel), _doc("B", panel, magnitude=0.1), _doc("C", panel, consistency=0.1),
        _doc("D", panel, magnitude=0.1, consistency=0.1),
    ]
    specs = [fine_tune.FineTune(doc, tmp_path, time.monotonic() + 120) for doc in documents]
    for spec in specs:
        model, optimizer, _ = train_base._training_parts(config, torch.device("cpu"))
        spec.initialize(model.backbone)
        assert not optimizer.state
        same(model.backbone.state_dict(), anchor.state_dict())
    assert specs[0].train_objective is None
    fit_order, dev_order = [], []
    original_training = train_base._train_example
    original_eval = fine_tune.FineTuneDiagnostics.evaluate

    def training(model, optimizer, waveform, uid, **kwargs):
        fit_order.append(uid)
        assert torch.is_grad_enabled()
        return original_training(model, optimizer, waveform, uid, **kwargs)

    def dev(self, model, row, waveform):
        dev_order.append(row.utterance_id)
        assert not torch.is_grad_enabled()
        measured = original_eval(self, model, row, waveform)
        historical = PilotDiagnostics.evaluate(self, model, row, waveform)
        assert all(measured["metrics"][k] == v for k, v in historical["metrics"].items())
        # Deliberately tie the two completed epochs in the selection criterion.
        measured["metrics"]["weighted_objective"] = 1.0
        return measured

    monkeypatch.setattr(train_base, "_train_example", training)
    monkeypatch.setattr(fine_tune.FineTuneDiagnostics, "evaluate", dev)

    def run(name, which=3, *, resume=None, limit=None):
        dest = tmp_path / name
        with training_runtime("cpu") as device:
            report = train_base._run_budgeted(
                config, manifest, audio, dest, device,
                fine_tune=specs[which], resume=resume, attempt_updates=limit,
            )
        return dest, report

    path_full, full = run("full")
    assert full["best_epoch"] == 1 and full["updates"] == 6
    order = [r.utterance_id for e in (1, 2)
             for r in manifest.examples("train", seed=config.seed, epoch=e)]
    assert fit_order == order
    assert dev_order == panel * 2
    fit_order.clear()
    dev_order.clear()
    path_first, first = run("first", limit=2)
    last = first["latest_resume"]
    resume = (path_first / last["directory"], last["receipt_sha256"])
    with pytest.raises(ValueError, match="resume config, manifest, code or runtime"):
        run("bad-arm", which=1, resume=resume)
    path_final, final = run("final", resume=resume)
    assert fit_order == order and dev_order == panel * 2
    same(state(path_full, full), state(path_final, final))
    assert final["best_epoch"] == full["best_epoch"]
    assert final["run"]["pilot_protocol_sha256"] == protocol_digest(documents[3])

    fit_order.clear()
    path_a, a = run("control", which=0)
    assert fit_order == order
    assert len(json.loads((path_a / "anchor-metrics.json").read_bytes())
               ["metrics"]["dev_utterances"]) == len(panel)
    assert a["anchor_metrics_sha256"]


def test_protocol_rejects_changed_weight_before_attachment_reads(
    corpus, tmp_path, monkeypatch, capsys
):
    root, _, config = corpus
    frozen = _doc("B", [], magnitude=0.05)
    path = put_json(tmp_path / "bad.json", _doc("B", [], magnitude=0.10))
    monkeypatch.setattr(fine_tune, "fine_tune_config", lambda: config)
    monkeypatch.setattr(fine_tune, "fine_tune_protocol", lambda manifest, arm: frozen)
    argv = args(
        corpus, tmp_path / "unused", "--fine-tune-protocol", str(path),
        "--fine-tune-anchor", str(root),
    )
    with pytest.raises(SystemExit) as exc:
        train_base.main(argv)
    assert exc.value.code == 2 and "protocol or configuration" in capsys.readouterr().err


def test_private_record_staging_mounts_and_protocol_tampering(corpus, tmp_path, monkeypatch):
    from test_vocoroute_n2k import spec_document

    _, manifest_path, config = corpus
    manifest = load_manifest(manifest_path, config.manifest_sha256)
    monkeypatch.setattr(fine_tune, "pilot_protocol", lambda *args: {
        "panel_utterance_ids": [], "accelerator": {},
    })
    doc = fine_tune.fine_tune_protocol(manifest, "D")
    spec = spec_document()
    from vocoroute.pilot_diagnostics import PILOT_DATA_REF, PILOT_METADATA

    spec["data"].update(
        ref=PILOT_DATA_REF, version=1, receipt_sha256=PILOT_METADATA["dataset-receipt.json"]
    )
    spec["fine_tune"] = {
        "protocol": doc, "sha256": protocol_digest(doc),
        "anchor": {"ref": fine_tune.ANCHOR_DATASET, "version": 1, "mount": "anchor",
                   "receipt_sha256": fine_tune.ANCHOR_RECEIPT},
    }
    def snapshot(path, *, mode, sha):
        assert mode == "record" and sha == "1234567"
        files = dict.fromkeys((
            "src/experiments/vocoroute_kaggle.py", "src/vocoroute/training_resume.py",
            "src/vocoroute/pilot_diagnostics.py", "src/vocoroute/fine_tune.py",
            "src/vocoroute/fine_tune_losses.py",
        ), b"")
        record = Snapshot(mode, sha + "0" * 33, _tree_sha256(files), len(files), 0, "test")
        path.mkdir()
        with zipfile.ZipFile(path / record.archive, "w") as archive:
            for name, payload in files.items():
                archive.writestr(f"{SNAPSHOT_ROOT_IN_ZIP}/{name}", payload)
        put_json(path / "btpvf_snapshot.json", record.as_record())
        return record

    monkeypatch.setattr(kaggle, "stage_snapshot", snapshot)
    staged = tmp_path / "stage"
    plan = kaggle.stage_vocoroute_plan(
        "1234567", put_json(tmp_path / "spec.json", spec),
        put_json(tmp_path / "config.json", fine_tune.fine_tune_config().document()), staged,
    )
    metadata = json.loads((staged / "kernel/kernel-metadata.json").read_bytes())
    assert metadata["is_private"] == "true" and metadata["enable_internet"] == "false"
    assert metadata["machine_shape"] == "NvidiaTeslaT4"
    assert metadata["dataset_sources"] == [
        spec["code"]["ref"], PILOT_DATA_REF, fine_tune.ANCHOR_DATASET,
    ]
    driver = staged / "kernel/train.py"
    compile(driver.read_bytes(), str(driver), "exec")
    inputs = tmp_path / "input"
    (inputs / spec["data"]["mount"]).mkdir(parents=True)
    (staged / "code").rename(inputs / spec["code"]["mount"])
    anchor = inputs / "anchor"
    anchor.mkdir()
    for filename in ("checkpoint.json", "base.pt"):
        (anchor / filename).touch()
    kaggle._verify_pilot_mounts(spec, inputs, plan)
    (anchor / "training.pt").touch()
    with pytest.raises(ValueError, match="only the inference bundle"):
        kaggle._verify_pilot_mounts(spec, inputs, plan)
    doc["auxiliary_weights"]["magnitude"] *= 2
    with pytest.raises(ValueError, match="invalid N2B.4"):
        kaggle._validate_spec(spec)


def test_checkpoint_crlf_opt_in_must_match_the_complete_source_hash(corpus, tmp_path):
    _, path, config = corpus
    manifest = load_manifest(path, config.manifest_sha256)
    run = training_checkpoint.run_provenance(config, manifest)
    path = Path(training_checkpoint.__file__).with_name("model.py")
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if path.read_bytes() != data:
        pytest.skip("only the LF-to-CRLF archive case applies here")
    run["source_sha256"]["vocoroute/model.py"] = hashlib.sha256(
        data.replace(b"\n", b"\r\n")
    ).hexdigest()
    model = training_checkpoint.initialize_backbone(config.seed)
    out = tmp_path / "bundle"
    history = [{"epoch": i, "train_total": 1.0, "dev_total": 1.0} for i in (1, 2)]
    pin = training_checkpoint.save_base_checkpoint(out, config, run, history, 1, model.state_dict())
    with pytest.raises(ValueError, match="source differs"):
        training_checkpoint.load_base_checkpoint(out, config, receipt_sha256=pin)
    recovered, _ = training_checkpoint.load_base_checkpoint(
        out, config, receipt_sha256=pin, allow_crlf_archive=True
    )
    same(model.state_dict(), recovered.state_dict())


def test_listening_positions_are_balanced_and_use_each_speaker():
    rows = [SimpleNamespace(speaker_id=f"speaker{i}", utterance_id=f"{i}-{j}")
            for i in range(4) for j in range(3)]
    ordered = panel_order(rows, 20260907)
    assert ordered == panel_order(rows[::-1], 20260907)
    assert len({row.speaker_id for row, _ in ordered[:4]}) == 4
    expected = dict.fromkeys(LABELS, 2)
    for j in range(6):
        assert Counter(options[j] for _, options in ordered) == expected
        assert len({options[j] for _, options in ordered[:4]}) == 4
