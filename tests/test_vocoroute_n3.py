"""CPU-only checks for native dense expert training and the N3 cache/runner."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")
pytest.importorskip("pyloudnorm")

from vocoroute import n3_train  # noqa: E402
from vocoroute.n3_data import (  # noqa: E402
    FIT,
    LISTEN,
    SELECT,
    Allocation,
    Cache,
    CacheItem,
    digest,
    prepare_native_cache,
    producer_record,
    write_cache,
)
from vocoroute.n3_expert import (  # noqa: E402
    CAP,
    backbone_hashes,
    check_backbone,
    gradient_contributions,
    initialize_arms,
    losses,
    phase_loss,
    predict,
    verify_zero,
    weighted,
)
from vocoroute.n3_train import Config, checkpoint_rank, grade, read_state, run_matched  # noqa: E402
from vocoroute.n3_workflow import (  # noqa: E402
    admission,
    assemble,
    fit_gpu,
    listen_order,
    main,
    trained_fp32_parity,
)
from vocoroute.refinement import apply_residual, patch_count  # noqa: E402
from vocoroute.vctk_prepare import write_json  # noqa: E402
from vocoroute.vocos_adapter import VocosAdapter, load_vocos  # noqa: E402
from vocoroute.vocos_feasibility import benchmark_inputs, native_analysis  # noqa: E402
from vocoroute.vocos_headroom import oracle_timing  # noqa: E402
from vocoroute.vocos_listening import PARENT_RECEIPT, SCHEMA, load_pair  # noqa: E402

CPU = torch.device("cpu")


class SyntheticISTFT(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(1024))

    def forward(self, spectrum):
        return torch.istft(spectrum, 1024, 256, window=self.window, center=True)


class SyntheticVocos(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = torch.nn.Module()
        self.head.istft = SyntheticISTFT()
        self.register_parameter("frozen_marker", torch.nn.Parameter(torch.ones(1)))


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture()
def adapter():
    return VocosAdapter(SyntheticVocos())


def _item(uid, purpose, samples=1300, source_sha=None):
    return CacheItem(
        uid,
        "speaker-" + purpose,
        purpose,
        uid,
        f"{uid}.flac",
        source_sha or digest(uid.encode()),
        2 * samples,
    )


def _allocation(items):
    return Allocation("a" * 64, "b" * 64, {"synthetic": True}, tuple(items))


def _example(adapter, item):
    t = torch.arange(item.samples, dtype=torch.float32)
    tone = 0.09 * torch.sin((0.1 + 0.01 * len(item.uid)) * t) + 0.04 * torch.sin(0.229 * t + 0.2)
    raw = native_analysis(tone[None], adapter)[0].clone()
    f = torch.arange(511)[:, None]
    frames = torch.arange(item.frames)[None]
    raw[1:-1] *= torch.polar(
        torch.full((511, item.frames), 0.88), 0.21 * torch.sin(f / 26 + frames / 3) + 0.3
    )
    raw[[0, -1]] += 0.01j
    return item.uid, raw.numpy(), tone.numpy()


@pytest.fixture()
def cache(tmp_path, adapter):
    plan = _allocation(
        [
            _item("fit-a", FIT),
            _item("fit-bb", FIT, 1601),
            _item("fit-ccc", FIT),
            _item("selection", SELECT),
            _item("listen", LISTEN),
        ]
    )
    root = tmp_path / "train-dev"
    pin = write_cache(
        root,
        plan,
        "train-dev",
        (_example(adapter, row) for row in plan.for_scope("train-dev").values()),
        producer=producer_record(adapter),
    )
    return Cache(root, pin, plan, "train-dev"), plan


def _equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            _equal(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for left, right in zip(a, b, strict=True):
            _equal(left, right)
    else:
        assert a == b


def test_exact_zero_and_frozen_mode_membership(adapter, cache):
    examples, _ = cache
    spectrum, _ = examples.load("fit-a")
    arms = initialize_arms(2, CPU)
    _equal(arms["B"].state_dict(), arms["C"].state_dict())
    verify_zero(adapter, spectrum, arms)
    capture = backbone_hashes(adapter)
    adapter.official.train = _reject_true(adapter.official.train)
    torch.nn.Sequential(adapter).train()
    opts = [torch.optim.AdamW(arm.parameters()) for arm in arms.values()]
    assert not {id(p) for p in adapter.parameters()} & {
        id(p) for opt in opts for group in opt.param_groups for p in group["params"]
    }
    check_backbone(adapter, capture, opts)
    with pytest.raises(ValueError, match="optimizer"):
        check_backbone(adapter, capture, [torch.optim.AdamW(adapter.parameters())])
    with torch.no_grad():
        adapter.official.head.istft.window[0] = 1.0
    with pytest.raises(ValueError, match="buffers changed"):
        check_backbone(adapter, capture)


def _reject_true(function):
    def wrapped(mode=True):
        assert mode is False
        return function(mode)

    return wrapped


def test_phase_only_and_joint_bounds_and_raw_endpoints(adapter, cache):
    examples, _ = cache
    spectrum, _ = examples.load("fit-a")
    models = initialize_arms(9, CPU)
    for model in models.values():
        with torch.no_grad():
            model.expert.head.bias[:] = torch.tensor((50.0, -50.0))
        prediction = predict(adapter, spectrum, model)
        assert prediction.residual[:, 0].abs().max() <= 0.35
        assert prediction.residual[:, 1].abs().max() <= torch.pi / 4
        assert torch.equal(prediction.spectrum[:, [0, -1]], spectrum[:, [0, -1]])
    phase = predict(adapter, spectrum, models["B"])
    assert phase.residual[:, 0].count_nonzero() == 0
    torch.testing.assert_close(phase.spectrum.abs(), spectrum.abs())
    assert predict(adapter, spectrum, models["C"]).residual[:, 0].count_nonzero() > 0


def test_near_silence_and_undefined_predicted_phase(adapter, cache):
    examples, _ = cache
    spectrum, target = examples.load("fit-a")
    zero = torch.zeros_like(spectrum)
    assert phase_loss(zero, spectrum, 2) == pytest.approx(1.0)
    assert phase_loss(spectrum, zero, 2).item() == 0
    p = torch.exp(1j * torch.linspace(-3.2, 3.2, 6)).expand(1, 513, -1)
    assert abs(phase_loss(-p, p, 2).item()) < 1e-6
    model = initialize_arms(9, CPU)["C"]
    terms = losses(adapter, predict(adapter, spectrum * 1e-6, model), target * 1e-6)
    weighted(terms).backward()
    assert all(torch.isfinite(t).all() for t in terms.values())
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_output_head_gradients_and_contribution_instrumentation(adapter, cache):
    examples, _ = cache
    spectrum, target = examples.load("fit-a")
    for arm, model in initialize_arms(9, CPU).items():
        terms = losses(adapter, predict(adapter, spectrum, model), target)
        report = gradient_contributions(terms, model.parameters())
        weighted(terms).backward()
        vec = torch.cat([p.grad.flatten() for p in model.parameters()]).double()
        assert report["combined_gradient_norm"] == pytest.approx(float(vec.norm()), rel=2e-6)
        assert len(report["cosines"]) == 10
        assert model.expert.head.weight.grad[1].count_nonzero() > 0
        assert bool(model.expert.head.weight.grad[0].count_nonzero()) == (arm == "C")


def test_cache_exact_scope_and_integrity(cache):
    examples, plan = cache
    assert [r.uid for r in examples.items.values() if r.purpose == FIT] == [
        "fit-a",
        "fit-bb",
        "fit-ccc",
    ]
    with pytest.raises(ValueError, match="inventory"):
        Cache(examples.root, examples.pin, plan, "listening")
    with pytest.raises(ValueError, match="identity"):
        Cache(examples.root, "0" * 64, plan, "train-dev")
    train_only = Cache(examples.root, examples.pin, plan, "train-dev", fit_only=True)
    with pytest.raises(ValueError, match="TRAIN-only"):
        train_only.load("selection")
    extra = examples.root / "unapproved.npy"
    extra.write_bytes(b"extra")
    with pytest.raises(ValueError, match="extra"):
        Cache(examples.root, examples.pin, plan, "train-dev")
    extra.unlink()
    target = examples.root / "fit-a.spectrum.npy"
    raw = target.read_bytes()
    target.write_bytes(raw[:-1] + bytes([raw[-1] ^ 2]))
    with pytest.raises(ValueError, match="byte identity"):
        examples.load("fit-a")
    target.unlink()
    with pytest.raises(ValueError, match="missing"):
        Cache(examples.root, examples.pin, plan, "train-dev")


def test_cache_resealed_wrong_dtype_fails(cache):
    examples, plan = cache
    path = examples.root / "fit-a.reference.npy"
    shape = (examples.items["fit-a"].samples,)
    np.save(path, np.zeros(shape, dtype=np.int32))
    raw = path.read_bytes()
    document = json.loads((examples.root / "cache.json").read_bytes())
    entry = document["records"]["fit-a"]["payloads"]["reference"]
    entry.update(sha256=digest(raw), bytes=len(raw))
    pin = write_json(examples.root / "cache.json", document)
    with pytest.raises(ValueError, match="shape, dtype"):
        Cache(examples.root, pin, plan, "train-dev")


def test_recorded_timing_requires_both_independent_pins(tmp_path):
    protocol_path = tmp_path / "protocol.json"
    receipt_path = tmp_path / "listening-receipt.json"
    protocol = {"schema": SCHEMA, "parent_receipt_sha256": PARENT_RECEIPT}
    protocol_pin = write_json(protocol_path, protocol)
    receipt = {"schema": SCHEMA, "protocol_sha256": protocol_pin}
    receipt_pin = write_json(receipt_path, receipt)
    assert oracle_timing(tmp_path, (receipt_pin, protocol_pin)) == receipt
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        oracle_timing(tmp_path, (receipt_pin, "0" * 64))
    write_json(receipt_path, {**receipt, "resealed": True})
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        oracle_timing(tmp_path, (receipt_pin, protocol_pin))
    new_protocol = write_json(protocol_path, {**protocol, "parent_receipt_sha256": "0" * 64})
    new_receipt = write_json(receipt_path, {**receipt, "protocol_sha256": new_protocol})
    with pytest.raises(ValueError, match="differs from the pinned release"):
        oracle_timing(tmp_path, (new_receipt, new_protocol))


def test_benchmark_refuses_unapproved_release_and_wrong_typed_payload(tmp_path):
    native = tmp_path / "native" / "item"
    native.mkdir(parents=True)
    write_json(tmp_path / "verification.json", {"status": "partial_alignment_gate"})
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        benchmark_inputs("vocos", native.parent)
    stats = {"samples": 256}
    row = {
        "uid": "item",
        "native_output_stats": {"reference": stats, "vocos": stats},
        "vocos_hop_tail": 1,
        "native_payload_sha256": {},
    }
    receipt = {"native_payload_sha256": {}}
    meta = {"role": "dev", "native_samples": 514, "output_samples": 257}
    meta["output"] = "native/item/reference_24k.npy"
    parity = {
        "output_samples": 256,
        "input_samples": 257,
        "max_waveform_difference": 0,
        "max_spectrum_difference": 0,
    }

    def save(label, values):
        path = native / f"{label}.npy"
        np.save(path, values, allow_pickle=False)
        pin = digest(path.read_bytes())
        receipt["native_payload_sha256"][f"native/item/{label}.npy"] = pin
        row["native_payload_sha256"][label] = pin
        return pin

    save("reference", np.zeros(256, dtype=np.float32))
    save("vocos", np.zeros(256, dtype=np.float32))
    meta["output_sha256"] = save("reference_24k", np.zeros(257, dtype=np.float32))
    assert load_pair(tmp_path, receipt, row, (meta, parity))["reference_24k"].shape == (257,)
    np.save(native / "vocos.npy", np.ones(256, dtype=np.float32), allow_pickle=False)
    with pytest.raises(ValueError, match="parent payload hash mismatch"):
        load_pair(tmp_path, receipt, row, (meta, parity))
    save("vocos", np.zeros(256, dtype=np.int32))
    with pytest.raises(ValueError, match="shape, dtype or values"):
        load_pair(tmp_path, receipt, row, (meta, parity))


def test_future_cache_path_on_generated_flac(tmp_path):
    files = os.environ.get("VOCOROUTE_VOCOS_MODEL")
    if not files:
        pytest.skip("requires verified local Vocos model")
    adapter = VocosAdapter(load_vocos(Path(files)))
    native = tmp_path / "native"
    native.mkdir()
    path = native / "listen.flac"
    t = np.arange(2602, dtype=np.float32)
    sf.write(path, 0.03 * np.sin(t * 0.07), 48_000, subtype="PCM_16")
    item = _item("listen", LISTEN, samples=1301, source_sha=digest(path.read_bytes()))
    plan = _allocation([item])
    output = tmp_path / "cache"
    pin = prepare_native_cache(
        plan,
        "listening",
        native,
        output,
        adapter,
        producer=producer_record(adapter),
    )
    example = Cache(output, pin, plan, "listening").load("listen")
    assert example.spectrum.shape == (1, 513, 6)
    assert example.target.shape == (1, 1280)
    assert example.spectrum.dtype == torch.complex64
    assert example.spectrum[:, [0, -1]].imag.count_nonzero() > 0


@pytest.fixture()
def fitted(tmp_path, adapter, cache):
    examples, _ = cache
    cfg = Config(epochs=2, updates=4)
    state = run_matched(examples, adapter, cfg, tmp_path / "fresh")
    return state, cfg


def test_small_synthetic_fit_and_deterministic_exposure(adapter, cache, fitted):
    state, cfg = fitted
    examples, _ = cache
    spectrum, target = examples.load("fit-a")
    assert state["reason"] == "complete"
    assert state["progress"] == {"epoch": 2, "cursor": 0, "updates": 4, "micros": 6}
    assert [row["epoch"] for row in state["history"]] == [0, 1, 2]
    assert [row["uid"] for row in state["events"]] == [
        uid for epoch in (0, 1) for uid in n3_train.training_order(examples, cfg.seed, epoch)
    ]
    assert set(n3_train.calibration_order(examples, cfg.seed)) <= {"fit-a", "fit-bb", "fit-ccc"}
    models = initialize_arms(cfg.seed, CPU)
    for arm, model in models.items():
        before = float(
            weighted(losses(adapter, predict(adapter, spectrum, model), target)).detach()
        )
        model.load_state_dict(state["models"][arm])
        after = float(weighted(losses(adapter, predict(adapter, spectrum, model), target)).detach())
        assert model.expert.head.weight.count_nonzero() > 0
        assert after < before
        print(f"arm {arm}, synthetic fixed-example loss {before:.9f} -> {after:.9f}")
    check_backbone(adapter, state["identity"]["backbone"])


def test_pending_resume_matches_uninterrupted(tmp_path, adapter, cache, fitted):
    baseline, cfg = fitted
    examples, _ = cache
    root = tmp_path / "resume"
    pause = run_matched(examples, adapter, cfg, root, pause=1)
    assert pause["reason"] == "paused"
    assert pause["progress"]["updates"] == 0
    assert pause["progress"]["cursor"] == 1
    assert all(pause["pending"][arm] for arm in ("B", "C"))
    for arm in ("B", "C"):
        assert pause["optimizers"][arm]["state"] == {}
    pin = json.loads((root / "run.json").read_text())["checkpoint_payload_sha256"]
    with pytest.raises(ValueError, match="checkpoint integrity mismatch"):
        run_matched(examples, adapter, cfg, root, resume_pin="0" * 64)
    actual = run_matched(examples, adapter, cfg, root, resume_pin=pin)
    for field in ("progress", "models", "optimizers", "pending", "history", "events", "rng"):
        _equal(actual[field], baseline[field])
    with pytest.raises(ValueError, match="mismatch"):
        run_matched(examples, adapter, Config(epochs=1), root)


def test_accumulation_matches_manual_average_and_odd_tail(tmp_path, adapter, cache):
    examples, _ = cache
    conf = Config(epochs=1, updates=2)
    state = run_matched(examples, adapter, conf, tmp_path / "expected")
    models = initialize_arms(conf.seed, CPU)
    assert state["progress"]["micros"] == 3 and state["progress"]["updates"] == 2
    order = n3_train.training_order(examples, conf.seed, 0)
    for arm, model in models.items():
        optimizer = torch.optim.AdamW(model.parameters(), **n3_train.OPTIMIZER)
        for group in (order[:2], order[2:]):
            total = 0
            for uid in group:
                spectrum, target = examples.load(uid)
                total = total + weighted(losses(adapter, predict(adapter, spectrum, model), target))
            (total / len(group)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        for name, expected in model.state_dict().items():
            torch.testing.assert_close(expected, state["models"][arm][name], atol=1e-9, rtol=1e-6)


def test_an_arm_step_failure_preserves_last_paired_state(tmp_path, monkeypatch, adapter, cache):
    examples, _ = cache
    directory = tmp_path / "failure"
    config = Config(epochs=1, updates=2)
    pause = run_matched(examples, adapter, config, directory, pause=1)
    original = torch.optim.AdamW.step
    calls = []

    def step(self, *args, **kwargs):
        calls.append(self)
        if len(calls) == 2:
            raise RuntimeError("synthetic arm C failure")
        return original(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch.optim.AdamW, "step", step)
        with pytest.raises(RuntimeError, match="arm C"):
            run_matched(examples, adapter, config, directory)
    durable = read_state(directory / n3_train.CHECKPOINT)
    for field in ("progress", "events", "models", "optimizers", "pending"):
        _equal(durable[field], pause[field])
    assert len(list(directory.glob("failure-*.json"))) == 1
    resumed = run_matched(examples, adapter, config, directory)
    assert resumed["progress"]["micros"] == 3
    assert [e["uid"] for e in resumed["events"]] == n3_train.training_order(
        examples, config.seed, 0
    )


def test_incomplete_dev_never_selected(tmp_path, monkeypatch, adapter, cache):
    examples, _ = cache
    evaluate = n3_train._dev

    def interrupted(*args, include_base):
        return evaluate(*args, include_base=True) if include_base else None

    config = Config(epochs=1, updates=2)
    with monkeypatch.context() as patch:
        patch.setattr(n3_train, "_dev", interrupted)
        result = run_matched(examples, adapter, config, tmp_path / "incomplete")
        assert result["reason"] == "wall_budget_incomplete_dev"
        assert result["progress"]["epoch"] == 0
        assert result["best"] == {} and len(result["history"]) == 1
    result = run_matched(examples, adapter, config, tmp_path / "incomplete")
    assert result["progress"]["epoch"] == 1 and result["progress"]["updates"] == 2


def _metric(speaker, scale):
    return {
        "speaker": speaker,
        "length_ok": True,
        "endpoints_ok": True,
        "nonfinite": 0,
        "pcm16_out_of_range": 0,
        "new_cap_crossings": 0,
        **dict.fromkeys((*n3_train.PRIMARY, *n3_train.SECONDARY), scale),
    }


def test_eligibility_earliest_tie_and_signal_guard():
    anchor = {str(i): _metric(str(i), 1.0) for i in range(10)}
    improved = {str(i): _metric(str(i), 0.92) for i in range(10)}
    good = grade(anchor, improved)
    assert good["eligible"] and good["J"] == pytest.approx(0.92)
    assert checkpoint_rank(0, good) is None and checkpoint_rank(1, good) < checkpoint_rank(2, good)
    improved["0"]["pcm16_out_of_range"] = 1
    assert not grade(anchor, improved)["eligible"]
    improved["0"] = _metric("0", 1.06)
    assert not grade(anchor, improved)["gates"]["speaker_regression"]
    with pytest.raises(ValueError, match="incomplete"):
        grade(anchor, {k: v for k, v in improved.items() if k != "9"})


def test_two_completed_degraded_epochs_stop_both(tmp_path, monkeypatch, adapter, cache):
    examples, _ = cache

    def synthetic_dev(*args, include_base):
        scale = 1.0 if include_base else 1.06
        rows = {str(i): _metric(str(i), scale) for i in range(10)}
        return {"B": rows, "C": rows, **({"A": rows} if include_base else {})}

    monkeypatch.setattr(n3_train, "_dev", synthetic_dev)
    result = run_matched(examples, adapter, Config(), tmp_path / "degraded")
    assert result["reason"] == "dev_regression"
    assert result["progress"]["epoch"] == 2
    assert result["progress"]["updates"] == 4
    assert not result["best"]


def test_dense_all_tile_forward_and_gradients_with_trained_weights(adapter, fitted):
    state, config = fitted
    adapter.double()
    item = _item("parity", FIT, 4609)
    # Use a longer grid to exercise a partial time tile and its neighbor.
    training_adapter = VocosAdapter(SyntheticVocos())
    uid, spectrum_array, _ = _example(training_adapter, item)
    assert uid == "parity"
    spectrum = torch.from_numpy(spectrum_array).to(torch.complex128)[None].requires_grad_()
    for arm, model in initialize_arms(config.seed, CPU).items():
        model.load_state_dict(state["models"][arm])
        model.double()
        ids = torch.arange(patch_count(spectrum.shape[-1]))[None]
        dense = model.dense(spectrum)
        tiled = model.refine_selected(spectrum, ids)
        torch.testing.assert_close(tiled, dense, atol=2e-12, rtol=2e-12)
        leaves = (spectrum, *model.parameters())

        def objective(s):
            return adapter.synthesize(s).square().sum()

        first = torch.autograd.grad(objective(dense), leaves)
        other = torch.autograd.grad(objective(tiled), leaves)
        for expected, actual in zip(first, other, strict=True):
            torch.testing.assert_close(actual, expected, atol=2e-11, rtol=2e-9)
        worst_gradient = max((a - b).abs().max().item() for a, b in zip(first, other, strict=True))
        print(
            f"arm {arm}, dense/tile spectrum max {(dense - tiled).abs().max().item():.3g}, "
            f"gradient max {worst_gradient:.3g}"
        )


def test_gpu_admission_math_and_listening_balance():
    profile = {
        "matched_update_seconds": 0.25,
        "dev_triplet_seconds": 0.10,
        "checkpoint_io_seconds": 0.02,
        "cache_read_seconds": 0.01,
        "peak_allocated": 2 * 1024**3,
        "peak_reserved": 3 * 1024**3,
    }
    assert admission(profile, elapsed=60, config=Config(), dev=100, fit=500)["admitted"]
    assert not admission(profile, elapsed=1100, config=Config(), dev=100, fit=500)["admitted"]
    profile["peak_reserved"] = 9 * 1024**3
    assert not admission(profile, elapsed=0, config=Config(), dev=100, fit=500)["admitted"]
    order = listen_order([str(i) for i in range(10)], seed=10)
    assert order == listen_order(reversed([str(i) for i in range(10)]), seed=10)
    for position in range(3):
        assert sorted(sum(arm == trial[position] for _, trial in order) for arm in "ABC") == [
            3,
            3,
            4,
        ]


@pytest.fixture()
def approval_files(tmp_path, adapter, cache):
    examples, _ = cache
    config = Config()
    source = {"commit": "1" * 40, "code_sha256": "2" * 64}
    calibration = n3_train.calibrate_train(examples, adapter, code=source)
    receipt_path = tmp_path / "calibration.json"
    receipt_sha = write_json(receipt_path, calibration)
    fit_source = {
        "commit": "3" * 40,
        "code_sha256": digest(n3_train.canonical_json(n3_train.code_hashes())),
    }
    document = {
        "schema": n3_train.AUTHORIZATION_SCHEMA,
        "calibration_receipt_sha256": receipt_sha,
        "calibration_examples": calibration["fit_only"],
        "cache": calibration["cache"],
        "frozen_backbone": calibration["frozen_backbone"],
        "weights": n3_train.WEIGHTS.copy(),
        "training": n3_train.training_spec(config),
        "fit_source": fit_source,
        "protocol_sha256": n3_train.protocol_sha256(),
    }
    target = tmp_path / "authorization.json"
    pin = write_json(target, document)
    return target, pin, receipt_path, document


def test_gpu_cli_requires_approval_before_any_runtime(monkeypatch, capsys):
    monkeypatch.setattr(
        "sys.argv",
        [
            "n3_workflow",
            "fit-gpu",
            "manifest",
            "allocation",
            "model",
            "output",
            "--commit",
            "1" * 40,
            "--code-sha256",
            "2" * 64,
            "--cache",
            "cache",
            "--cache-sha256",
            "3" * 64,
            "--job-started-monotonic",
            "0",
        ],
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "--authorization-sha256" in capsys.readouterr().err


def test_tampered_approval_refused_before_profile(tmp_path, monkeypatch, approval_files):
    path, pin, receipt, _ = approval_files
    path.write_bytes(path.read_bytes() + b" ")
    monkeypatch.setattr("vocoroute.n3_workflow.gpu_profile", lambda *a: pytest.fail("GPU profiled"))
    args = SimpleNamespace(
        authorization=path,
        authorization_sha256=pin,
        calibration_receipt=receipt,
        output=tmp_path / "run",
        cache=tmp_path / "unused",
        job_started_monotonic=n3_train.time.monotonic(),
        resume_payload_sha256=None,
        prior_elapsed_seconds=None,
    )
    with pytest.raises(ValueError, match="artifact byte identity mismatch"):
        fit_gpu(args, n3_train.time.monotonic())


@pytest.mark.parametrize(
    "field", ["training", "weights", "calibration_examples", "cache", "protocol_sha256"]
)
def test_approval_rejects_resealed_mismatches(cache, adapter, approval_files, field):
    examples, _ = cache
    path, pin, receipt, document = approval_files
    commit = document["fit_source"]["commit"]
    frozen = backbone_hashes(adapter)
    good = n3_train.FitApproval.load(path, pin, receipt)
    assert good.verify(examples, frozen, Config(), commit)["weights"] == n3_train.WEIGHTS
    assert document["fit_source"]["commit"] != json.loads(receipt.read_bytes())["code"]["commit"]
    wrong = {
        "training": n3_train.training_spec(Config(updates=999)),
        "weights": {**n3_train.WEIGHTS, "time": 0.25},
        "calibration_examples": list(reversed(document["calibration_examples"])),
        "cache": {**document["cache"], "sha256": "0" * 64},
        "protocol_sha256": "0" * 64,
    }
    pin = write_json(path, {**document, field: wrong[field]})
    with pytest.raises(ValueError, match="differs from the active configuration"):
        n3_train.FitApproval.load(path, pin, receipt).verify(examples, frozen, Config(), commit)


def test_approval_rejects_tampered_calibration_receipt(approval_files):
    path, pin, receipt, _ = approval_files
    receipt.write_bytes(receipt.read_bytes() + b" ")
    with pytest.raises(ValueError, match="artifact byte identity mismatch"):
        n3_train.FitApproval.load(path, pin, receipt)


def test_cap_aware_fit_requires_current_protocol_calibration(cache, adapter, approval_files):
    examples, _ = cache
    path, _, receipt, authorization = approval_files
    historical = "8afed0c518133b4edbadda0a93a5992731376563ef54702e8f72263f935606e3"
    assert n3_train.protocol_sha256() != historical
    calibration = json.loads(receipt.read_bytes())
    pin = write_json(receipt, {**calibration, "protocol_sha256": historical})
    approval_pin = write_json(path, {**authorization, "calibration_receipt_sha256": pin})
    approval = n3_train.FitApproval.load(path, approval_pin, receipt)
    commit = authorization["fit_source"]["commit"]
    with pytest.raises(ValueError, match="calibration receipt differs"):
        approval.verify(examples, backbone_hashes(adapter), Config(), commit)


def test_fit_entry_rejects_approved_file_with_wrong_active_weights(
    tmp_path, adapter, cache, approval_files, monkeypatch
):
    examples, _ = cache
    path, _, receipt, document = approval_files
    examples.producer = {**examples.producer, "mode": "record"}
    calibration = json.loads(receipt.read_bytes())
    calibration["cache"] = n3_train.cache_binding(examples)
    receipt_pin = write_json(receipt, calibration)
    pin = write_json(
        path,
        {
            **document,
            "cache": calibration["cache"],
            "calibration_receipt_sha256": receipt_pin,
            "weights": {**n3_train.WEIGHTS, "residual": 0.02},
        },
    )
    args = SimpleNamespace(
        authorization=path,
        authorization_sha256=pin,
        calibration_receipt=receipt,
        output=tmp_path / "fit",
        cache=examples.root,
        cache_sha256=examples.pin,
        job_started_monotonic=n3_train.time.monotonic(),
        resume_payload_sha256=None,
        prior_elapsed_seconds=None,
        commit=document["fit_source"]["commit"],
        code_sha256=document["fit_source"]["code_sha256"],
        manifest=None,
        allocation=None,
        model=None,
    )
    monkeypatch.setattr("vocoroute.n3_workflow.verify_allocation", lambda *a: None)
    monkeypatch.setattr("vocoroute.n3_workflow.Cache", lambda *a, **k: examples)
    monkeypatch.setattr("vocoroute.n3_workflow.load_vocos", lambda *a: adapter.official)
    monkeypatch.setattr(
        "vocoroute.n3_workflow.training_runtime", lambda *a: pytest.fail("CUDA started")
    )
    with pytest.raises(ValueError, match="differs from the active configuration"):
        fit_gpu(args, n3_train.time.monotonic())


def test_cache_verification_respects_shared_deadline(cache):
    examples, plan = cache
    now = [4.0]
    deadline = n3_train.Deadline(0, 65, 60, lambda: now[0])
    reads = []

    def before_read():
        deadline.require("cache payload verification")
        reads.append(now[0])
        now[0] += 2

    with pytest.raises(n3_train.BudgetExhausted, match="cache payload"):
        Cache(examples.root, examples.pin, plan, "train-dev", before_read=before_read)
    assert reads == [4.0]


def test_deadline_counts_initialization_and_denies_dev(tmp_path, adapter, cache, monkeypatch):
    examples, _ = cache
    now = [100.0]
    initialize = n3_train.initialize_arms

    def slow_init(*args):
        now[0] += 41
        return initialize(*args)

    monkeypatch.setattr(n3_train, "initialize_arms", slow_init)
    monkeypatch.setattr(n3_train, "_dev", lambda *a, **k: pytest.fail("DEV started"))
    deadline = n3_train.Deadline(80, 120, 60, lambda: now[0])
    with pytest.raises(n3_train.BudgetExhausted, match="checkpoint initialization"):
        run_matched(examples, adapter, Config(), tmp_path / "late", deadline=deadline)
    assert deadline.elapsed() == 61
    assert not (tmp_path / "late" / n3_train.CHECKPOINT).exists()


def test_budget_stop_keeps_last_paired_bytes(tmp_path, adapter, cache, monkeypatch):
    examples, _ = cache
    output = tmp_path / "deadline"
    now = [0.0]
    deadline = n3_train.Deadline(0, 120, 60, lambda: now[0])
    timing = dict.fromkeys(
        (
            "matched_update_seconds",
            "dev_triplet_seconds",
            "checkpoint_io_seconds",
            "cache_read_seconds",
        ),
        1.0,
    )
    saves = []
    save = n3_train.save_state
    step = torch.optim.AdamW.step
    steps = []

    def snapshot(path, state):
        pin = save(path, state)
        saves.append((pin, path.read_bytes()))
        return pin

    def slow_second_arm(self, *args, **kwargs):
        result = step(self, *args, **kwargs)
        steps.append(result)
        if len(steps) == 2:
            now[0] = 61.0
        return result

    monkeypatch.setattr(n3_train, "save_state", snapshot)
    monkeypatch.setattr(torch.optim.AdamW, "step", slow_second_arm)
    state = run_matched(examples, adapter, Config(), output, deadline=deadline, timing=timing)
    assert state["reason"] == "wall_budget" and len(steps) == 2
    assert state["progress"]["updates"] == state["progress"]["micros"] == 0
    assert (output / n3_train.CHECKPOINT).read_bytes() == saves[-1][1]
    receipt = json.loads((output / "run.json").read_bytes())
    assert receipt["checkpoint_payload_sha256"] == saves[-1][0]
    assert receipt["arm_exposure"]["B"] == receipt["arm_exposure"]["C"]


def test_deterministic_common_epoch_uses_matched_dev_only():
    def row(epoch, b, c, *, eligible="B", safe=True):
        return {
            "epoch": epoch,
            "summary": {
                arm: {"J": score, "eligible": arm == eligible, "gates": {"safety": safe}}
                for arm, score in zip("BC", (b, c), strict=True)
            },
        }

    weights = {str(epoch): {"B": {}, "C": {}} for epoch in range(1, 6)}
    del weights["5"]["C"]
    epochs = [
        row(1, 0.75, 0.99),
        row(2, 0.80, 0.82),
        row(3, 0.82, 0.80),
        row(4, 0.5, 0.5, safe=False),
        row(5, 0.5, 0.5),
    ]
    assert n3_train.listening_epoch(epochs, weights)["epoch"] == 2
    assert n3_train.listening_epoch(epochs[::-1], weights)["epoch"] == 2
    assert n3_train.listening_epoch([row(1, 0.5, 0.5, eligible=None)], weights) is None


def test_trained_fp32_parity_and_actual_dispatch(adapter, fitted):
    state, config = fitted
    frames = n3_train.PARITY_FRAMES
    _, array, _ = _example(adapter, _item("parity", FIT, (frames - 1) * 256))
    spectrum = torch.from_numpy(array)[None]
    arms = initialize_arms(config.seed, CPU)
    for arm, model in arms.items():
        model.load_state_dict(state["models"][arm])
    results = trained_fp32_parity(adapter, arms, spectrum)
    for arm, result in results.items():
        assert result["dispatch_batches"] == [3, 1, patch_count(frames)]
        print(f"FP32 CPU {arm} {result}")


@pytest.mark.parametrize("frames", [n3_train.PARITY_FRAMES, n3_train.MAX_FRAMES])
def test_cap_active_optimizer_update_and_sparse_or_dense_shape(adapter, frames):
    samples = (frames - 1) * 256
    _, raw, signal = _example(adapter, _item("near-cap", FIT, samples))
    spectrum = torch.from_numpy(raw)[None]
    spectrum[:, 150] = torch.polar(torch.full((frames,), 99.7), torch.arange(frames) * 0.13)
    target = torch.from_numpy(signal)[None]
    models = initialize_arms(20260907, CPU)
    frozen = backbone_hashes(adapter)
    verify_zero(adapter, spectrum, models)
    for arm, model in models.items():
        with torch.no_grad():
            # Exercise an actively limited gain while others remain trainable.
            model.expert.head.bias.copy_(torch.tensor([0.5, 0.2]))
        optimizer = torch.optim.AdamW(model.parameters(), **n3_train.OPTIMIZER)
        predicted = predict(adapter, spectrum, model)
        assert predicted.spectrum.shape == (1, 513, frames)
        assert predicted.wave.shape == (1, samples)
        if arm == "C":
            assert (apply_residual(spectrum, predicted.residual).abs() > CAP).any()
        else:
            assert predicted.residual[:, 0].count_nonzero() == 0
        assert not (predicted.spectrum.abs() > CAP).any()
        value = weighted(losses(adapter, predicted, target))
        assert value.isfinite()
        value.backward()
        assert all(p.grad.isfinite().all() for p in model.parameters())
        before = model.expert.head.weight.detach().clone()
        optimizer.step()
        assert not torch.equal(before, model.expert.head.weight)
        check_backbone(adapter, frozen, [optimizer])

    if frames == n3_train.PARITY_FRAMES:
        reports = trained_fp32_parity(adapter, models, spectrum)
        for result in reports.values():
            assert result["dispatch_batches"] == [3, 1, patch_count(frames)]
        print(f"cap-active trained FP32 parity {reports}")


def test_cap_boundary_cache_resume_matches_uninterrupted(tmp_path, adapter):
    plan = _allocation([_item("cap-a", FIT), _item("cap-bb", FIT), _item("cap-dev", SELECT)])
    records = []
    for item in plan.items:
        uid, raw, target = _example(adapter, item)
        raw[150] = 100.0 + 0j
        records.append((uid, raw, target))
    root = tmp_path / "cap-cache"
    pin = write_cache(root, plan, "train-dev", records, producer=producer_record(adapter))
    cache = Cache(root, pin, plan, "train-dev")
    cfg = Config(epochs=2, updates=2)
    complete = run_matched(cache, adapter, cfg, tmp_path / "full")
    resume_dir = tmp_path / "resume"
    paused = run_matched(cache, adapter, cfg, resume_dir, pause=1)
    assert paused["progress"]["updates"] == 0 and all(paused["pending"].values())
    resume_pin = json.loads((resume_dir / "run.json").read_text())["checkpoint_payload_sha256"]
    resumed = run_matched(cache, adapter, cfg, resume_dir, resume_pin=resume_pin)
    assert resumed["reason"] == "complete" and resumed["progress"]["updates"] == 2
    for key in ("progress", "models", "optimizers", "pending", "history", "events", "rng"):
        _equal(resumed[key], complete[key])


def test_synthetic_listening_pack_is_blinded_and_hash_verified(tmp_path, adapter):
    samples = 8192
    items = [_item(f"listen-{i}", LISTEN, samples) for i in range(10)]
    plan = _allocation(items)
    t = torch.arange(samples, dtype=torch.float32)
    wave = 0.08 * torch.sin(0.12 * t) * (0.55 + 0.45 * torch.sin(0.011 * t))
    spectrum = native_analysis(wave[None], adapter)[0].numpy()
    root = tmp_path / "cache"
    pin = write_cache(
        root,
        plan,
        "listening",
        ((item.uid, spectrum, wave.numpy()) for item in items),
        producer=producer_record(adapter),
    )
    cache = Cache(root, pin, plan, "listening")
    weights = {a: model.state_dict() for a, model in initialize_arms(1, CPU).items()}
    # This synthetic receipt exercises the assembly contract without asserting
    # that any real or generated expert has cleared the numerical gate.
    state = {
        "identity": {
            "backbone": backbone_hashes(adapter),
            "cache_identity": {**cache.identity, "scope": "train-dev"},
            "config": {"seed": 1},
        },
        "history": [
            {
                "epoch": 1,
                "updates": 2,
                "summary": {
                    a: {"eligible": a == "B", "J": 0.97, "gates": {"safety": True}} for a in weights
                },
            }
        ],
        "epoch_weights": {"1": weights},
        "best": {"B": {"rank": (0.97, 1)}},
    }
    checkpoint = tmp_path / "paired.bin"
    pin = n3_train.save_state(checkpoint, state)
    output = tmp_path / "listening"
    result = assemble(cache, adapter, checkpoint, pin, output, listeners=1, seed=4)
    assert result["status"] == "ready_for_listening"
    assert result["preliminary_only"] and result["eligible_arms"] == ["B"]
    assert result["epoch"] == 1 and result["individual_best_epochs"] == {"B": 1, "C": None}
    clips = output / "clips"
    assert len(list(clips.rglob("*.wav"))) == 30
    assert (clips / "ratings.csv").is_file()
    assert not list(clips.rglob("*.json"))
    key = json.loads((output / "private-condition-key.json").read_bytes())["clips"]
    for name, row in key.items():
        assert digest((clips / name).read_bytes()) == row["sha256"]
        assert row["samples"] == 7527 and row["rate"] == 22050
