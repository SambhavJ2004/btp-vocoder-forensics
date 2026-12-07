"""CPU equivalence checks for the N3 differentiable native reanalysis."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")
pytest.importorskip("pyloudnorm")

from vocoroute import n3_expert  # noqa: E402
from vocoroute.n3_expert import (  # noqa: E402
    Prediction,
    _differentiable_native_analysis,
    initialize_arms,
    losses,
    predict,
    weighted,
)
from vocoroute.vocos_adapter import FFT, HOP  # noqa: E402
from vocoroute.vocos_feasibility import native_analysis  # noqa: E402

# Declared before evaluation. The forward transform must be bit-exact on CPU.
# The backward bounds allow different summation order at reflected samples.
DTYPES = (
    pytest.param(torch.float32, 2e-6, 2e-5, id="fp32"),
    pytest.param(torch.float64, 5e-13, 5e-11, id="fp64"),
)
CASES = (
    ("silence", 513),
    ("near-silence", 768),
    ("left-impulse", 513),
    ("right-impulse", 769),
    ("sinusoid", 1024),
    ("random", 1025),
    ("sinusoid", 307 * 256),
    ("random", 1295 * 256 + 113),
)


@pytest.fixture(scope="module", autouse=True)
def deterministic_cpu():
    prior = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(prior, warn_only=warn)
    torch.set_num_threads(threads)


def adapter(dtype):
    window = torch.hann_window(FFT, periodic=True, dtype=dtype)
    return SimpleNamespace(
        official=SimpleNamespace(head=SimpleNamespace(istft=SimpleNamespace(window=window))),
        synthesize=lambda spectrum: torch.istft(spectrum, FFT, HOP, window=window, center=True),
    )


def signal(kind, samples, dtype):
    time = torch.arange(samples, dtype=dtype)
    if kind == "sinusoid":
        return 0.07 * (time * 0.047).sin() + 0.03 * (time * 0.11 + 0.2).cos()
    if kind == "random":
        return 0.03 * torch.randn(samples, dtype=dtype, generator=torch.Generator().manual_seed(71))
    if kind == "near-silence":
        return 1e-10 * (time * 0.08).sin()
    result = torch.zeros_like(time)
    if kind == "left-impulse":
        result[0] = 0.1
    if kind == "right-impulse":
        result[-1] = 0.1
    return result


def errors(expected, actual):
    delta = (actual - expected).abs().double()
    baseline = expected.abs().double()
    norm = torch.linalg.vector_norm(baseline).item()
    distance = torch.linalg.vector_norm(delta).item()
    return delta.max().item(), distance / norm if norm else (0.0 if distance == 0 else float("inf"))


def compare_gradient(label, expected, actual, atol, rtol):
    absolute, relative = errors(expected, actual)
    print(f"N3_EQ {label} absolute_max={absolute:.12g} relative_l2={relative:.12g}")
    assert expected.isfinite().all() and actual.isfinite().all()
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    assert relative <= rtol


@pytest.mark.parametrize("dtype,atol,rtol", DTYPES)
@pytest.mark.parametrize("kind,samples", CASES)
def test_full_size_reanalysis_waveform_vjp(dtype, atol, rtol, kind, samples):
    frontend = adapter(dtype)
    wave = signal(kind, samples, dtype)[None]
    expected = native_analysis(wave, frontend)
    actual = _differentiable_native_analysis(wave, frontend)
    assert actual.shape == (1, 513, 1 + samples // 256)
    assert actual.dtype == (torch.complex64 if dtype == torch.float32 else torch.complex128)
    assert torch.equal(actual, expected)
    assert torch.equal(actual[..., 0], expected[..., 0])
    assert torch.equal(actual[..., -1], expected[..., -1])
    absolute, relative = errors(expected, actual)
    print(
        f"N3_EQ spectrum {dtype} {kind} {samples} "
        f"absolute_max={absolute:.12g} relative_l2={relative:.12g}"
    )

    residual = wave.new_zeros((1, 2, expected.shape[-1], 511))
    target = 0.85 * wave.roll(1, dims=-1)
    prediction = Prediction(expected, wave, residual)
    with torch.no_grad():
        with patch.object(n3_expert, "_differentiable_native_analysis", native_analysis):
            old_terms = losses(frontend, prediction, target)
        new_terms = losses(frontend, prediction, target)
    for name, value in old_terms.items():
        assert value.isfinite() and torch.equal(value, new_terms[name])
    assert torch.equal(weighted(old_terms), weighted(new_terms))

    # Use independently sampled real/imaginary cotangents so both parts and edge
    # frames contribute even for silence. Release each backward graph in turn.
    generator = torch.Generator().manual_seed(831)
    cotangent = torch.randn(expected.shape, dtype=expected.dtype, generator=generator)

    def vjp(analyze):
        leaf = wave.detach().clone().requires_grad_()
        stft = analyze(leaf, frontend)
        return torch.autograd.grad(stft, leaf, grad_outputs=cotangent)[0]

    compare_gradient(
        f"waveform {dtype} {kind} {samples}",
        vjp(native_analysis),
        vjp(_differentiable_native_analysis),
        atol,
        rtol,
    )


def test_explicit_reflection_values_and_stft_arguments():
    wave = torch.arange(514).reshape(1, -1).float().requires_grad_()
    original = torch.stft
    with patch.object(torch, "stft", wraps=original) as call:
        _differentiable_native_analysis(wave, adapter(wave.dtype))
    arguments, options = call.call_args
    (padded, fft, hop) = arguments
    expected = torch.cat((torch.arange(512, 0, -1), wave[0], torch.arange(512, 0, -1)))[None]
    assert torch.equal(padded, expected)
    assert (fft, hop) == (1024, 256)
    assert options["center"] is False
    assert options["normalized"] is False and options["onesided"] is True
    assert options["return_complex"] is True
    assert torch.equal(options["window"], torch.hann_window(1024, periodic=True))
    assert padded.requires_grad
    # Also cover the unbatched input and arbitrary batch rows.
    assert torch.equal(
        _differentiable_native_analysis(wave[0], adapter(wave.dtype)),
        native_analysis(wave[0], adapter(wave.dtype)),
    )
    batch = torch.cat((wave, -wave), dim=0)
    assert torch.equal(
        _differentiable_native_analysis(batch, adapter(wave.dtype)),
        native_analysis(batch, adapter(wave.dtype)),
    )


@pytest.mark.parametrize("shape", [(0,), (1, 512), (1, 1, 513)])
def test_reanalysis_rejects_unsupported_inputs(shape):
    with pytest.raises(ValueError, match="longer than 512"):
        _differentiable_native_analysis(torch.zeros(shape), adapter(torch.float32))


@pytest.mark.parametrize("dtype,atol,rtol", DTYPES)
@pytest.mark.parametrize("arm", ["B", "C"])
def test_losses_and_expert_parameter_gradients(dtype, atol, rtol, arm):
    frontend = adapter(dtype)
    length = 9 * HOP
    target = signal("sinusoid", length, dtype)[None]
    source = target * 0.85 + signal("random", length, dtype)[None] * 0.1
    base = native_analysis(source, frontend)
    model = initialize_arms(20260907, torch.device("cpu"))[arm].to(dtype=dtype)
    # Test a nonzero head so the residual term and upstream parameter gradients
    # are exercised alongside the four spectral terms.
    with torch.no_grad():
        model.expert.head.weight.fill_(0.003)
        model.expert.head.bias.copy_(model.expert.head.bias.new_tensor([0.02, -0.03]))
    params = tuple(model.parameters())

    def outputs():
        prediction = predict(frontend, base, model)
        parts = losses(frontend, prediction, target)
        parts["weighted"] = weighted(parts)
        gradients = {
            name: torch.cat(
                [g.reshape(-1) for g in torch.autograd.grad(value, params, retain_graph=True)]
            )
            for name, value in parts.items()
        }
        return {key: value.detach() for key, value in parts.items()}, gradients

    with patch.object(n3_expert, "_differentiable_native_analysis", native_analysis):
        expected, old = outputs()
    actual, new = outputs()
    assert expected.keys() == {"sc", "log_magnitude", "time", "frequency", "residual", "weighted"}
    assert new["weighted"].count_nonzero().item() > 0
    for name in expected:
        assert torch.equal(expected[name], actual[name])
        print(f"N3_EQ loss {dtype} {arm} {name} absolute_max=0 relative_l2=0")
        compare_gradient(f"expert {dtype} {arm} {name}", old[name], new[name], atol, rtol)


def test_fp64_directional_finite_difference():
    dtype = torch.float64
    frontend = adapter(dtype)
    wave = signal("random", 513, dtype).requires_grad_()
    generator = torch.Generator().manual_seed(881)
    direction = torch.randn(wave.shape, dtype=dtype, generator=generator)
    edge = torch.zeros_like(direction)
    edge[0], edge[-1], edge[1], edge[-2] = 1.0, -0.7, 0.3, -0.9

    def objective(x):
        z = _differentiable_native_analysis(x, frontend)
        return (z.real.square() + 0.31 * z.real * z.imag + 0.73 * z.imag.square()).mean()

    grad = torch.autograd.grad(objective(wave), wave)[0]
    step = 1e-6
    for label, vector in (("random", direction), ("edge", edge)):
        vector = vector / torch.linalg.vector_norm(vector)
        with torch.no_grad():
            numeric = (objective(wave + step * vector) - objective(wave - step * vector)) / (
                2 * step
            )
        compare_gradient(f"finite_difference fp64 {label}", numeric, grad @ vector, 3e-9, 3e-7)
