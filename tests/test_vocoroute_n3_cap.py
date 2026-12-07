"""Checks for the N3 gain constraint on the native Vocos grid."""

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")

from vocoroute.n3_expert import CAP, DenseExpert  # noqa: E402
from vocoroute.refinement import LOG_GAIN_LIMIT, PHASE_LIMIT, apply_residual  # noqa: E402
from vocoroute.vocos_adapter import MAGNITUDE_CAP  # noqa: E402

LIMIT = (MAGNITUDE_CAP, CAP)


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_positive_gain_reproduces_old_crossings_and_n3_prevents_them():
    spectrum = torch.full((1, 513, 3), 99.0 + 0j)
    spectrum[:, [0, -1]] = complex(40, -5)
    expert = DenseExpert(False)
    with torch.no_grad():
        expert.expert.head.bias.copy_(torch.tensor([0.5, 0.3]))
    proposal = expert.dense_residual(spectrum)
    old = apply_residual(spectrum, proposal)
    assert int((old.abs() > CAP).sum()) == 511 * 3
    corrected = expert.dense(spectrum)
    assert not (corrected.abs() > CAP).any()
    torch.testing.assert_close(corrected[:, 1:-1].abs(), torch.full((1, 511, 3), 100.0))
    assert torch.equal(corrected[:, [0, -1]], spectrum[:, [0, -1]])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_zero_negative_positive_and_inherited_magnitude(dtype):
    tiny = torch.finfo(dtype).tiny / 4
    original = [3.0, 95.0, 99.0, 100.0, 100.0, CAP, CAP + 0.02, 0.0, tiny]
    requested = [LOG_GAIN_LIMIT, -LOG_GAIN_LIMIT, 0.05, 0.35, -0.1, 0.0, 0.0, 0.35, 0.35]
    log_gain = torch.tensor(requested, dtype=dtype).requires_grad_()
    base = torch.tensor(original, dtype=dtype).requires_grad_()
    # Each tested value is one interior frequency bin.
    padded = torch.nn.functional.pad(base, (1, 512 - base.numel()))
    spectrum = torch.complex(padded, torch.zeros_like(padded))[None, :, None]
    pad = torch.nn.functional.pad(log_gain, (0, 511 - log_gain.numel()))
    residual = torch.stack((pad, torch.zeros_like(pad)))[None, :, None, :]
    out = apply_residual(spectrum, residual, magnitude_cap=LIMIT)[0, 1 : 1 + base.numel(), 0]
    expected = [
        3.0 * math.exp(0.35),
        95.0 * math.exp(-0.35),
        100,
        100,
        100 * math.exp(-0.1),
        CAP,
        CAP + 0.02,
        0,
        tiny * math.exp(0.35),
    ]
    torch.testing.assert_close(
        out.abs(), torch.tensor(expected, dtype=dtype), atol=0, rtol=4 * torch.finfo(dtype).eps
    )
    assert torch.equal(out[5:7], spectrum[0, 6:8, 0])
    assert out[-1] != 0
    grads = torch.autograd.grad(out.real.sum(), (base, log_gain))
    assert all(g.isfinite().all() for g in grads)
    assert torch.equal(grads[1][2:4], torch.zeros(2, dtype=dtype))
    assert grads[1][0] > 0 and grads[1][4] > 0


def test_fp32_rotation_near_ceiling_and_exact_zero_identity():
    theta = torch.linspace(-math.pi, math.pi, 513)[:, None].repeat(1, 17)
    near_edge = torch.polar(torch.full_like(theta, CAP), theta)[None]
    phase = torch.linspace(-PHASE_LIMIT, PHASE_LIMIT, 17).expand(511, 17).T
    residual = torch.stack((torch.zeros_like(phase), phase))[None]
    mutable = near_edge.abs() <= CAP
    legacy_crossing = (apply_residual(near_edge, residual).abs() > CAP) & mutable
    assert legacy_crossing.any()
    actual = apply_residual(near_edge, residual, magnitude_cap=LIMIT)
    assert not ((actual.abs() > CAP) & mutable).any()
    assert torch.equal(actual[:, [0, -1]], near_edge[:, [0, -1]])
    assert torch.equal(
        apply_residual(near_edge, torch.zeros_like(residual), magnitude_cap=LIMIT), near_edge
    )
    # Genuine nominal-cap phasors preserve magnitude to native FP32 tolerance.
    nominal = torch.polar(torch.full_like(theta, MAGNITUDE_CAP), theta)[None]
    turned = apply_residual(nominal, residual, magnitude_cap=LIMIT)
    assert not (turned.abs() > CAP).any()
    torch.testing.assert_close(turned.abs(), nominal.abs(), atol=CAP - MAGNITUDE_CAP, rtol=0)


def test_active_inactive_and_negative_gain_gradcheck_away_from_kinks():
    def calculate(magnitude, gain, phase):
        pad = torch.nn.functional.pad(magnitude, (1, 512 - magnitude.numel()))
        spectrum = torch.polar(pad, torch.full_like(pad, 0.21))[None, :, None]
        corrections = torch.nn.functional.pad(torch.stack((gain, phase)), (0, 511 - gain.numel()))
        corrected = apply_residual(spectrum, corrections[None, :, None], magnitude_cap=LIMIT)
        return torch.view_as_real(corrected[0, 1 : 1 + magnitude.numel(), 0])

    inputs = tuple(
        torch.tensor(values, dtype=torch.float64, requires_grad=True)
        for values in (
            [1e-4, 40.0, 97.0, 101.0],
            [0.2, -0.1, 0.15, -0.15],
            [0.4, -0.3, 0.1, 0.2],
        )
    )
    assert torch.autograd.gradcheck(calculate, inputs, eps=1e-6, atol=2e-7, rtol=2e-7)


@pytest.mark.parametrize("magnitude,slope", [(99.0, 1.0), (100.0, 0.5), (CAP, 0.5)])
def test_zero_initialization_gain_derivative_before_and_after(magnitude, slope):
    spectrum = torch.full((1, 513, 1), complex(magnitude), dtype=torch.complex128)
    residual = torch.zeros((1, 2, 1, 511), dtype=torch.float64, requires_grad=True)
    old = apply_residual(spectrum, residual)
    corrected = apply_residual(spectrum, residual, magnitude_cap=LIMIT)
    assert torch.equal(old, spectrum) and torch.equal(corrected, spectrum)
    goal = torch.tensor(1.0 + 0.7j, dtype=spectrum.dtype)
    (old_vjp,) = torch.autograd.grad((old * goal.conj()).real.sum(), residual, retain_graph=True)
    (new_vjp,) = torch.autograd.grad((corrected * goal.conj()).real.sum(), residual)
    torch.testing.assert_close(new_vjp[:, 0], slope * old_vjp[:, 0], atol=0, rtol=1e-14)
    assert torch.equal(new_vjp[:, 1], old_vjp[:, 1])
