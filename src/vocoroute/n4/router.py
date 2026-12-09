"""Reference-free patch descriptors and the lightweight signed-benefit scorer."""

import torch
from torch import Tensor, nn
from torch.nn.functional import pad

from ..refinement import (
    FREQ_CORE,
    FREQ_OVERLAP,
    FREQ_TILES,
    HALO,
    PREDICTED_BINS,
    TIME_CORE,
    TIME_OVERLAP,
    _feature_canvas,
    patch_count,
)
from ..spectral import validate_spectrum

ROUTER_PARAMETERS = 577


def _cores(grid: Tensor) -> Tensor:
    return grid.unfold(2, TIME_CORE, TIME_CORE).unfold(3, FREQ_CORE, FREQ_CORE).flatten(2, 3)


def patch_descriptors(spectrum: Tensor) -> tuple[Tensor, Tensor]:
    """Return [B, P, 16] descriptors and unlogged mean squared magnitude [B, P]."""
    validate_spectrum(spectrum)
    frames = spectrum.shape[-1]
    t, f = TIME_OVERLAP + HALO, FREQ_OVERLAP + HALO
    rows = patch_count(frames) // FREQ_TILES * TIME_CORE
    cols = FREQ_TILES * FREQ_CORE
    feature = _cores(_feature_canvas(spectrum)[:, :, t : t + rows, f : f + cols])
    energy = spectrum[:, None, 1:-1].abs().square().transpose(2, 3)
    padding = (0, cols - PREDICTED_BINS, 0, rows - frames)
    mask = _cores(pad(torch.ones_like(energy[:1]), padding)).bool()
    count = mask.sum(dim=(-2, -1))
    mean = feature.sum(dim=(-2, -1)) / count
    variance = ((feature - mean[..., None, None]).square() * mask).sum(dim=(-2, -1)) / count
    descriptors = torch.cat((mean, variance.sqrt()), dim=1).transpose(1, 2).contiguous()
    return descriptors, (_cores(pad(energy, padding)).sum(dim=(-2, -1)) / count).squeeze(1)


class BenefitRouter(nn.Module):
    """One shared 16 → 32 → 1 scorer. Feature/label scales are fitted on TRAIN."""

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 1))
        self.register_buffer("center", torch.zeros(16))
        self.register_buffer("scale", torch.ones(16))
        self.register_buffer("utility_scale", torch.ones(()))

    def forward(self, descriptors: Tensor) -> Tensor:
        return (
            self.network((descriptors - self.center) / self.scale).squeeze(-1) * self.utility_scale
        )
