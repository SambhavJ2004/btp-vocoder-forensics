"""Frozen N3.2C.6 epoch-4 expert and reference-free sparse inference."""

import hashlib
import time
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor

from ..n3_expert import EXPERT_PARAMETERS, DenseExpert, _tensor_hash, check_backbone
from ..n3_train import read_state
from ..refinement import _check_budget, patch_count, top_k_patches
from ..vocos_adapter import FFT, HOP, VocosAdapter, load_vocos
from .router import BenefitRouter, patch_descriptors

EXPERT_FILE = "801582337f0213238869fd84895149c8bb45522a318dc13d5d2745c9cee85393"
EXPERT_PAYLOAD = "a4705c3d21775a64329981e24861b8b61343223c1f70e0ebbd0d541dd1752d4d"
EXPERT_WEIGHTS = "8cabe06fa6c06b396b03ac198415cc8346993387091c15f9def1bd538f408907"
EXPERT_COMMIT = "a38d4ef4c0e331d782f4c62d91d9796f05423a84"
BACKBONE = {
    "parameters": "245419b343baf8ec5fc2c78b7cb20caafdc102898bfe3f4f32c1734b610330ce",
    "buffers": "92f96bcf4b9e577e4228a864398e838109c1cc4963df49ba1b32a136f3744224",
}
MODES = ("baseline", "dense", "random", "energy", "learned")


def load_expert(path: Path) -> DenseExpert:
    with path.open("rb") as stream:
        blob = stream.read(2_855_895)
        if len(blob) != 2_855_894 or hashlib.sha256(blob).hexdigest() != EXPERT_FILE:
            raise ValueError("paired checkpoint does not match the independent N3.2C.6 file pin")
    state = read_state(path, EXPERT_PAYLOAD)
    if (
        state["identity"]["commit"] != EXPERT_COMMIT
        or state["identity"]["backbone"] != BACKBONE
        or state["reason"] != "complete"
        or state["progress"] != {"epoch": 4, "cursor": 0, "updates": 1000, "micros": 2000}
    ):
        raise ValueError("unexpected paired checkpoint provenance")
    weights = state["epoch_weights"]["4"]["C"]
    if _tensor_hash(weights.items()) != EXPERT_WEIGHTS:
        raise ValueError("joint epoch-4 weights differ from the verified closeout")
    with torch.random.fork_rng(devices=[]):
        expert = DenseExpert(phase_only=False)
    expert.load_state_dict(weights, strict=True)
    if sum(p.numel() for p in expert.parameters()) != EXPERT_PARAMETERS:
        raise ValueError("unexpected expert parameter count")
    return expert.eval().requires_grad_(False)


def load_frozen(model: Path, checkpoint: Path) -> tuple[VocosAdapter, DenseExpert]:
    adapter = VocosAdapter(load_vocos(model)).eval()
    check_backbone(adapter, BACKBONE)
    return adapter, load_expert(checkpoint)


class Render(NamedTuple):
    waveform: Tensor
    base: Tensor
    spectrum: Tensor
    patch_ids: Tensor
    latency_ms: float


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def choose_patches(scores: Tensor, k: int, positive_only: bool = False) -> Tensor:
    ids = top_k_patches(scores, k)
    if positive_only:
        if scores.shape[0] != 1:
            raise ValueError("positive-only routing requires one utterance")
        ids = ids[:, scores.gather(1, ids)[0] > 0]
    return ids


@torch.inference_mode()
def from_spectrum(adapter, expert, base, mode, k=0, *, router=None, seed=705, positive_only=False):
    """Return synthesized output, selected IDs and the actual corrected spectrum."""
    if mode not in MODES or (positive_only and mode != "learned"):
        raise ValueError("unknown routing mode or invalid positive-only policy")
    _check_budget(k, patch_count(base.shape[-1]))
    ids = torch.empty((base.shape[0], 0), dtype=torch.long, device=base.device)
    if mode == "dense":
        spectrum = expert.dense(base)
    elif mode == "baseline" or k == 0:
        spectrum = base
    else:
        if mode == "random":
            generator = torch.Generator(device=base.device).manual_seed(seed)
            order = torch.rand(
                (base.shape[0], patch_count(base.shape[-1])),
                device=base.device,
                generator=generator,
            )
        else:
            features, energy = patch_descriptors(base)
            if mode == "learned" and router is None:
                raise ValueError("learned routing requires a verified router")
            order = energy if mode == "energy" else router(features)
        ids = choose_patches(order, k, positive_only)
        spectrum = expert.refine_selected(base, ids)
    return adapter.synthesize(spectrum), ids, spectrum


@torch.inference_mode()
def render(
    adapter: VocosAdapter,
    expert: DenseExpert,
    source: Tensor,
    mode: str,
    k: int = 0,
    *,
    router: BenefitRouter | None = None,
    positive_only=False,
) -> Render:
    if (
        source.ndim != 2
        or source.shape[0] != 1
        or source.shape[-1] < 3 * HOP
        or source.shape[-1] <= FFT // 2
        or source.dtype != torch.float32
        or not source.isfinite().all()
    ):
        raise ValueError("expected one finite FP32 native waveform with at least three hops")
    synchronize(source.device)
    start = time.perf_counter()
    base = adapter.spectrum(adapter.official.feature_extractor(source))
    wave, ids, spectrum = from_spectrum(
        adapter, expert, base, mode, k, router=router, positive_only=positive_only
    )
    synchronize(source.device)
    return Render(wave, base, spectrum, ids, 1e3 * (time.perf_counter() - start))
