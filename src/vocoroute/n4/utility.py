"""Frozen-expert interventions and same-pool sparse policy evaluation."""

import hashlib
from collections import Counter, defaultdict, deque
from dataclasses import dataclass

import torch
from torch import Tensor

from ..n3_expert import CAP, magnitude_terms, phase_loss
from ..refinement import FREQ_TILES, patch_count
from ..vocos_adapter import HOP
from ..vocos_feasibility import native_analysis
from .inference import synchronize
from .router import patch_descriptors

OBJECTIVE = "native-full-v1: SC + 0.5 log-mag MAE + 0.5 temporal phase + 0.5 frequency phase"
RANDOM_SEEDS = (705, 1207, 20260907, 73019, 1801)
NEAR_ZERO = 1e-7


def rank_key(seed, uid, tile) -> bytes:
    return hashlib.sha256(f"n4.1|{seed}|{uid}|{tile}".encode()).digest()


@dataclass(frozen=True)
class CandidatePool:
    ids: tuple[int, ...]
    total: int
    strata: dict[int, tuple[int, int, int, bool]]

    def coverage(self) -> dict:
        return {
            "selected": len(self.ids),
            "full_grid": self.total,
            "fraction": len(self.ids) / self.total,
            "scope": "full_grid" if len(self.ids) == self.total else "restricted_pool",
            "strata_in_pool": [
                dict(Counter(self.strata[i][axis] for i in self.ids)) for axis in range(4)
            ],
        }


def candidate_pool(
    energy: Tensor, uid: str, *, limit: int = 48, seed: int = 20260907
) -> CandidatePool:
    """Cycle energy tertile × frequency band × time region × edge strata."""
    if (
        energy.ndim != 1
        or not energy.numel()
        or energy.numel() % FREQ_TILES
        or limit < 4
        or not energy.isfinite().all()
        or (energy < 0).any()
    ):
        raise ValueError("invalid patch-energy grid or candidate limit")
    values = energy.tolist()
    total = len(values)
    rows = total // FREQ_TILES
    ids = sorted(range(total), key=lambda i: (values[i], rank_key(seed, uid, i), i))
    by_stratum = defaultdict(list)
    strata = {}
    for rank, tile in enumerate(ids):
        t, f = divmod(tile, FREQ_TILES)
        key = (
            3 * rank // total,
            4 * f // FREQ_TILES,
            3 * t // rows,
            t in (0, rows - 1) or f in (0, FREQ_TILES - 1),
        )
        strata[tile] = key
        by_stratum[key].append(tile)
    # Interleave both edge categories and energy strata before revisiting a group.
    groups = sorted(by_stratum, key=lambda key: rank_key(seed, uid, key))
    queues = {
        key: deque(sorted(by_stratum[key], key=lambda i: rank_key(seed, uid, i))) for key in groups
    }
    uncovered = {(axis, value) for key in groups for axis, value in enumerate(key)}
    chosen = []
    bound = min(limit, total)
    first = []
    while uncovered and len(chosen) < bound:
        key = max(
            (k for k in groups if queues[k]),
            key=lambda k: sum((axis, value) in uncovered for axis, value in enumerate(k)),
        )
        chosen.append(queues[key].popleft())
        first.append(key)
        uncovered.difference_update(enumerate(key))
    queue = deque(queues[key] for key in groups if queues[key] and key not in first)
    queue.extend(queues[key] for key in first if queues[key])
    while len(chosen) < bound:
        group = queue.popleft()
        chosen.append(group.popleft())
        if group:
            queue.append(group)
    return CandidatePool(tuple(sorted(chosen)), total, strata)


def uniform_order(pool: CandidatePool, k: int) -> list[int]:
    rows = pool.total // FREQ_TILES
    coords = {
        i: ((i // FREQ_TILES + 0.5) / rows, (i % FREQ_TILES + 0.5) / FREQ_TILES) for i in pool.ids
    }

    def distance(a, b):
        return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2

    indices = [min(coords, key=lambda i: (distance(coords[i], (0.5, 0.5)), i))]
    while len(indices) < k:
        tile = min(
            set(coords) - set(indices),
            key=lambda i: (-min(distance(coords[i], coords[j]) for j in indices), i),
        )
        indices.append(tile)
    return indices


class Reconstruction:
    """Freeze the reference STFT and score the same full native grid each time."""

    def __init__(self, adapter, base: Tensor, reference: Tensor):
        self.adapter = adapter
        self.base = base
        self.reference = reference
        length = (base.shape[-1] - 1) * HOP
        if (
            base.shape[0] != 1
            or reference.shape != (1, length)
            or length <= 512
            or not reference.isfinite().all()
        ):
            raise ValueError("patch utility requires one finite, sample-aligned native reference")
        self.reference_stft = native_analysis(reference, adapter)

    def score(self, spectrum: Tensor, wave: Tensor) -> dict:
        if wave.shape != self.reference.shape or spectrum.shape != self.base.shape:
            raise ValueError("intervention changed sample support")
        if not wave.isfinite().all() or not spectrum.isfinite().all():
            raise ValueError("nonfinite intervention")
        analyzed = native_analysis(wave, self.adapter)
        sc, log = magnitude_terms(analyzed, self.reference_stft)
        time = phase_loss(analyzed, self.reference_stft, 2)
        freq = phase_loss(analyzed, self.reference_stft, 1)
        value = float(sc + 0.5 * (log + time + freq))
        if not torch.isfinite(analyzed).all() or not torch.isfinite(sc + log + time + freq):
            raise ValueError("nonfinite reanalyzed objective")
        return {
            "loss": value,
            "sc": float(sc),
            "log_magnitude": float(log),
            "time": float(time),
            "frequency": float(freq),
            "waveform_mae": float((wave - self.reference).abs().mean()),
            "endpoints_exact": bool(torch.equal(spectrum[:, [0, -1]], self.base[:, [0, -1]])),
            "new_cap_crossings": int(((spectrum.abs() > CAP) & (self.base.abs() <= CAP)).sum()),
            "pcm16_out_of_range": int(((wave < -1) | (wave > 32767 / 32768)).sum()),
        }


def _intervene(expert, base, ids):
    return expert.refine_selected(base, torch.tensor([ids], device=base.device, dtype=torch.long))


@torch.inference_mode()
def label_patches(adapter, expert, base, reference, pool: CandidatePool):
    if pool.total != patch_count(base.shape[-1]):
        raise ValueError("candidate pool does not match the spectrum grid")
    objective = Reconstruction(adapter, base, reference)
    baseline = objective.score(base, adapter.synthesize(base))
    labels = []
    for tile in pool.ids:
        result = _intervene(expert, base, [tile])
        stats = objective.score(result, adapter.synthesize(result))
        labels.append({"tile": tile, "utility": baseline["loss"] - stats["loss"], **stats})
    return baseline, labels


@torch.inference_mode()
def evaluate_policies(
    adapter, expert, base, reference, pool: CandidatePool, uid: str, *, router=None
):
    """Recompute each joint intervention using the same loss and candidate pool."""
    baseline, labels = label_patches(adapter, expert, base, reference, pool)
    utilities = {row["tile"]: row["utility"] for row in labels}
    features, energy = patch_descriptors(base)
    energy = energy[0].tolist()
    orders = {
        "oracle": sorted(pool.ids, key=lambda i: (-utilities[i], i)),
        "energy": sorted(pool.ids, key=lambda i: (-energy[i], i)),
        "uniform": uniform_order(pool, 4),
        **{
            f"random-{seed}": sorted(pool.ids, key=lambda i: (rank_key(seed, uid, i), i))
            for seed in RANDOM_SEEDS
        },
    }
    if router is not None:
        scores = router(features)[0].tolist()
        orders["learned"] = sorted(pool.ids, key=lambda i: (-scores[i], i))
    objective = Reconstruction(adapter, base, reference)
    dense = expert.dense(base)
    dense_stats = objective.score(dense, adapter.synthesize(dense))
    rows = []
    for method, order in orders.items():
        for k in (1, 4):
            ids = order[:k]
            spectrum = _intervene(expert, base, ids)
            stats = objective.score(spectrum, adapter.synthesize(spectrum))
            utility = baseline["loss"] - stats["loss"]
            isolated_sum = sum(utilities[i] for i in ids)
            rows.append(
                {
                    "policy": method,
                    "k": k,
                    "tiles": ids,
                    "utility": utility,
                    "isolated_sum": isolated_sum,
                    "interaction": utility - isolated_sum,
                    **stats,
                }
            )
    synchronize(base.device)
    return {
        "objective": OBJECTIVE,
        "baseline": baseline,
        "dense": dense_stats,
        "isolated": labels,
        "policies": rows,
        "coverage": pool.coverage(),
        "signs": {
            "positive": sum(x > NEAR_ZERO for x in utilities.values()),
            "negative": sum(x < -NEAR_ZERO for x in utilities.values()),
            "near_zero": sum(abs(x) <= NEAR_ZERO for x in utilities.values()),
        },
    }
