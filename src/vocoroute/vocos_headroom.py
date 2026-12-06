"""Bounded, reference-assisted DEV interventions for the frozen Vocos model."""

import argparse
import csv
import hashlib
import math
import secrets
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from .refinement import (
    FREQ_CORE,
    FREQ_OVERLAP,
    FREQ_TILES,
    HALO,
    LOG_GAIN_LIMIT,
    PHASE_LIMIT,
    PREDICTED_BINS,
    TIME_CORE,
    TIME_OVERLAP,
    _fuse,
    apply_residual,
)
from .training_config import SPECTRAL_FLOOR
from .training_data import sha256_file
from .vctk_prepare import read_pinned_json, write_json
from .vocos_adapter import FFT, HOP, REVISION, SAMPLE_RATE, VocosAdapter, load_vocos
from .vocos_feasibility import (
    SEED,
    batch,
    native_analysis,
    native_consistency,
    phase_metrics,
    waveform_stats,
)
from .vocos_listening import PARENT_RECEIPT, load_pair, load_parent, write_clip, write_ratings

SCHEMA = "vocoroute-n2c2-oracle-dev-v1"
ORACLE_IDS = ("p227_033", "p250_314", "p308_132", "p257_173")
CANDIDATES = 16
BUDGETS = (1, 4)
MODES = ("phase", "magnitude", "joint")
STRATEGIES = ("oracle_ranked", "random", "energy")
PACK_CONDITIONS = ("base", "phase", "magnitude", "joint")
PACK_BUDGET = 4
ZERO_TOL = 1e-9
# Use the same rule for base and refined spectra, with an FP32 comparison margin.
CAP_THRESHOLD = 100.0 + 4 * torch.finfo(torch.float32).eps * 100.0


def candidate_energy(spectrum: Tensor) -> list[tuple[int, float]]:
    power = spectrum[:, 1:-1].abs().square().transpose(1, 2).double()
    frames = power.shape[1]
    padded = F.pad(power, (0, (-PREDICTED_BINS) % FREQ_CORE, 0, (-frames) % TIME_CORE))
    energy = padded.reshape(-1, TIME_CORE, FREQ_TILES, FREQ_CORE).sum(dim=(1, 3)).flatten()
    return sorted(enumerate(energy.tolist()), key=lambda item: (-item[1], item[0]))[:CANDIDATES]


def seeded_order(uid: str, candidates: list[int]) -> list[int]:
    return sorted(
        candidates,
        key=lambda idx: (
            hashlib.sha256(f"{SCHEMA}|{SEED}|{uid}|{idx}".encode()).digest(),
            idx,
        ),
    )


def sample_support(patch_id: int, length: int, frames: int) -> tuple[int, int]:
    first = max(0, (patch_id // FREQ_TILES) * TIME_CORE - TIME_OVERLAP)
    last = min(frames - 1, (patch_id // FREQ_TILES + 1) * TIME_CORE + TIME_OVERLAP - 1)
    return max(0, first * HOP - FFT // 2), min(length, last * HOP + FFT // 2)


def interaction_pairs(ids: list[int], length: int, frames: int) -> dict:
    pairs = {"nearby": None, "distant": None}
    for i, a in enumerate(ids):
        at, af = divmod(a, FREQ_TILES)
        for b in ids[i + 1 :]:
            bt, bf = divmod(b, FREQ_TILES)
            aa, bb = sample_support(a, length, frames), sample_support(b, length, frames)
            if pairs["nearby"] is None and max(abs(at - bt), abs(af - bf)) == 1:
                pairs["nearby"] = (a, b)
            if pairs["distant"] is None and (aa[1] <= bb[0] or bb[1] <= aa[0]):
                pairs["distant"] = (a, b)
    return pairs


def gather_context(grid: Tensor, ids: Tensor) -> Tensor:
    """Gather the same padded halo as the deployed expert for one utterance."""
    time_border, freq_border = TIME_OVERLAP + HALO, FREQ_OVERLAP + HALO
    interior = grid[0, 1:-1].T
    canvas = F.pad(
        interior,
        (
            freq_border,
            freq_border + (-PREDICTED_BINS) % FREQ_CORE,
            time_border,
            time_border + (-interior.shape[0]) % TIME_CORE,
        ),
    )
    t = (ids // FREQ_TILES)[:, None] * TIME_CORE + torch.arange(TIME_CORE + 2 * time_border)
    f = (ids % FREQ_TILES)[:, None] * FREQ_CORE + torch.arange(FREQ_CORE + 2 * freq_border)
    return canvas[t[:, :, None], f[:, None, :]]


def bounded_corrections(base: Tensor, target: Tensor, ids: Tensor) -> Tensor:
    pred, ref = gather_context(base, ids), gather_context(target, ids)
    pred_mag, ref_mag = pred.abs(), ref.abs()
    good = (ref_mag >= SPECTRAL_FLOOR) & (pred_mag >= SPECTRAL_FLOOR)
    gain = ref_mag.clamp_min(SPECTRAL_FLOOR).log() - pred_mag.clamp_min(SPECTRAL_FLOOR).log()
    phase = (ref * pred.conj()).angle()
    corrections = torch.stack(
        (
            torch.where(good, gain.clamp(-LOG_GAIN_LIMIT, LOG_GAIN_LIMIT), 0),
            torch.where(good, phase.clamp(-PHASE_LIMIT, PHASE_LIMIT), 0),
        ),
        dim=1,
    )
    return corrections[:, :, HALO:-HALO, HALO:-HALO]


def render_spectrum(base: Tensor, ids: Tensor, residuals: Tensor, mode: str) -> Tensor:
    flags = {"phase": (0, 1), "magnitude": (1, 0), "joint": (1, 1), "zero": (0, 0)}
    gate = residuals.new_tensor(flags[mode])[None, :, None, None]
    fused = _fuse(
        residuals * gate,
        torch.zeros_like(ids),
        ids // FREQ_TILES,
        ids % FREQ_TILES,
        1,
        base.shape[-1],
    )
    if (fused[:, 0].abs() > LOG_GAIN_LIMIT + 1e-6).any() or (
        fused[:, 1].abs() > PHASE_LIMIT + 1e-6
    ).any():
        raise ValueError("fused oracle correction exceeded its bounds")
    result = apply_residual(base, fused)
    if not torch.equal(result[:, [0, -1]], base[:, [0, -1]]):
        raise ValueError("oracle changed native complex endpoints")
    return result


def mae(wave: Tensor, target: Tensor, support: slice = slice(None)) -> float:
    return float((wave[..., support] - target[..., support]).abs().mean(dtype=torch.float64))


def metrics(adapter, spectrum, wave, target, reference, base_magnitude) -> dict:
    analyzed = native_analysis(wave, adapter)
    magnitude, target_magnitude = analyzed.abs(), reference.abs()
    error = magnitude - target_magnitude
    large = spectrum.abs()[:, 1:-1] > CAP_THRESHOLD
    already_large = base_magnitude[:, 1:-1] > CAP_THRESHOLD
    return {
        "waveform_mae": mae(wave, target),
        "spectral_convergence": float(
            torch.linalg.vector_norm(error)
            / torch.linalg.vector_norm(target_magnitude).clamp_min(SPECTRAL_FLOOR)
        ),
        "linear_magnitude_mae": float(error.abs().mean()),
        "log_magnitude_mae": float(
            (
                magnitude.clamp_min(SPECTRAL_FLOOR).log()
                - target_magnitude.clamp_min(SPECTRAL_FLOOR).log()
            )
            .abs()
            .mean()
        ),
        **phase_metrics(analyzed, reference),
        "consistency": native_consistency(spectrum, analyzed),
        "waveform": waveform_stats(wave[0].numpy()),
        "spectral_nonfinite": int((~spectrum.isfinite()).count_nonzero()),
        "reanalyzed_nonfinite": int((~analyzed.isfinite()).count_nonzero()),
        "interior_bins_above_original_cap": int(large.count_nonzero()),
        "new_interior_bins_above_original_cap": int((large & ~already_large).count_nonzero()),
        "max_spectral_magnitude": float(spectrum.abs().max()),
    }


def oracle_timing(timing_path: Path, pins: tuple[str, str] | None) -> dict:
    from .training_config import parse_json
    from .vocos_listening import SCHEMA as LISTENING_SCHEMA

    path = timing_path / "listening-receipt.json"
    if pins is None:
        receipt = parse_json(path.read_bytes())
    else:
        receipt = read_pinned_json(path, pins[0])
        protocol = read_pinned_json(timing_path / "protocol.json", pins[1])
        if (
            receipt["protocol_sha256"] != pins[1]
            or receipt["schema"] != LISTENING_SCHEMA
            or protocol["schema"] != LISTENING_SCHEMA
            or protocol["parent_receipt_sha256"] != PARENT_RECEIPT
        ):
            raise ValueError("recorded oracle timing protocol differs from the pinned release")
    return receipt


def prepare_oracle(
    parent: Path,
    timing_path: Path,
    adapter: VocosAdapter,
    timing_pins: tuple[str, str] | None = None,
) -> tuple[dict, dict]:
    receipt, rows, native = load_parent(parent)
    timing_receipt = oracle_timing(timing_path, timing_pins)
    timing_digest = timing_receipt["pair_verification_sha256"]
    timing = read_pinned_json(timing_path / "pair-verification.json", timing_digest)
    if any(not timing[uid]["passed"] for uid in ORACLE_IDS):
        raise ValueError("an oracle recording failed the frozen pair gate")
    staged, plans = {}, {}
    for uid in ORACLE_IDS:
        pair = load_pair(parent, receipt, rows[uid], native[uid])
        base = adapter(batch(pair["reference_24k"]))
        if not torch.equal(base.waveform, batch(pair["vocos"])):
            raise ValueError(f"frozen Vocos replay differs from saved waveform: {uid}")
        length = base.waveform.shape[-1]
        energy = candidate_energy(base.spectrum)
        ids = [idx for idx, _ in energy]
        if len(ids) != CANDIDATES:
            raise ValueError(f"too few candidates for the frozen scope: {uid}")
        support = {idx: sample_support(idx, length, base.spectrum.shape[-1]) for idx in ids}
        plans[uid] = {
            "core_energies": energy,
            "reference_independent_energy_order": ids,
            "random_order": seeded_order(uid, ids),
            "sample_support": support,
            "interaction_pairs": interaction_pairs(ids, length, base.spectrum.shape[-1]),
            "supported_samples": length,
            "native_hop_tail": len(pair["reference_24k"]) - length,
            "saved_vocos_sha256": rows[uid]["native_payload_sha256"]["vocos"],
        }
        staged[uid] = (base.spectrum, base.waveform, batch(pair["reference_24k"][:length]))
    plan = {
        "schema": SCHEMA,
        "parent_receipt_sha256": PARENT_RECEIPT,
        "vocos_revision": REVISION,
        "pair_verification_sha256": timing_digest,
        "uid_order": ORACLE_IDS,
        "recordings": plans,
        "modes": MODES,
        "strategies": STRATEGIES,
        "budgets": BUDGETS,
        "seed": SEED,
        "candidate_limit": CANDIDATES,
        "sample_rate": SAMPLE_RATE,
        "low_energy_floor": SPECTRAL_FLOOR,
        "zero_tolerance": ZERO_TOL,
        "log_gain_bound": LOG_GAIN_LIMIT,
        "phase_bound": PHASE_LIMIT,
        "cap_threshold": CAP_THRESHOLD,
        "primary_score": "fixed-support waveform MAE reduction for isolated patches",
        "ranking_tiebreak": "descending signed utility then ascending patch ID",
        "joint_score": "whole-utterance waveform MAE reduction from actual joint synthesis",
        "pack_conditions": PACK_CONDITIONS,
        "pack_budget": PACK_BUDGET,
    }
    if timing_pins is not None:
        plan["timing_receipt_sha256"], plan["timing_protocol_sha256"] = timing_pins
    return plan, staged


def run_example(adapter, uid: str, plan: dict, spectrum, base_wave, target) -> tuple[dict, dict]:
    reference = native_analysis(target, adapter)
    candidates = plan["reference_independent_energy_order"]
    residuals = bounded_corrections(spectrum, reference, torch.tensor(candidates))
    all_ids = torch.tensor(candidates)
    zero = render_spectrum(spectrum, all_ids, residuals, "zero")
    if not torch.equal(zero, spectrum) or not torch.equal(adapter.synthesize(zero), base_wave):
        raise ValueError(f"zero-control changed spectrum or waveform: {uid}")
    basal = metrics(adapter, spectrum, base_wave, target, reference, spectrum.abs())
    pack = {"base": base_wave[0].numpy()}
    local_rows, joint_rows, interactions = [], [], []

    def infer(ids: list[int], mode: str):
        indices = [candidates.index(idx) for idx in ids]
        raw = render_spectrum(spectrum, torch.tensor(ids), residuals[indices], mode)
        wave = adapter.synthesize(raw)
        if not raw.isfinite().all() or not wave.isfinite().all() or wave.shape != target.shape:
            raise ValueError(f"nonfinite or wrong-length oracle result: {uid}, {mode}, {ids}")
        return wave, metrics(adapter, raw, wave, target, reference, spectrum.abs())

    for mode in MODES:
        isolated = {}
        for idx in candidates:
            wave, measured = infer([idx], mode)
            start, end = plan["sample_support"][idx]
            if torch.count_nonzero(wave[..., :start] - base_wave[..., :start]) or (
                torch.count_nonzero(wave[..., end:] - base_wave[..., end:])
            ):
                raise ValueError("oracle modified waveform beyond the analytical iSTFT support")
            support = slice(start, end)
            before, after = mae(base_wave, target, support), mae(wave, target, support)
            row = {
                "uid": uid,
                "mode": mode,
                "patch_id": idx,
                "support_samples": (start, end),
                "mae_before": before,
                "mae_after": after,
                "utility": before - after,
                "whole_mae_benefit": basal["waveform_mae"] - measured["waveform_mae"],
                "metrics": measured,
            }
            isolated[idx] = row
            local_rows.append(row)
        orders = {
            "oracle_ranked": sorted(candidates, key=lambda idx: (-isolated[idx]["utility"], idx)),
            "random": plan["random_order"],
            "energy": candidates,
        }
        for k in BUDGETS:
            for strategy, ordered in orders.items():
                ids = ordered[:k]
                wave, measured = infer(ids, mode)
                benefit = basal["waveform_mae"] - measured["waveform_mae"]
                summed = math.fsum(isolated[idx]["whole_mae_benefit"] for idx in ids)
                joint_rows.append(
                    {
                        "uid": uid,
                        "mode": mode,
                        "k": k,
                        "selection": strategy,
                        "patch_ids": ids,
                        "whole_mae_benefit": benefit,
                        "sum_of_isolated_whole_mae_benefits": summed,
                        "interaction": benefit - summed,
                        "metrics": measured,
                    }
                )
                if k == PACK_BUDGET and strategy == "oracle_ranked":
                    pack[mode] = wave[0].numpy()
        for name, pair in plan["interaction_pairs"].items():
            if pair is None:
                interactions.append({"uid": uid, "mode": mode, "kind": name, "available": False})
                continue
            _, result = infer(list(pair), mode)
            benefit = basal["waveform_mae"] - result["waveform_mae"]
            summed = math.fsum(isolated[idx]["whole_mae_benefit"] for idx in pair)
            interactions.append(
                {
                    "uid": uid,
                    "mode": mode,
                    "kind": name,
                    "available": True,
                    "patch_ids": pair,
                    "whole_mae_benefit": benefit,
                    "sum_of_isolated_whole_mae_benefits": summed,
                    "interaction": benefit - summed,
                }
            )
    return {
        "uid": uid,
        "base": basal,
        "zero_control_exact": True,
        "patches": local_rows,
        "budgets": joint_rows,
        "interactions": interactions,
    }, pack


def export_oracle(out: Path, waveforms: dict, seed: int) -> dict:
    import random

    rng = random.Random(seed)
    conditions, uids = list(PACK_CONDITIONS), list(ORACLE_IDS)
    rng.shuffle(conditions)
    rng.shuffle(uids)
    key = {}
    for i, uid in enumerate(uids):
        for j, condition in enumerate(conditions[i:] + conditions[:i], 1):
            wave = waveforms[uid][condition]
            name = f"set-{i + 1:02}/clip-{j:02}.wav"
            key[name] = {
                "uid": uid,
                "condition": condition,
                "reference_assisted": condition != "base",
                "selection": "oracle_ranked" if condition != "base" else None,
                "k": PACK_BUDGET if condition != "base" else 0,
                **write_clip(out / "clips" / name, wave, SAMPLE_RATE, pcm16=False),
            }
    key_path = out / "private-condition-key.json"
    write_json(key_path, {"seed": seed, "clips": key})
    write_ratings(out / "clips" / "ratings.csv", key)
    return {"wavs": len(key), "key_sha256": sha256_file(key_path)}


def write_table(path: Path, rows: list[dict]) -> None:
    flat = []
    for row in rows:
        compact = {k: v for k, v in row.items() if k != "metrics"}
        for key, value in row.get("metrics", {}).items():
            if isinstance(value, dict):
                compact.update({f"{key}_{k}": v for k, v in value.items()})
            else:
                compact[key] = value
        flat.append(compact)
    with path.open("x", encoding="utf-8", newline="") as stream:
        fields = list(dict.fromkeys(name for row in flat for name in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat)


@torch.inference_mode()
def execute(
    parent: Path,
    timing: Path,
    model_dir: Path,
    out: Path,
    *,
    timing_pins: tuple[str, str] | None = None,
) -> dict:
    if any(out.resolve().is_relative_to(p.resolve()) for p in (parent, timing, model_dir)):
        raise ValueError("oracle output must be separate from all source artifacts")
    out.mkdir(parents=True, exist_ok=False)
    adapter = VocosAdapter(load_vocos(model_dir))
    plan, staged = prepare_oracle(parent, timing, adapter, timing_pins)
    plan["evaluator_sha256"] = sha256_file(Path(__file__))
    plan_sha = write_json(out / "frozen-protocol.json", plan)
    results, packs = [], {}
    for uid in ORACLE_IDS:
        item, packs[uid] = run_example(adapter, uid, plan["recordings"][uid], *staged[uid])
        results.append(item)
        print(
            f"{uid}: {len(item['patches'])} isolated and {len(item['budgets'])} budgeted tests",
            flush=True,
        )
    files = {
        "patch-utilities.csv": [p for item in results for p in item["patches"]],
        "budget-comparisons.csv": [p for item in results for p in item["budgets"]],
        "interactions.csv": [p for item in results for p in item["interactions"]],
    }
    for name, records in files.items():
        write_table(out / name, records)

    def exportable():
        return all(
            not waveform_stats(wave)["pcm16_out_of_range"]
            for pack in packs.values()
            for wave in pack.values()
        )

    pack = (
        export_oracle(out / "listening", packs, secrets.randbits(128))
        if exportable()
        else {
            "status": "blocked_by_amplitude",
        }
    )
    result = {
        "schema": SCHEMA,
        "protocol_sha256": plan_sha,
        "zero_optimizer_updates": True,
        "results": results,
        "listening": pack,
        "tables_sha256": {name: sha256_file(out / name) for name in files},
    }
    write_json(out / "oracle-receipt.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "timing", "model", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--timing-receipt-sha256")
    parser.add_argument("--timing-protocol-sha256")
    args = parser.parse_args()
    pins = (args.timing_receipt_sha256, args.timing_protocol_sha256)
    if (args.record or any(pins)) and not all(pins):
        parser.error("recorded oracle runs require independent timing receipt and protocol pins")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    execute(
        args.parent, args.timing, args.model, args.output, timing_pins=pins if all(pins) else None
    )


if __name__ == "__main__":
    main()
