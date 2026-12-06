"""N2C.1 local DEV-only inference, diagnostics, and blinded listening."""

import argparse
import csv
import math
import platform
import random
import secrets
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torchaudio

from data.alignment import check_vocoder_alignment
from data.audio_io import probe, read_native, write_generator_pcm16
from data.invariants import REAL_CONDITION
from data.preprocess import band_limit_comparison_set, resample_with_spec
from vocoders.vocos import VOCOS_RESAMPLER

from .expanded import DATA_REF, MANIFEST, expanded_config
from .refinement import SelectiveRefiner, _feature_canvas, patch_count
from .spectral import SpectralFrontend
from .training_checkpoint import load_base_checkpoint
from .training_config import SPECTRAL_FLOOR, parse_json
from .training_data import GeneratorRow, load_manifest, sha256_file
from .vctk_prepare import write_json
from .vocos_adapter import (
    FFT,
    FILES,
    HOP,
    MODEL_ID,
    REVISION,
    SAMPLE_RATE,
    VOCOS_RELEASE,
    VocosAdapter,
    load_vocos,
    verify_native_parity,
)

SCHEMA = "vocoroute-vocos-native24-v1"
PLAYBACK_RATE = 22_050
SEED = 20260907
DATASET = {"id": 13940886, "version": 1, "private": True, "ref": DATA_REF}
N2B5_RECEIPT = "d14cd1507b2c3b97dbc4fbfba92080a6467c39419ea1f8034ca274fec2edc5b1"
N2B5_WEIGHTS = "f289a331109e3dec2454c3ca68470082d2f75b01de80893e20a011481251cc2e"
CONDITIONS = ("reference", "n2b5", "vocos")
PANEL = (
    "p227_033",
    "p227_006",
    "p250_314",
    "p250_492",
    "p257_173",
    "p257_080",
    "p263_383",
    "p263_275",
    "p275_290",
    "p275_393",
    "p286_306",
    "p286_065",
    "p288_285",
    "p288_027",
    "p297_405",
    "p297_114",
    "p307_346",
    "p307_022",
    "p308_132",
    "p308_172",
)
PRIMARY = PANEL[::2]
METADATA = {
    "manifest.json": MANIFEST,
    "source/resampling-receipt.json": (
        "06c316bf2323589e670628ff15b766a7992f72bc90b2cdbfef521c9009f61d6f"
    ),
    "source/license_text.txt": "b34e17103bfb246f2549fc82a279e6ba28834e0cb42f76a92efc14b72e3a3723",
}


def approved_rows(root: Path) -> list[GeneratorRow]:
    manifest = load_manifest(root / "manifest.json", MANIFEST)
    by_id = {row.utterance_id: row for row in manifest.examples("dev")}
    if not set(PANEL) <= by_id.keys():
        raise ValueError("frozen panel contains a missing or non-DEV recording")
    rows = [by_id[uid] for uid in PANEL]
    if Counter(row.speaker_id for row in rows) != dict.fromkeys(
        (by_id[uid].speaker_id for uid in PRIMARY), 2
    ) or len({row.source_group for row in rows}) != len(rows):
        raise ValueError("frozen DEV speaker and source-group inventory mismatch")
    receipt = root / "transfer-receipt.json"
    record = parse_json(receipt.read_bytes())
    if record["dataset"] != DATASET or record["manifest_sha256"] != MANIFEST:
        raise ValueError("unverified dataset transfer identity")
    files = {
        name: (row.utterance_id, sha)
        for row in rows
        for name, sha in (
            (row.native_path, row.native_sha256),
            (row.prepared_path, row.prepared_sha256),
        )
    }
    inventory = {item["path"]: item for item in record["audio"]}
    if len(record["audio"]) != 40 or inventory.keys() != files.keys():
        raise ValueError("transfer inventory must contain exactly the 40 approved audio files")
    allowed = {*files, *METADATA, receipt.name}
    if {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} != allowed:
        raise ValueError("staging directory contains missing or unapproved files")
    for name, sha in {**METADATA, **{key: value[1] for key, value in files.items()}}.items():
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()) or sha256_file(path) != sha:
            raise ValueError(f"pinned DEV input mismatch: {name}")
        if name in files:
            item = inventory[name]
            if (item["utterance_id"], item["sha256"], item["bytes"]) != (
                files[name][0],
                sha,
                path.stat().st_size,
            ):
                raise ValueError(f"DEV transfer receipt mismatch: {name}")
    return rows


def read_mono(path: Path, rate: int, length: int) -> np.ndarray:
    header = probe(path)
    if (header["sample_rate"], header["channels"], header["frames"], header["subtype"]) != (
        rate,
        1,
        length,
        "PCM_16",
    ):
        raise ValueError(f"unexpected audio header: {path.name}")
    wav, _ = read_native(path)
    if not np.isfinite(wav).all():
        raise ValueError(f"nonfinite reference: {path.name}")
    return wav


def batch(waveform: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(waveform)[None]


def load_n2b5(path: Path):
    base, receipt = load_base_checkpoint(
        path,
        expanded_config(),
        receipt_sha256=N2B5_RECEIPT,
        allow_crlf_archive=True,
    )
    if receipt["best_epoch"] != 4 or receipt["weights_sha256"] != N2B5_WEIGHTS:
        raise ValueError("unexpected expanded baseline checkpoint")
    return base.requires_grad_(False)


def render_n2b5(model, frontend, waveform):
    spectrum = model(frontend.condition(frontend.analyze(waveform)))
    return frontend.synthesize(spectrum, waveform.shape[-1]), spectrum


def native_analysis(waveform, adapter):
    return torch.stft(
        waveform,
        FFT,
        HOP,
        window=adapter.official.head.istft.window,
        center=True,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )


def native_consistency(spectrum, analyzed) -> dict:
    if spectrum.shape != analyzed.shape or spectrum.shape[-1] <= 4:
        raise ValueError("native consistency requires matching grids and interior frames")
    effective = spectrum.clone()
    effective.imag[:, [0, -1]] = 0
    boundary = [0, 1, spectrum.shape[-1] - 2, spectrum.shape[-1] - 1]
    regions = {"all": slice(None), "edge": boundary, "interior": slice(2, -2)}
    return {
        name: float(
            torch.linalg.vector_norm((analyzed - effective)[..., index])
            / torch.linalg.vector_norm(effective[..., index]).clamp_min(SPECTRAL_FLOOR)
        )
        for name, index in regions.items()
    }


def phase_metrics(predicted, target) -> dict:
    """Reference energy weighting, with unit cost at undefined prediction bins."""
    pred, ref = predicted[:, 1:-1], target[:, 1:-1]
    pred_abs, ref_abs = pred.abs(), ref.abs()
    pred_unit = pred / pred_abs.clamp_min(SPECTRAL_FLOOR)
    ref_unit = ref / ref_abs.clamp_min(SPECTRAL_FLOOR)
    pred_valid = pred_abs >= SPECTRAL_FLOOR
    energy = ref_abs.square()
    ops = {
        "absolute": (pred_unit, ref_unit, pred_valid, energy),
        "time": (
            pred_unit[..., 1:] * pred_unit[..., :-1].conj(),
            ref_unit[..., 1:] * ref_unit[..., :-1].conj(),
            pred_valid[..., 1:] & pred_valid[..., :-1],
            torch.minimum(energy[..., 1:], energy[..., :-1]),
        ),
        "frequency": (
            pred_unit[:, 1:] * pred_unit[:, :-1].conj(),
            ref_unit[:, 1:] * ref_unit[:, :-1].conj(),
            pred_valid[:, 1:] & pred_valid[:, :-1],
            torch.minimum(energy[:, 1:], energy[:, :-1]),
        ),
    }
    result = {}
    for name, (p, r, defined, pair_energy) in ops.items():
        mask = pair_energy >= SPECTRAL_FLOOR**2
        weights = torch.where(mask, pair_energy, 0)
        denominator = weights.sum().clamp_min(SPECTRAL_FLOOR**2)
        distance = torch.where(defined, 1 - (p * r.conj()).real.clamp(-1, 1), 1)
        result[f"phase_{name}"] = float((distance * weights).sum() / denominator)
        result[f"phase_{name}_defined_energy_fraction"] = float(
            (weights * defined).sum() / denominator
        )
        result[f"phase_{name}_reference_mask_fraction"] = float(mask.float().mean())
    return result


def waveform_stats(wav: np.ndarray) -> dict:
    finite = wav[np.isfinite(wav)].astype(np.float64)
    return {
        "samples": len(wav),
        "nonfinite": len(wav) - len(finite),
        "pcm16_out_of_range": int(((finite > 32767 / 32768) | (finite < -1)).sum()),
        "peak": float(np.abs(finite).max()) if len(finite) else None,
        "rms": float(np.sqrt(np.mean(finite**2))) if len(finite) else None,
    }


def score(frontend, predicted: np.ndarray, target: np.ndarray) -> dict:
    p, r = frontend.analyze(batch(predicted)), frontend.analyze(batch(target))
    pm, rm = p.abs(), r.abs()
    return {
        "waveform_mae": float(np.mean(np.abs(predicted - target), dtype=np.float64)),
        "spectral_convergence": float(
            torch.linalg.vector_norm(pm - rm)
            / torch.linalg.vector_norm(rm).clamp_min(SPECTRAL_FLOOR)
        ),
        "linear_magnitude_mae": float((pm - rm).abs().mean()),
        "log_magnitude_mae": float(
            (pm.clamp_min(SPECTRAL_FLOOR).log() - rm.clamp_min(SPECTRAL_FLOOR).log()).abs().mean()
        ),
        **phase_metrics(p, r),
    }


def compatibility_probe(adapter: VocosAdapter, captured: torch.Tensor) -> dict:
    # A 33-frame excerpt has both partial time and frequency cores. This probe
    # estimates execution and numerical equivalence, using untrained corrections.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        refiner = SelectiveRefiner().eval()
    base = captured[..., :33].clone().detach().requires_grad_()
    frozen = base.detach().clone()
    count = patch_count(base.shape[-1])
    scores = torch.full((1, count), -1.0)
    scores[0, [0, -1]] = 1
    calls = []
    handle = refiner.expert.register_forward_pre_hook(lambda _, args: calls.append(args[0].shape))
    try:
        sparse, ids = refiner(base, scores, 2)
    finally:
        handle.remove()
    if ids.tolist() != [[0, count - 1]] or calls != [torch.Size([2, 8, 28, 48])]:
        raise ValueError("Vocos sparse dispatch executed an unexpected patch batch")
    wave = adapter.synthesize(sparse)
    grads = torch.autograd.grad(wave.square().mean(), (base, *refiner.parameters()))
    if not all(t.isfinite().all() for t in (wave, sparse, *grads)):
        raise ValueError("nonfinite Vocos refiner result or gradient")
    with torch.no_grad():
        tiled = refiner.refine_selected(base, torch.arange(count)[None])
        dense = refiner.dense(base)
        # Evaluate every feature including weak-bin zeros in the valid window.
        maps = _feature_canvas(base)[0, :, 6 : 6 + base.shape[-1], 8:519].flatten(1)
        torch.testing.assert_close(tiled, dense, atol=2e-5, rtol=2e-5)
        y_tiled, y_dense = adapter.synthesize(tiled), adapter.synthesize(dense)
        torch.testing.assert_close(y_tiled, y_dense, atol=2e-6, rtol=2e-5)
        for spectrum in (sparse, tiled, dense):
            if not torch.equal(spectrum[:, [0, -1]], frozen[:, [0, -1]]):
                raise ValueError("refinement changed raw Vocos endpoints")
        if not torch.equal(base.detach(), frozen):
            raise ValueError("refinement changed its input")
        fade_error = verify_blend(base)
    return {
        "expert_parameters": sum(p.numel() for p in refiner.parameters()),
        "candidate_tiles": count,
        "selected_ids": ids.tolist(),
        "expert_inputs": calls,
        "feature_names": [
            "log_mag",
            "phase_sin",
            "phase_cos",
            "time_sin",
            "time_cos",
            "freq_sin",
            "freq_cos",
            "normalized_bin",
        ],
        "feature_min": maps.amin(dim=1).tolist(),
        "feature_max": maps.amax(dim=1).tolist(),
        "all_tiles_vs_dense_spectrum_max_abs": float((tiled - dense).abs().max()),
        "all_tiles_vs_dense_waveform_max_abs": float((y_tiled - y_dense).abs().max()),
        "fixed_denominator_overlap_max_abs": fade_error,
        "native_spectrum_peak": float(frozen.abs().max()),
        "untrained_refined_spectrum_peak": float(tiled.abs().max()),
        "finite_gradients": True,
        "expert_gradient_l2": float(
            torch.linalg.vector_norm(torch.cat([g.flatten() for g in grads[1:]]))
        ),
    }


def verify_blend(base: torch.Tensor) -> float:
    class ConstantExpert(torch.nn.Module):
        def forward(self, features):
            gain = torch.full_like(features[:, 0], 0.2)
            return torch.stack((gain, torch.full_like(gain, 0.35)), dim=1)

    refiner = SelectiveRefiner()
    refiner.expert = ConstantExpert()
    one = refiner.refine_selected(base, torch.tensor([[0]]))
    both = refiner.refine_selected(base, torch.tensor([[0, 16]]))
    region = base[:, 1:2, 14:18]
    taper = (1 + torch.cos(math.pi * (torch.arange(4) + 0.5) / 4)) / 2
    expected_one = region * torch.polar((0.2 * taper).exp(), 0.35 * taper)
    expected_both = region * torch.polar(torch.tensor(math.exp(0.2)), torch.tensor(0.35))
    torch.testing.assert_close(one[:, 1:2, 14:18], expected_one, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(both[:, 1:2, 14:18], expected_both, atol=2e-6, rtol=2e-6)
    return float((one[:, 1:2, 14:18] - expected_one).abs().max())


def panel_order(seed: int):
    rng = random.Random(seed)
    primary, remainder, conditions = list(PRIMARY), list(PANEL[1::2]), list(CONDITIONS)
    for values in (primary, remainder, conditions):
        rng.shuffle(values)
    for i, uid in enumerate(primary + remainder):
        group = conditions if i // 3 % 2 == 0 else conditions[::-1]
        offset = i % len(group)
        yield uid, group[offset:] + group[:offset]


def write_listening(root: Path, waveforms: dict, seed: int) -> dict:
    keys = {"primary": {}, "full": {}}
    for i, (uid, conditions) in enumerate(panel_order(seed), 1):
        for j, condition in enumerate(conditions, 1):
            name = f"set-{i:02}/clip-{j:02}.wav"
            for group in ("primary", "full") if uid in PRIMARY else ("full",):
                path = root / group / name
                path.parent.mkdir(parents=True, exist_ok=True)
                wav = waveforms[uid][condition]
                with path.open("xb") as stream:
                    write_generator_pcm16(stream, wav, PLAYBACK_RATE)
                encoded = read_mono(path, PLAYBACK_RATE, len(wav))
                if np.max(np.abs(encoded - wav)) > 1 / 32768 + 1e-7:
                    raise ValueError("listening export changed gain beyond PCM16 quantization")
                keys[group][name] = {
                    "uid": uid,
                    "condition": condition,
                    "sha256": sha256_file(path),
                    "samples": len(wav),
                }
    receipt = {}
    for group, key in keys.items():
        key_path = root / "keys" / f"{group}-condition-key.json"
        write_json(key_path, {"seed": seed, "clips": key})
        with (root / group / "ratings.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "clip",
                    "intelligibility_1_to_5",
                    "naturalness_1_to_5",
                    "usable_yes_no",
                    "doubled_voice_0_to_4",
                    "buzz_0_to_4",
                    "metallic_0_to_4",
                    "notes",
                ]
            )
            writer.writerows((clip, "", "", "", "", "", "", "") for clip in key)
        receipt[group] = {"wavs": len(key), "condition_key_sha256": sha256_file(key_path)}
    return receipt


def summarize(rows: list[dict]) -> dict:
    speakers = defaultdict(list)
    for row in rows:
        speakers[row["speaker"]].append(row)

    def means(items):
        return {
            condition: {
                name: float(np.mean([r["metrics"][condition][name] for r in items]))
                for name in items[0]["metrics"][condition]
            }
            for condition in CONDITIONS[1:]
        }

    return {"mean": means(rows), "speakers": {spk: means(items) for spk, items in speakers.items()}}


def write_metric_table(path: Path, items) -> None:
    rows = [
        {
            **identity,
            **{
                f"{condition}_{metric}": value
                for condition, values in metrics.items()
                for metric, value in values.items()
            },
        }
        for identity, metrics in items
    ]
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(dev: Path, official: Path, old: Path, output: Path) -> dict:
    rows = approved_rows(dev)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "frozen-panel.json", {"schema": SCHEMA, "full": PANEL, "primary": PRIMARY})
    frontend, backbone = SpectralFrontend(), load_n2b5(old)
    adapter = VocosAdapter(load_vocos(official))
    parity, summaries, waveforms, pairs = {}, [], {}, {"n2b5": [], "vocos": []}
    captured, release_rows = None, []
    for row in rows:
        uid = row.utterance_id
        ref = read_mono(dev / row.prepared_path, PLAYBACK_RATE, row.prepared_samples)
        native = read_mono(dev / row.native_path, 48_000, row.native_samples)
        target24 = resample_with_spec(native, 48_000, SAMPLE_RATE, VOCOS_RESAMPLER)
        if len(target24) != (row.native_samples + 1) // 2:
            raise ValueError(f"native 48-to-24 kHz length mismatch: {uid}")
        parity[uid] = verify_native_parity(adapter, batch(target24))
        with torch.inference_mode():
            b, sb = render_n2b5(backbone, frontend, batch(ref))
            c = adapter(batch(target24))
            if captured is None:
                captured = c.spectrum
            consistency = {
                "n2b5": native_consistency(sb, frontend.analyze(b)),
                "vocos": native_consistency(c.spectrum, native_analysis(c.waveform, adapter)),
            }
        w = {"reference": ref, "n2b5": b[0].numpy(), "vocos": c.waveform[0].numpy()}
        native_stats = {condition: waveform_stats(value) for condition, value in w.items()}
        if any(item["nonfinite"] for item in native_stats.values()) or len(w["n2b5"]) != len(ref):
            raise ValueError(f"nonfinite native output or length mismatch: {uid}")
        if len(w["vocos"]) != len(target24) // HOP * HOP:
            raise ValueError(f"unexpected Vocos hop-tail loss: {uid}")
        release = output / "native" / uid
        release.mkdir(parents=True)
        hashes = {}
        for label, value in {**w, "reference_24k": target24}.items():
            path = release / f"{label}.npy"
            np.save(path, value, allow_pickle=False)
            hashes[label] = sha256_file(path)
        release_rows.append(
            {
                "uid": uid,
                "role": row.role,
                "speaker": row.speaker_id,
                "source_group": row.source_group,
                "native_flac": row.native_path,
                "native_sha256": row.native_sha256,
                "native_samples": row.native_samples,
                "prepared_22050_sha256": row.prepared_sha256,
                "output": f"native/{uid}/reference_24k.npy",
                "output_sha256": hashes["reference_24k"],
                "output_samples": len(target24),
            }
        )
        w["vocos"] = resample_with_spec(w["vocos"], SAMPLE_RATE, PLAYBACK_RATE, VOCOS_RESAMPLER)
        pretrim = {condition: len(value) for condition, value in w.items()}
        if pretrim["vocos"] != (native_stats["vocos"]["samples"] * 147 + 159) // 160:
            raise ValueError(f"unexpected resampled Vocos length: {uid}")
        for condition in CONDITIONS[1:]:
            pairs[condition].append((ref, w[condition]))
        # This prefix derives from the verified native hop and the common rate.
        length = min(pretrim.values())
        common = band_limit_comparison_set(
            {
                REAL_CONDITION: ref[:length],
                "n2b5": w["n2b5"][:length],
                "vocos": w["vocos"][:length],
            }
        )
        common["reference"] = common.pop(REAL_CONDITION)
        waveforms[uid] = common
        summaries.append(
            {
                "uid": uid,
                "speaker": row.speaker_id,
                "source_group": row.source_group,
                "native_48k_samples": row.native_samples,
                "reference_24k_samples": len(target24),
                "native_output_stats": native_stats,
                "native_payload_sha256": hashes,
                "native_consistency": consistency,
                "vocos_hop_tail": len(target24) - len(c.waveform[0]),
                "pretrim_22050_samples": pretrim,
                "common_samples": length,
                "right_trimmed_samples": {label: size - length for label, size in pretrim.items()},
                "common_stats": {label: waveform_stats(wav) for label, wav in common.items()},
                "metrics": {
                    label: score(frontend, common[label], common["reference"])
                    for label in CONDITIONS[1:]
                },
            }
        )
        print(f"{uid}: native parity exact; common prefix {length} samples", flush=True)

    alignments = {
        label: asdict(check_vocoder_alignment(pair, label)) for label, pair in pairs.items()
    }
    for i, row in enumerate(summaries):
        row["alignment_lags"] = {
            label: {name: alignments[label][f"{name}_lags"][i] for name in ("envelope", "waveform")}
            for label in pairs
        }
    write_json(output / "native-parity.json", parity)
    write_json(output / "refiner.json", compatibility_probe(adapter, captured))
    release_hash = write_json(
        output / "native24-manifest.json",
        {
            "schema": SCHEMA,
            "source_dataset": DATASET,
            "source_manifest_sha256": MANIFEST,
            "source_rate": 48_000,
            "target_rate": SAMPLE_RATE,
            "encoding": "numpy float32 mono",
            "source_license": "CC-BY-4.0",
            "license_sha256": METADATA["source/license_text.txt"],
            "resampler": asdict(VOCOS_RESAMPLER),
            "rows": release_rows,
        },
    )
    aligned = all(item["passed"] for item in alignments.values())
    exportable = all(
        not (s["pcm16_out_of_range"] or s["nonfinite"])
        for row in summaries
        for s in row["common_stats"].values()
    )
    result = {
        "schema": SCHEMA,
        "stage": "local_development",
        "updates": 0,
        "dataset": DATASET,
        "manifest_sha256": MANIFEST,
        "transfer_receipt_sha256": sha256_file(dev / "transfer-receipt.json"),
        "native24_manifest_sha256": release_hash,
        "model": {
            "name": MODEL_ID,
            "release": VOCOS_RELEASE,
            "revision": REVISION,
            "files": FILES,
            "n2b5_weights_sha256": N2B5_WEIGHTS,
            "n2b5_receipt_sha256": N2B5_RECEIPT,
        },
        "resampler": asdict(VOCOS_RESAMPLER),
        "native_rates": (PLAYBACK_RATE, SAMPLE_RATE),
        "playback_rate": PLAYBACK_RATE,
        "passband_hz": 7900,
        "stopband_hz": 8000,
        "aligned": aligned,
        "alignments": alignments,
        "exportable": exportable,
        "reference": "A is the same frozen prepared recording used by B",
        "provenance": {
            name: sha256_file(Path(__file__).with_name(name))
            for name in ("vocos_adapter.py", "vocos_feasibility.py")
        },
        "utterances": summaries,
        **summarize(summaries),
    }
    write_json(output / "diagnostics.json", result)
    write_metric_table(
        output / "utterance-metrics.csv",
        (
            ({"utterance": row["uid"], "speaker": row["speaker"]}, row["metrics"])
            for row in summaries
        ),
    )
    write_metric_table(
        output / "speaker-metrics.csv",
        (({"speaker": speaker}, means) for speaker, means in result["speakers"].items()),
    )
    if aligned and exportable:
        result["listening"] = write_listening(
            output / "listening", waveforms, secrets.randbits(128)
        )
        write_json(output / "listening-verification.json", result["listening"])
    return result


@torch.inference_mode()
def benchmark(condition: str, native: Path, model_dir: Path, output: Path) -> None:
    import psutil

    frontend = SpectralFrontend()
    inputs = benchmark_inputs(condition, native)
    process = psutil.Process()
    memory_before_load = process.memory_info().rss
    start = time.perf_counter()
    model = load_vocos(model_dir) if condition == "vocos" else load_n2b5(model_dir)
    load_seconds = time.perf_counter() - start
    if condition == "vocos":
        predict = VocosAdapter(model)
    else:

        def predict(waveform):
            return render_n2b5(model, frontend, waveform)

    start = time.perf_counter()
    predict(inputs[PANEL[0]])
    cold = time.perf_counter() - start
    predict(inputs[PANEL[0]])
    predict(inputs[PANEL[0]])
    seconds = {}
    for uid, value in inputs.items():
        timings = []
        for _ in range(3):
            start = time.perf_counter()
            predict(value)
            timings.append(time.perf_counter() - start)
        seconds[uid] = timings
    rate = SAMPLE_RATE if condition == "vocos" else PLAYBACK_RATE
    input_seconds = {uid: value.shape[-1] / rate for uid, value in inputs.items()}
    if platform.system() == "Windows":
        peak = process.memory_info().peak_wset
    else:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if platform.system() != "Darwin":
            peak *= 1024
    write_json(
        output,
        {
            "condition": condition,
            "load_s": load_seconds,
            "cold_uid": PANEL[0],
            "cold_s": cold,
            "cold_rtf": cold / input_seconds[PANEL[0]],
            "warm_s": seconds,
            "warm_median_s": float(np.median(list(seconds.values()))),
            "warm_p90_s": float(np.quantile(list(seconds.values()), 0.90)),
            "warm_duration_weighted_rtf": (
                sum(map(sum, seconds.values())) / (3 * sum(input_seconds.values()))
            ),
            "input_seconds": input_seconds,
            "peak_process_resident_bytes": peak,
            "pre_model_resident_bytes": memory_before_load,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchaudio": torchaudio.__version__,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "physical_cpus": psutil.cpu_count(logical=False),
            "logical_cpus": psutil.cpu_count(),
            "threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
            "parameters": sum(p.numel() for p in model.parameters()),
        },
    )


def benchmark_inputs(condition: str, native: Path) -> dict:
    from .vocos_listening import load_pair, load_parent

    if condition not in CONDITIONS[1:] or native.name != "native":
        raise ValueError("benchmark needs a model condition and the approved native release")
    parent = native.parent
    receipt, records, metadata = load_parent(parent)
    label = "reference_24k" if condition == "vocos" else "reference"
    return {
        uid: batch(load_pair(parent, receipt, records[uid], metadata[uid])[label]) for uid in PANEL
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    modes = parser.add_subparsers(dest="mode", required=True)
    evaluate = modes.add_parser("evaluate")
    for name in ("dev", "official", "old", "output"):
        evaluate.add_argument(name, type=Path)
    bench = modes.add_parser("benchmark")
    bench.add_argument("condition", choices=CONDITIONS[1:])
    for name in ("native", "model", "output"):
        bench.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.mode == "evaluate":
        result = run(args.dev, args.official, args.old, args.output)
        if not result["aligned"] or not result["exportable"]:
            raise SystemExit(
                "Common-rate gate failed. See diagnostics.json for unshifted analysis."
            )
    else:
        benchmark(args.condition, args.native, args.model, args.output)


if __name__ == "__main__":
    main()
