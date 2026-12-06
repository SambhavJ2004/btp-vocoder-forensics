"""Versioned Vocos-only listening from immutable N2C.1 native artifacts."""

import argparse
import csv
import hashlib
import io
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import correlate

from data.alignment import energy_envelope
from data.audio_io import probe, read_native, write_generator_pcm16
from data.invariants import ALIGNMENT_MAX_LAG_SAMPLES, REAL_CONDITION
from data.preprocess import band_limit_comparison_set, resample_with_spec
from vocoders.vocos import VOCOS_RESAMPLER

from .training_config import parse_json
from .training_data import sha256_file
from .vctk_prepare import read_pinned_json, write_json
from .vocos_adapter import HOP, SAMPLE_RATE
from .vocos_feasibility import PANEL, PLAYBACK_RATE, PRIMARY, waveform_stats

PARENT_RECEIPT = "92d339b5c686d9fb95d33ef4b7b82ea1f4fe49cb9b89f5bff6e89c01c8d9af08"
SCHEMA = "vocoroute-n2c2-vocos-listening-v1"
CONDITIONS = ("reference", "vocos")
PAIR_RULE = {
    "lag_limit_native_samples": HOP // 2,
    "min_whole_envelope_correlation": 0.95,
    "min_quarter_envelope_correlation": 0.90,
    "quarters": 4,
    "min_quarter_share_of_reference_energy": 0.01,
    "min_active_quarters": 3,
}


def load_parent(root: Path) -> tuple[dict, dict, dict]:
    receipt = read_pinned_json(root / "verification.json", PARENT_RECEIPT)
    if receipt["status"] != "partial_alignment_gate":
        raise ValueError("N2C.1 must retain its recorded PARTIAL status")
    pins = receipt["result_sha256"]
    names = (
        "frozen-panel.json",
        "diagnostics.json",
        "native-parity.json",
        "native24-manifest.json",
    )
    panel, diagnostics, parity, native = (read_pinned_json(root / n, pins[n]) for n in names)
    if tuple(panel["full"]) != PANEL or tuple(panel["primary"]) != PRIMARY:
        raise ValueError("parent panel differs from the frozen N2C.1 panel")
    if diagnostics["aligned"] or diagnostics["native_rates"] != [PLAYBACK_RATE, SAMPLE_RATE]:
        raise ValueError("unexpected N2C.1 alignment status or rate metadata")
    if (native["source_rate"], native["target_rate"]) != (48_000, SAMPLE_RATE):
        raise ValueError("unexpected native release rates")
    records = {row["uid"]: row for row in diagnostics["utterances"]}
    native_rows = {row["uid"]: row for row in native["rows"]}
    if records.keys() != parity.keys() or records.keys() != native_rows.keys():
        raise ValueError("parent recording inventories disagree")
    if records.keys() != set(PANEL):
        raise ValueError("parent inventory differs from the frozen panel")
    return receipt, records, {uid: (native_rows[uid], parity[uid]) for uid in PANEL}


def load_pair(root: Path, receipt: dict, row: dict, native_and_parity: tuple) -> dict:
    uid = row["uid"]
    native, parity = native_and_parity
    sizes = {
        "reference": row["native_output_stats"]["reference"]["samples"],
        "reference_24k": native["output_samples"],
        "vocos": parity["output_samples"],
    }
    expected_native = (native["native_samples"] + 1) // 2
    expected_generated = expected_native // HOP * HOP
    if (
        native["role"] != "dev"
        or native["output"] != f"native/{uid}/reference_24k.npy"
        or sizes["reference_24k"] != expected_native
        or parity["input_samples"] != expected_native
        or sizes["vocos"] != expected_generated
        or row["vocos_hop_tail"] != expected_native - expected_generated
        or row["native_output_stats"]["vocos"]["samples"] != expected_generated
        or parity["max_waveform_difference"] != 0
        or parity["max_spectrum_difference"] != 0
    ):
        raise ValueError(f"parent native timing or parity mismatch: {uid}")
    result = {}
    for label, size in sizes.items():
        name = f"native/{uid}/{label}.npy"
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"parent payload escapes evaluation directory: {name}")
        limit = size * np.dtype(np.float32).itemsize + 1024
        with path.open("rb") as stream:
            raw = stream.read(limit + 1)
        if len(raw) > limit:
            raise ValueError(f"parent array exceeds its approved size: {name}")
        digest = hashlib.sha256(raw).hexdigest()
        if digest != receipt["native_payload_sha256"][name]:
            raise ValueError(f"parent payload hash mismatch: {name}")
        if digest != row["native_payload_sha256"][label]:
            raise ValueError(f"parent diagnostic hash mismatch: {name}")
        if label == "reference_24k" and digest != native["output_sha256"]:
            raise ValueError(f"parent native manifest hash mismatch: {name}")
        wave = np.load(io.BytesIO(raw), allow_pickle=False)
        if wave.dtype != np.float32 or wave.shape != (size,) or not np.isfinite(wave).all():
            raise ValueError(f"unexpected parent audio shape, dtype or values: {name}")
        result[label] = wave
    return result


def lag_peak(a: np.ndarray, b: np.ndarray, max_lag: int) -> tuple[int, float, float]:
    """Positive normalized envelope correlation, including the zero-lag coefficient."""
    a, b = a - a.mean(), b - b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0, 0.0, 0.0
    full = correlate(a, b, mode="full", method="fft") / denom
    middle = len(a) - 1
    width = min(max_lag, middle)
    window = full[middle - width : middle + width + 1]
    idx = int(np.argmax(window))
    return width - idx, float(window[idx]), float(full[middle])


def pair_timing(reference: np.ndarray, generated: np.ndarray, rate: int) -> dict:
    """Use native and playback evidence pair by pair, with a separate perceptual gate."""
    n = min(len(reference), len(generated))
    a, b = (energy_envelope(x[:n], rate) for x in (reference, generated))
    lag_limit = (PAIR_RULE["lag_limit_native_samples"] * rate) // SAMPLE_RATE
    search_limit = round(ALIGNMENT_MAX_LAG_SAMPLES * rate / PLAYBACK_RATE)
    lag, peak, zero = lag_peak(a, b, search_limit)
    full_ok = abs(lag) <= lag_limit and zero >= PAIR_RULE["min_whole_envelope_correlation"]
    quarters = []
    total = float(a.sum())
    for i in range(PAIR_RULE["quarters"]):
        start, stop = n * i // 4, n * (i + 1) // 4
        fraction = float(a[start:stop].sum()) / max(total, np.finfo(float).tiny)
        active = fraction >= PAIR_RULE["min_quarter_share_of_reference_energy"]
        q_lag, q_peak, q_zero = lag_peak(a[start:stop], b[start:stop], search_limit)
        passed = abs(q_lag) <= lag_limit and q_zero >= PAIR_RULE["min_quarter_envelope_correlation"]
        quarters.append(
            {
                "start": start,
                "stop": stop,
                "active": active,
                "reference_energy_share": fraction,
                "peak_lag": q_lag,
                "peak_r": q_peak,
                "zero_lag_r": q_zero,
                "passes_if_active": passed,
            }
        )
    active = [item for item in quarters if item["active"]]
    return {
        "rate": rate,
        "pairs_samples": n,
        "lag_limit": lag_limit,
        "peak_lag": lag,
        "peak_r": peak,
        "zero_lag_r": zero,
        "quarters": quarters,
        "passed": full_ok
        and len(active) >= PAIR_RULE["min_active_quarters"]
        and all(item["passes_if_active"] for item in active),
    }


def write_clip(path: Path, samples: np.ndarray, rate: int, *, pcm16: bool) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        if pcm16:
            write_generator_pcm16(stream, samples, rate)
        else:
            if samples.dtype != np.float32 or not np.isfinite(samples).all():
                raise ValueError("full-band diagnostic WAV requires finite float32 samples")
            sf.write(stream, samples, rate, format="WAV", subtype="FLOAT")
    header = probe(path)
    if (header["sample_rate"], header["channels"], header["frames"], header["subtype"]) != (
        rate,
        1,
        len(samples),
        "PCM_16" if pcm16 else "FLOAT",
    ):
        raise ValueError("listening encode changed its header")
    encoded, _ = read_native(path)
    if pcm16:
        if np.max(np.abs(encoded - samples)) > 1 / 32768 + 1e-7:
            raise ValueError("listening encode changed gain beyond PCM16 quantization")
    elif not np.array_equal(encoded, samples):
        raise ValueError("float WAV did not preserve native samples exactly")
    return {"sha256": sha256_file(path), "samples": len(samples), "rate": rate}


def write_ratings(path: Path, clips: dict) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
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
        writer.writerows((name, "", "", "", "", "", "", "") for name in clips)


def balanced_pairs(seed: int) -> dict:
    rng = random.Random(seed)
    order = {}
    for group in (PRIMARY, tuple(uid for uid in PANEL if uid not in PRIMARY)):
        uids = list(group)
        rng.shuffle(uids)
        first = rng.randrange(2)
        for i, uid in enumerate(uids):
            order[uid] = CONDITIONS if (i + first) % 2 == 0 else CONDITIONS[::-1]
    return order


def export_panel(root: Path, order: dict, pairs: dict, seed: int, *, native=False) -> dict:
    key = {}
    for index, (uid, labels) in enumerate(order.items(), 1):
        for clip, label in enumerate(labels, 1):
            name = f"set-{index:02}/clip-{clip:02}.wav"
            item = write_clip(
                root / "clips" / name,
                pairs[uid][label],
                SAMPLE_RATE if native else PLAYBACK_RATE,
                pcm16=not native,
            )
            key[name] = {"uid": uid, "condition": label, **item}
    key_path = root / "private-condition-key.json"
    write_json(key_path, {"seed": seed, "clips": key})
    write_ratings(root / "clips" / "ratings.csv", key)
    return {"wavs": len(key), "key_sha256": sha256_file(key_path)}


def prepare_listening(parent: Path, out: Path, seed: int) -> dict:
    receipt, records, metadata = load_parent(parent)
    if out.resolve().is_relative_to(parent.resolve()):
        raise ValueError("N2C.2 output must be separate from historical artifacts")
    out.mkdir(parents=True, exist_ok=False)
    protocol_sha = write_json(
        out / "protocol.json",
        {
            "schema": SCHEMA,
            "parent_receipt_sha256": PARENT_RECEIPT,
            "pair_rule": PAIR_RULE,
            "primary": PRIMARY,
            "follow_up": PANEL,
            "native_rate": SAMPLE_RATE,
            "playback_rate": PLAYBACK_RATE,
            "passband_hz": 7900,
            "stopband_hz": 8000,
            "left_trim": 0,
            "applied_lag_samples": 0,
        },
    )
    results, controlled, full_band = {}, {}, {}
    for uid in PANEL:
        record = records[uid]
        inp = load_pair(parent, receipt, record, metadata[uid])
        ref, native, generated = (inp[k] for k in ("reference", "reference_24k", "vocos"))
        resampled = resample_with_spec(generated, SAMPLE_RATE, PLAYBACK_RATE, VOCOS_RESAMPLER)
        expected = (len(generated) * 147 + 159) // 160
        length = min(len(ref), expected)
        if len(resampled) != expected or record["common_samples"] != length:
            raise ValueError(f"unexpected playback length: {uid}")
        timing = {
            "native": pair_timing(native, generated, SAMPLE_RATE),
            "playback": pair_timing(ref, resampled, PLAYBACK_RATE),
        }
        band = band_limit_comparison_set(
            {REAL_CONDITION: ref[:length], "vocos": resampled[:length]}
        )
        controlled[uid] = {"reference": band[REAL_CONDITION], "vocos": band["vocos"]}
        full_band[uid] = {"reference": native, "vocos": generated}
        stats = {k: waveform_stats(v) for k, v in controlled[uid].items()}
        can_export = not any(s["nonfinite"] or s["pcm16_out_of_range"] for s in stats.values())
        results[uid] = {
            "passed": all(row["passed"] for row in timing.values()) and can_export,
            "timing": timing,
            "playback_stats": stats,
            "sample_zero": True,
            "native_input_samples": len(native),
            "native_output_samples": len(generated),
            "native_hop_tail": len(native) - len(generated),
            "playback_ref_samples": len(ref),
            "resampled_output_samples": expected,
            "common_samples": length,
            "reference_right_trim": len(ref) - length,
            "vocos_right_trim": expected - length,
        }
    write_json(out / "pair-verification.json", results)
    order = balanced_pairs(seed)
    panels = {}
    for group, ids in (("primary", PRIMARY), ("follow-up", PANEL)):
        failed = [uid for uid in ids if not results[uid]["passed"]]
        if failed:
            panels[group] = {"status": "blocked", "failed_pairs": failed}
            continue
        selected = {uid: labels for uid, labels in order.items() if uid in ids}
        panels[group] = {
            "status": "verified",
            **export_panel(out / group, selected, controlled, seed),
        }
    if panels["follow-up"]["status"] == "verified":
        panels["native-full-band"] = export_panel(
            out / "native-full-band",
            order,
            full_band,
            seed,
            native=True,
        )
    result = {
        "schema": SCHEMA,
        "protocol_sha256": protocol_sha,
        "panels": panels,
        "pair_verification_sha256": sha256_file(out / "pair-verification.json"),
    }
    write_json(out / "listening-receipt.json", result)
    return result


def export_native_primary(parent: Path, listening: Path, out: Path) -> dict:
    """Publish a float-WAV companion with the existing verified primary order."""
    if out.resolve().is_relative_to(parent.resolve()):
        raise ValueError("native companion cannot be placed inside the parent run")
    receipt_path = listening / "listening-receipt.json"
    receipt = parse_json(receipt_path.read_bytes())
    primary = receipt["panels"]["primary"]
    if receipt["schema"] != SCHEMA or primary["status"] != "verified":
        raise ValueError("native playback requires a verified primary panel")
    timing = read_pinned_json(
        listening / "pair-verification.json", receipt["pair_verification_sha256"]
    )
    key = read_pinned_json(
        listening / "primary" / "private-condition-key.json",
        primary["key_sha256"],
    )
    order = {uid: labels for uid, labels in balanced_pairs(key["seed"]).items() if uid in PRIMARY}
    expected = {
        f"set-{i:02}/clip-{j:02}.wav": (uid, label)
        for i, (uid, labels) in enumerate(order.items(), 1)
        for j, label in enumerate(labels, 1)
    }
    if key["clips"].keys() != expected.keys() or not all(timing[uid]["passed"] for uid in order):
        raise ValueError("native playback requires the complete verified primary selection")
    for name, item in key["clips"].items():
        if (
            expected[name] != (item["uid"], item["condition"])
            or sha256_file(listening / "primary" / "clips" / name) != item["sha256"]
        ):
            raise ValueError("primary key or playable WAV changed")
    source, records, metadata = load_parent(parent)
    pairs = {}
    for uid in order:
        wave = load_pair(parent, source, records[uid], metadata[uid])
        pairs[uid] = {"reference": wave["reference_24k"], "vocos": wave["vocos"]}
    out.mkdir(parents=True, exist_ok=False)
    result = {
        "schema": SCHEMA,
        "format": "native-full-band-float32",
        "listening_receipt_sha256": sha256_file(receipt_path),
        **export_panel(out, order, pairs, key["seed"], native=True),
    }
    write_json(out / "native-receipt.json", result)
    return result


def main() -> None:
    import secrets

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--native-primary-from", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.native_primary_from:
        export_native_primary(args.parent, args.native_primary_from, args.output)
    else:
        prepare_listening(args.parent, args.output, secrets.randbits(128))


if __name__ == "__main__":
    main()
