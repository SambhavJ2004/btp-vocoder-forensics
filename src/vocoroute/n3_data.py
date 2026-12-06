"""Frozen N3 allocation, authenticated native inputs, and bounded cache reads."""

import hashlib
import io
import platform
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import soundfile as sf
import torch
import torchaudio

from data.preprocess import resample_with_spec
from vocoders.vocos import VOCOS_RESAMPLER

from .training_config import canonical_json, is_sha256, parse_json
from .training_data import load_manifest
from .vctk_prepare import read_pinned_json, write_json
from .vocos_adapter import FFT, FILES, HOP, MODEL_ID, REVISION, SAMPLE_RATE, VOCOS_RELEASE
from .vocos_feasibility import PANEL, SEED, batch, verify_native_parity

ALLOCATION_SHA = "a31455aaa0cdc4f7ea8d39af59c4de5f452a2b6dbc23aa2fdc427eb251a88db1"
MANIFEST_SHA = "ebca098a7c7d29d2defd732cc36fdce743c940fda31b7a2dd54313f9bbd5df40"
DATASET = {"id": 13940886, "version": 1}
ALLOCATION_SCHEMA = "vocoroute-n3.0-v1"
CACHE_SCHEMA = "vocoroute-n3.1-cache-v1"
FIT, SELECT, LISTEN = "fit", "select", "listen_only"
PURPOSES = {FIT: "train", SELECT: "dev", LISTEN: "dev"}
SCOPES = {"train-dev": (FIT, SELECT), "listening": (LISTEN,)}
NATIVE_RATE = 48_000


def _rank(scope: str, *identifiers: str) -> str:
    return digest("|".join((ALLOCATION_SCHEMA, str(SEED), scope, *identifiers)).encode())


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class CacheItem:
    uid: str
    speaker: str
    purpose: str
    source_group: str
    source_path: str
    source_sha256: str
    native_samples: int

    @property
    def samples(self) -> int:
        return (self.native_samples + 1) // 2

    @property
    def frames(self) -> int:
        return 1 + self.samples // HOP

    @property
    def supported_samples(self) -> int:
        return (self.frames - 1) * HOP


@dataclass(frozen=True)
class Allocation:
    manifest_sha256: str
    allocation_sha256: str
    dataset: dict
    items: tuple[CacheItem, ...]

    def for_scope(self, scope: str) -> dict[str, CacheItem]:
        if scope not in SCOPES:
            raise ValueError("unknown N3 cache scope")
        if not all(is_sha256(sha) for sha in (self.manifest_sha256, self.allocation_sha256)):
            raise ValueError("allocation requires valid metadata identities")
        for field in ("uid", "source_group", "source_path", "source_sha256"):
            if len({getattr(item, field).casefold() for item in self.items}) != len(self.items):
                raise ValueError(f"duplicate {field} across the allocation")
        speakers = {
            p: {r.speaker.casefold() for r in self.items if r.purpose == p} for p in PURPOSES
        }
        if speakers[FIT] & (speakers[SELECT] | speakers[LISTEN]):
            raise ValueError("N3 TRAIN and DEV speakers overlap")
        for item in self.items:
            parts = item.source_path.split("/")
            if (
                re.fullmatch(r"[A-Za-z0-9_-]+", item.uid) is None
                or any(
                    re.fullmatch(r"[A-Za-z0-9_.-]+", part) is None or part in (".", "..")
                    for part in parts
                )
                or not is_sha256(item.source_sha256)
                or item.purpose not in PURPOSES
                or type(item.native_samples) is not int
                or item.frames < 5
            ):
                raise ValueError(f"invalid cache item {item.uid}")
        selected = {r.uid: r for r in self.items if r.purpose in SCOPES[scope]}
        if {r.purpose for r in selected.values()} != set(SCOPES[scope]):
            raise ValueError("allocation does not cover the requested cache scope")
        return selected


def _select(by_speaker: dict, speakers: list, purpose: str, count: int, excluded: set) -> list:
    selected = []
    for speaker in speakers:
        eligible = [row for row in by_speaker[speaker] if row.utterance_id not in excluded]
        chosen = sorted(
            eligible,
            key=lambda row: (_rank(purpose, speaker, row.utterance_id), row.utterance_id),
        )[:count]
        if len(chosen) != count:
            raise ValueError(f"insufficient eligible N3 recordings for {speaker}")
        selected.extend(chosen)
    return selected


def verify_allocation(manifest: Path, allocation: Path) -> Allocation:
    """Reproduce the exact frozen proposal using metadata only."""
    source = load_manifest(manifest, MANIFEST_SHA)
    proposal = read_pinned_json(allocation, ALLOCATION_SHA)
    by_role = {role: {} for role in PURPOSES.values()}
    excluded = set(PANEL)
    for role in by_role:
        for row in source.examples(role):
            if row.native_rate == NATIVE_RATE and row.utterance_id not in excluded:
                by_role[role].setdefault(row.speaker_id, []).append(row)
    train, dev = by_role["train"], by_role["dev"]
    train_speakers = sorted(train, key=lambda speaker: (_rank("train-speaker", speaker), speaker))[
        :10
    ]
    dev_speakers = sorted(dev)
    fit = _select(train, train_speakers, "train-utterance", 50, excluded)
    selection = _select(dev, dev_speakers, "dev-select", 10, excluded)
    listening = _select(
        dev,
        dev_speakers,
        "dev-listen",
        1,
        excluded | {row.utterance_id for row in selection},
    )
    if (
        len(train_speakers) != 10
        or len(dev_speakers) != 10
        or proposal["schema"] != ALLOCATION_SCHEMA
        or proposal["seed"] != SEED
        or proposal["source_manifest_sha256"] != MANIFEST_SHA
        or proposal["train_speaker_order"] != train_speakers
        or set(proposal["excluded_n2c_dev_uids"]) != excluded
    ):
        raise ValueError("N3 allocation metadata mismatch")
    items = []
    for purpose, rows in ((FIT, fit), (SELECT, selection), (LISTEN, listening)):
        expected = [
            {
                key: getattr(row, key)
                for key in (
                    "utterance_id",
                    "speaker_id",
                    "role",
                    "source_group",
                    "native_samples",
                    "native_sha256",
                )
            }
            for row in rows
        ]
        if proposal["selections"][purpose] != expected:
            raise ValueError(f"deterministic N3 selection mismatch for {purpose}")
        items.extend(
            CacheItem(
                row.utterance_id,
                row.speaker_id,
                purpose,
                row.source_group,
                row.native_path,
                row.native_sha256,
                row.native_samples,
            )
            for row in rows
        )
    result = Allocation(MANIFEST_SHA, ALLOCATION_SHA, DATASET, tuple(items))
    for scope in SCOPES:
        result.for_scope(scope)
    return result


def runtime_record() -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "torchaudio": torchaudio.__version__,
        "numpy": np.__version__,
        "soundfile": sf.__version__,
        "libsndfile": sf.__libsndfile_version__,
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
    }


def code_hashes() -> dict[str, str]:
    from .training_data import sha256_file

    root = Path(__file__).resolve().parents[1]
    files = sorted((root / "vocoroute").glob("*.py"))
    files.extend(
        root / p
        for p in (
            "data/alignment.py",
            "data/audio_io.py",
            "data/invariants.py",
            "data/preprocess.py",
            "vocoders/vocos.py",
        )
    )
    return {p.relative_to(root).as_posix(): sha256_file(p) for p in files}


def producer_record(adapter, *, commit: str | None = None) -> dict:
    from .n3_expert import backbone_hashes

    sources = code_hashes()
    return {
        "mode": "record" if commit else "synthetic",
        "commit": commit,
        "runtime": runtime_record(),
        "sources": sources,
        "code_sha256": digest(canonical_json(sources)),
        "backbone": backbone_hashes(adapter),
    }


def _validate_producer(producer: dict) -> None:
    sources = producer["sources"]
    backbone = producer["backbone"]
    mode, commit = producer["mode"], producer["commit"]
    if (
        set(producer) != {"mode", "commit", "runtime", "sources", "code_sha256", "backbone"}
        or mode not in ("record", "synthetic")
        or (mode == "record" and re.fullmatch(r"[0-9a-f]{40}", commit or "") is None)
        or (mode == "synthetic" and commit is not None)
        or not sources
        or not all(is_sha256(value) for value in sources.values())
        or producer["code_sha256"] != digest(canonical_json(sources))
        or set(backbone) != {"parameters", "buffers"}
        or not all(is_sha256(value) for value in backbone.values())
        or not producer["runtime"]
    ):
        raise ValueError("invalid cache producer provenance")


def identity(allocation: Allocation, scope: str) -> dict:
    # Lists avoid container-type differences when validating the stored JSON.
    import json

    return {
        "manifest_sha256": allocation.manifest_sha256,
        "allocation_sha256": allocation.allocation_sha256,
        "dataset": allocation.dataset,
        "scope": scope,
        "model": {
            "id": MODEL_ID,
            "revision": REVISION,
            "release": VOCOS_RELEASE,
            "files": {name: list(pin) for name, pin in FILES.items()},
        },
        "resampler": json.loads(json.dumps(asdict(VOCOS_RESAMPLER))),
        "frontend": {
            "native_rate": NATIVE_RATE,
            "rate": SAMPLE_RATE,
            "fft": FFT,
            "hop": HOP,
            "center": True,
            "padding": "reflect",
            "window": "periodic_hann",
        },
    }


def _inventory(root: Path, expected: set[str]) -> None:
    if not root.is_dir() or root.is_symlink():
        raise ValueError("cache or source must be a real directory")
    actual = set()
    for path in root.rglob("*"):
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("cache or source inventory contains a link outside its contract")
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    if actual != expected:
        raise ValueError(
            f"unexpected inventory: {len(expected - actual)} missing, "
            f"{len(actual - expected)} extra"
        )


def _bytes(path: Path, maximum: int, sha: str) -> bytes:
    with path.open("rb") as stream:
        raw = stream.read(maximum + 1)
    if len(raw) > maximum or digest(raw) != sha:
        raise ValueError(f"artifact byte identity mismatch: {path.name}")
    return raw


def _array(raw: bytes, dtype: np.dtype, shape: tuple) -> np.ndarray:
    stream = io.BytesIO(raw)
    # Validate header before allocation. A pinned but malformed header must
    # still be unable to request an unbounded read.
    if np.lib.format.read_magic(stream) != (1, 0):
        raise ValueError("N3 cache requires NPY version 1")
    actual_shape, fortran, actual_dtype = np.lib.format.read_array_header_1_0(stream)
    if actual_shape != shape or actual_dtype != dtype or fortran:
        raise ValueError("cache array shape, dtype or layout mismatch")
    block = stream.read()
    if len(block) != dtype.itemsize * int(np.prod(shape)):
        raise ValueError("cache array byte count mismatch")
    data = np.frombuffer(block, dtype=dtype).reshape(shape).copy()
    if not np.isfinite(data).all():
        raise ValueError("nonfinite cache array")
    return data


def _payloads(item: CacheItem) -> dict:
    return {
        "spectrum": (f"{item.uid}.spectrum.npy", np.dtype("<c8"), (513, item.frames)),
        "reference": (f"{item.uid}.reference.npy", np.dtype("<f4"), (item.samples,)),
    }


class Example(NamedTuple):
    spectrum: torch.Tensor
    target: torch.Tensor


def write_cache(
    output: Path,
    allocation: Allocation,
    scope: str,
    records,
    *,
    producer: dict,
) -> str:
    """Write at most one record in memory, completing the seal last."""
    items = allocation.for_scope(scope)
    _validate_producer(producer)
    if producer["mode"] == "record" and allocation.allocation_sha256 != ALLOCATION_SHA:
        raise ValueError("recorded cache requires the independently approved allocation")
    output.mkdir(parents=True, exist_ok=False)
    manifest_rows = {}
    for uid, spectrum, reference in records:
        if uid not in items or uid in manifest_rows:
            raise ValueError("cache producer emitted an extra or duplicate UID")
        item = items[uid]
        payloads = {}
        for (kind, (name, dtype, shape)), value in zip(
            _payloads(item).items(),
            (spectrum, reference),
            strict=True,
        ):
            if value.dtype != dtype or value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"invalid produced {kind} for {uid}")
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, np.ascontiguousarray(value), version=(1, 0))
            raw = buffer.getvalue()
            (output / name).write_bytes(raw)
            payloads[kind] = {
                "sha256": digest(raw),
                "bytes": len(raw),
                "path": name,
                "dtype": dtype.str,
                "shape": list(shape),
            }
        manifest_rows[uid] = {
            "source": asdict(item),
            "frames": item.frames,
            "reference_samples": item.samples,
            "supported_samples": item.supported_samples,
            "payloads": payloads,
        }
    if manifest_rows.keys() != items.keys():
        raise ValueError("cache producer left missing records")
    return write_json(
        output / "cache.json",
        {
            "schema": CACHE_SCHEMA,
            "identity": identity(allocation, scope),
            "producer": producer,
            "records": manifest_rows,
        },
    )


class Cache:
    """An externally pinned, role-specific cache whose arrays are verified as read."""

    def __init__(
        self,
        root: Path,
        pin: str,
        allocation: Allocation,
        scope: str,
        *,
        fit_only=False,
        before_read=None,
    ):
        if fit_only and scope != "train-dev":
            raise ValueError("TRAIN-only reads require the fit/selection cache")
        self.root = root
        self.pin = pin
        self.scope = scope
        self.fit_only = fit_only
        self.items = allocation.for_scope(scope)
        expected = {entry[0] for item in self.items.values() for entry in _payloads(item).values()}
        _inventory(root, expected | {"cache.json"})
        document = parse_json(_bytes(root / "cache.json", 4 * 1024**2, pin))
        if (
            set(document) != {"schema", "identity", "producer", "records"}
            or document["schema"] != CACHE_SCHEMA
            or document["identity"] != identity(allocation, scope)
            or document["records"].keys() != self.items.keys()
        ):
            raise ValueError("cache scope, identity or release mismatch")
        self.identity = document["identity"]
        self.producer = document["producer"]
        _validate_producer(self.producer)
        if self.producer["mode"] == "record" and allocation.allocation_sha256 != ALLOCATION_SHA:
            raise ValueError("recorded cache requires the independently approved allocation")
        self.records = document["records"]
        for uid, item in self.items.items():
            if not fit_only or item.purpose == FIT:
                if before_read is not None:
                    before_read()
                self.load(uid)

    def load(self, uid: str) -> Example:
        item = self.items[uid]
        if self.fit_only and item.purpose != FIT:
            raise ValueError("TRAIN-only cache reader refuses DEV payloads")
        row = self.records[uid]
        if (
            row["source"] != asdict(item)
            or row["frames"] != item.frames
            or row["reference_samples"] != item.samples
            or row["supported_samples"] != item.supported_samples
            or set(row["payloads"]) != {"spectrum", "reference"}
        ):
            raise ValueError(f"cache provenance or support mismatch: {uid}")
        arrays = []
        for kind, (name, dtype, shape) in _payloads(item).items():
            entry = row["payloads"][kind]
            path = self.root / name
            cap = dtype.itemsize * int(np.prod(shape)) + 4096
            if (
                entry["path"] != name
                or entry["dtype"] != dtype.str
                or entry["shape"] != list(shape)
                or path.is_symlink()
                or not path.resolve().is_relative_to(self.root.resolve())
            ):
                raise ValueError("unexpected cache payload path")
            raw = _bytes(path, cap, entry["sha256"])
            if len(raw) != entry["bytes"]:
                raise ValueError("cache payload size disagrees with its receipt")
            arrays.append(_array(raw, dtype, shape))
        spectrum, reference = arrays
        return Example(torch.from_numpy(spectrum)[None], batch(reference[: item.supported_samples]))


def prepare_native_cache(
    allocation: Allocation,
    scope: str,
    native: Path,
    output: Path,
    adapter,
    *,
    producer: dict,
) -> str:
    """Future offline CPU entry point. The projection directory holds only scoped FLACs."""
    items = allocation.for_scope(scope)
    if output.resolve().is_relative_to(native.resolve()):
        raise ValueError("cache output must be separate from its native input")
    _inventory(native, {item.source_path for item in items.values()})

    @torch.no_grad()
    def sample(item):
        raw = _bytes(
            native / item.source_path, 2 * item.native_samples + 256 * 1024, item.source_sha256
        )
        with sf.SoundFile(io.BytesIO(raw)) as source:
            if (
                source.format,
                source.subtype,
                source.channels,
                source.samplerate,
                source.frames,
            ) != (
                "FLAC",
                "PCM_16",
                1,
                NATIVE_RATE,
                item.native_samples,
            ):
                raise ValueError(f"unexpected native audio header: {item.uid}")
            waveform = source.read(dtype="float32")
        reference = resample_with_spec(waveform, NATIVE_RATE, SAMPLE_RATE, VOCOS_RESAMPLER)
        report = verify_native_parity(adapter, batch(reference))
        prediction = adapter(batch(reference))
        if report["output_samples"] != item.supported_samples:
            raise ValueError("Vocos output has unexpected native sample support")
        return item.uid, prediction.spectrum[0].numpy(), reference

    return write_cache(
        output,
        allocation,
        scope,
        (sample(item) for item in items.values()),
        producer=producer,
    )
