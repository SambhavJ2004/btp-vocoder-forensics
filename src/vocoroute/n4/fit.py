"""Sole optimizer path for the 577-parameter router and its pinned serialization."""

import hashlib
import io
import json
from pathlib import Path

import torch

from .inference import EXPERT_WEIGHTS
from .router import ROUTER_PARAMETERS, BenefitRouter
from .utility import OBJECTIVE

LABEL_SCHEMA = "vocoroute-n4.1-labels-v1"
ROUTER_SCHEMA = "vocoroute-n4.1-router-v1"
MAX_ROUTER_BYTES = 64 * 1024


def fit_router(document: dict, *, steps: int = 200, seed: int = 20260907):
    if (
        document["schema"] != LABEL_SCHEMA
        or document["role"] not in ("synthetic", "fit")
        or document["objective"] != OBJECTIVE
        or document["expert_weights_sha256"] != EXPERT_WEIGHTS
        or type(steps) is not int
        or not 1 <= steps <= 1000
    ):
        raise ValueError(
            "router fitting accepts only TRAIN or synthetic labels from the pinned protocol"
        )
    sets = document["records"]
    identities = [(row["uid"], item["tile"]) for row in sets for item in row["patches"]]
    if len(sets) != len({row["uid"] for row in sets}) or len(identities) != len(set(identities)):
        raise ValueError("duplicate router training identity")
    if any(row["role"] != document["role"] for row in sets):
        raise ValueError("mixed or non-TRAIN router labels")
    patches = [item for row in sets for item in row["patches"]]
    features = torch.tensor([item["features"] for item in patches], dtype=torch.float32)
    utility = torch.tensor([item["utility"] for item in patches], dtype=torch.float32)
    if (
        features.ndim != 2
        or features.shape[1] != 16
        or len(features) < 2
        or not features.isfinite().all()
        or not utility.isfinite().all()
    ):
        raise ValueError("invalid descriptor or signed utility")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = BenefitRouter()
    if sum(p.numel() for p in model.parameters()) != ROUTER_PARAMETERS:
        raise ValueError("unexpected router parameter count")
    model.center.copy_(features.mean(dim=0))
    model.scale.copy_(features.std(dim=0, unbiased=False).clamp_min(1e-4))
    model.utility_scale.copy_(utility.square().mean().sqrt().clamp_min(1e-8))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, foreach=False, fused=False)

    def mse():
        return ((model(features) - utility) / model.utility_scale).square().mean()

    initial = float(mse().detach())
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = mse()
        if not loss.isfinite():
            raise ValueError("nonfinite router training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
    final = float(mse().detach())
    if not torch.isfinite(mse()):
        raise ValueError("nonfinite router parameters")
    labels_sha256 = hashlib.sha256(
        json.dumps(document, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    metrics = {
        "initial_scaled_mse": initial,
        "final_scaled_mse": final,
        "seed": seed,
        "steps": steps,
        "patches": len(patches),
        "recordings": len(sets),
        "label_origin": document["role"],
        "labels_sha256": labels_sha256,
        "expert_weights_sha256": EXPERT_WEIGHTS,
        "objective": OBJECTIVE,
    }
    if document["role"] == "fit":
        metrics.update(
            cache_sha256=document.get("cache_sha256"), plan_sha256=document.get("plan_sha256")
        )
    return model.eval().requires_grad_(False), metrics


def save_router(path: Path, model: BenefitRouter, metrics: dict) -> str:
    buffer = io.BytesIO()
    torch.save({"schema": ROUTER_SCHEMA, "state": model.state_dict(), "metrics": metrics}, buffer)
    raw = buffer.getvalue()
    if len(raw) > MAX_ROUTER_BYTES:
        raise ValueError("router checkpoint exceeds its size bound")
    with path.open("xb") as out:
        out.write(raw)
    return hashlib.sha256(raw).hexdigest()


def load_router(path: Path, sha256: str):
    with path.open("rb") as stream:
        raw = stream.read(MAX_ROUTER_BYTES + 1)
    if len(raw) > MAX_ROUTER_BYTES or hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("router checkpoint SHA-256 mismatch")
    payload = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    if (
        payload["schema"] != ROUTER_SCHEMA
        or payload["metrics"]["label_origin"] not in ("synthetic", "fit")
        or payload["metrics"]["expert_weights_sha256"] != EXPERT_WEIGHTS
        or payload["metrics"]["objective"] != OBJECTIVE
    ):
        raise ValueError("unknown router checkpoint provenance")
    with torch.random.fork_rng(devices=[]):
        model = BenefitRouter()
    if any(t.dtype != torch.float32 or not t.isfinite().all() for t in payload["state"].values()):
        raise ValueError("router checkpoint tensors must be finite FP32")
    model.load_state_dict(payload["state"], strict=True)
    if (model.scale <= 0).any() or model.utility_scale <= 0:
        raise ValueError("router checkpoint has invalid scaling")
    return model.eval().requires_grad_(False), payload["metrics"]
