"""Run a future, separately approved synthetic-only N3 CUDA correctness diagnostic."""

import argparse
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

from vocoroute.n3_data import runtime_record
from vocoroute.n3_expert import EXPERT_PARAMETERS, _tensor_hash, backbone_hashes, check_backbone
from vocoroute.n3_train import (
    ALLOCATED_LIMIT,
    ARMS,
    MAX_FRAMES,
    RESERVED_LIMIT,
    TYPICAL_FRAMES,
    Config,
    Deadline,
)
from vocoroute.n3_workflow import _record_code, gpu_profile
from vocoroute.training_device import training_runtime
from vocoroute.vctk_prepare import write_json
from vocoroute.vocos_adapter import VocosAdapter, load_vocos

INTERNAL_SECONDS = 240
SAVE_SECONDS = 30
EXTERNAL_SECONDS = 300
PLANNING_CHARGE_SECONDS = 360
EXPECTED_PYTHON = "3.13.16"
EXPECTED_DRIVER = "580.178.04"
EXPECTED_PACKAGES = {
    "torch": "2.11.0+cu130",
    "torchaudio": "2.11.0+cu130",
    "vocos": "0.1.0",
    "encodec": "0.1.1",
    "pyloudnorm": "0.2.0",
}
FROZEN = {
    "parameters": "245419b343baf8ec5fc2c78b7cb20caafdc102898bfe3f4f32c1734b610330ce",
    "buffers": "92f96bcf4b9e577e4228a864398e838109c1cc4963df49ba1b32a136f3744224",
}


def _capture_step(optimizer, trace):
    params = [p for group in optimizer.param_groups for p in group["params"]]
    gradients = [p.grad for p in params]
    if (
        not isinstance(optimizer, torch.optim.AdamW)
        or sum(p.numel() for p in params) != EXPERT_PARAMETERS
        or any(g is None or not g.isfinite().all() for g in gradients)
        or not any(g.count_nonzero() for g in gradients)
        or not all(p.isfinite().all() for p in params)
    ):
        raise ValueError("synthetic AdamW step had invalid expert parameters or gradients")
    trace.append(
        {
            "parameters": _tensor_hash((str(i), p) for i, p in enumerate(params)),
            "gradients_after_clipping": _tensor_hash((str(i), g) for i, g in enumerate(gradients)),
            "adamw_state": _tensor_hash(
                (f"{i}.{name}", value)
                for i, param in enumerate(params)
                for name, value in optimizer.state[param].items()
            ),
        }
    )


def _probe(adapter, device, output, deadline, evidence):
    trace = evidence["optimizer_steps"] = []
    handle = register_optimizer_step_post_hook(
        lambda optimizer, *_: _capture_step(optimizer, trace)
    )
    try:
        # These cardinalities only size the existing synthetic checkpoint-I/O probe.
        profile = gpu_profile(adapter, device, output, deadline, Config(), fit=500, dev=100)
    finally:
        handle.remove()
    evidence["profile"] = profile
    layout = [
        (frames, arm) for frames in (TYPICAL_FRAMES, MAX_FRAMES) for _ in range(4) for arm in ARMS
    ]
    if len(trace) != len(layout):
        raise ValueError("unexpected number of synthetic AdamW steps")
    for entry, (frames, arm) in zip(trace, layout, strict=True):
        entry.update(frames=frames, arm=arm)
    if not (
        0 < profile["peak_allocated"] <= ALLOCATED_LIMIT
        and profile["peak_allocated"] <= profile["peak_reserved"] <= RESERVED_LIMIT
    ):
        raise ValueError("synthetic probe exceeded the recorded memory limits")
    check_backbone(adapter, FROZEN)


def run(args, evidence):
    started = args.job_started_monotonic
    if not 0 <= started <= time.monotonic():
        raise ValueError("pass the original notebook-entry monotonic timestamp")
    deadline = Deadline(started, INTERNAL_SECONDS, SAVE_SECONDS)
    deadline.require("synthetic RECORD and runtime verification")
    _record_code(args.commit, args.code_sha256)
    packages = {name: version(name) for name in EXPECTED_PACKAGES}
    if platform.python_version() != EXPECTED_PYTHON or packages != EXPECTED_PACKAGES:
        raise ValueError("synthetic diagnostic needs the version 3 CUDA runtime and wheel versions")
    if torch.version.cuda != "13.0":
        raise ValueError("synthetic diagnostic requires the version 3 CUDA build")
    gpu_inventory = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,driver_version,memory.total",
            "--format=csv,noheader",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    ).stdout.splitlines()
    gpus = [[field.strip() for field in row.split(",")] for row in gpu_inventory]
    evidence["nvidia_smi"] = gpus
    if [row[:3] for row in gpus] != [[str(i), "Tesla T4", EXPECTED_DRIVER] for i in range(2)]:
        raise ValueError("synthetic diagnostic requires the version 3 GPU model and driver")
    evidence["package_versions"] = packages
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with training_runtime("cuda") as device:
        visible = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if (
            len(visible) != 2
            or not all("T4" in name for name in visible)
            or torch.cuda.current_device() != 0
        ):
            raise ValueError("expected the same T4 x2 allocation with CUDA device 0 selected")
        evidence.update(runtime=runtime_record(), visible_gpus=visible, selected_device=str(device))
        deadline.require("synthetic Vocos initialization")
        adapter = VocosAdapter(load_vocos(args.model))
        check_backbone(adapter, FROZEN)
        with torch.no_grad():
            adapter.to(device).eval()
        if any(tensor.is_inference() for tensor in (*adapter.parameters(), *adapter.buffers())):
            raise ValueError("synthetic Vocos parameters or buffers are inference tensors")
        reports = evidence["repeats"] = []
        for _ in range(2):
            deadline.require(
                "full synthetic probe", max((r["elapsed_seconds"] for r in reports), default=5.0)
            )
            attempt = {}
            reports.append(attempt)
            before = time.monotonic()
            _probe(adapter, device, args.output, deadline, attempt)
            attempt["elapsed_seconds"] = time.monotonic() - before
        first, second = reports
        if first["optimizer_steps"] != second["optimizer_steps"]:
            raise ValueError("repeated synthetic optimizer states or gradients differ")
        if first["profile"]["trained_fp32_parity"] != second["profile"]["trained_fp32_parity"]:
            raise ValueError("repeated trained dense/tiled parity measurements differ")
        evidence["frozen_vocos"] = backbone_hashes(adapter)
        evidence["repeat_exact"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--code-sha256", required=True)
    parser.add_argument("--job-started-monotonic", required=True, type=float)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.model.resolve()):
        parser.error("diagnostic output must be separate from the model attachment")
    args.output.mkdir(parents=True, exist_ok=True)
    receipt = args.output / "synthetic-cuda-receipt.json"
    if receipt.exists():
        parser.error("an independent diagnostic receipt already exists; use a fresh output")
    evidence = {
        "schema": "vocoroute-n3.2c1-synthetic-cuda-v1",
        "status": "fail",
        "commit": args.commit,
        "code_sha256": args.code_sha256,
        "internal_seconds": INTERNAL_SECONDS,
        "save_seconds": SAVE_SECONDS,
        "external_seconds": EXTERNAL_SECONDS,
        "planning_charge_seconds": PLANNING_CHARGE_SECONDS,
    }
    try:
        run(args, evidence)
    except (RuntimeError, ValueError, AssertionError, OSError, subprocess.SubprocessError) as error:
        evidence["failure"] = f"{type(error).__name__}: {error}"
        print(evidence["failure"], file=sys.stderr)
    else:
        evidence["status"] = "pass"
    finished = time.monotonic()
    if 0 <= args.job_started_monotonic <= finished:
        evidence["elapsed_seconds"] = finished - args.job_started_monotonic
    write_json(receipt, evidence)
    return 0 if evidence["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
