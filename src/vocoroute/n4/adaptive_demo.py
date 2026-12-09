"""N4.3 side-by-side loopback demo for a verified baseline-safe TRAIN checkpoint."""

import argparse
import hashlib
import html
import json
import re
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch

from . import demo
from .baseline_safe import SCHEMA, signal_safe
from .experiment import CACHE_SEAL
from .fit import load_router
from .inference import load_frozen


def comparison_page(page: str, menus=()) -> str:
    replacements = {
        '<section><h2>Generated audio</h2><audio id="audio" controls></audio>': (
            '<section><h2>Playback</h2><div class="comparison">'
            '<div><h3>Frozen Vocos</h3><audio id="baseline-audio" controls></audio></div>'
            '<div><h3>Selected mode</h3><audio id="audio" controls></audio></div></div>'
        ),
        "get('audio').removeAttribute('src');": (
            "get('audio').removeAttribute('src'); get('baseline-audio').removeAttribute('src');"
        ),
        "const metrics=result.stats;": """const comparisonParams = new URLSearchParams(params);
        comparisonParams.set('mode','baseline'); comparisonParams.set('k','0');
        comparisonParams.set('positive','0');
        const referenceReply = await fetch('/infer?'+comparisonParams,{method:'POST',body});
        const baseline = await referenceReply.json();
        if (!referenceReply.ok) throw Error(baseline.error);
        get('baseline-audio').src='data:audio/wav;base64,'+baseline.wave;
        const metrics=result.stats;
        const utility=baseline.stats.loss-metrics.loss;
        status.textContent += ` · requested K=${get('k').value} in sparse modes`
            + ` · frozen Vocos ${baseline.latency_ms.toFixed(1)} ms`;
        """,
        "Waveform MAE  ${metrics.waveform_mae.toFixed(6)}": (
            "Objective  ${baseline.stats.loss.toFixed(6)} → ${metrics.loss.toFixed(6)}\n"
            "Signed benefit  ${utility.toExponential(4)}\n"
            "Waveform MAE  ${baseline.stats.waveform_mae.toFixed(6)}"
            " → ${metrics.waveform_mae.toFixed(6)}"
        ),
        "Reject nonpositive scores": "Adaptive mode · positive scores only",
        "Exploratory frozen expert with a TRAIN-fitted router.": (
            "Exploratory frozen expert with an N4.3 baseline-safe TRAIN-fitted router."
        ),
        "</style>": (
            ".comparison{display:grid;"
            "grid-template-columns:repeat(auto-fit,minmax(245px,1fr));gap:18px}"
            ".comparison h3{font-size:15px;font-weight:600;margin:0 0 8px}</style>"
        ),
    }
    if menus:
        token = '<option value="0">Synthetic tone 1</option>'
        options = "".join(
            f'<option value="{index}">{html.escape(name)}</option>' for index, name in menus
        )
        replacements[token] = options + token
    for old, new in replacements.items():
        if page.count(old) != 1:
            raise ValueError("adaptive demo page hook is incompatible with the existing dashboard")
        page = page.replace(old, new)
    return page


def approved_samples(manifest: Path | None):
    wavs, menus = {}, []
    if manifest is None:
        return wavs, menus
    data = json.loads(manifest.read_bytes())
    if data["source_cache_seal"] != CACHE_SEAL or data["source_cache"]["id"] != 150042560:
        raise ValueError("approved demo samples must come from the existing sealed fit cache")
    for index, row in enumerate(data["samples"], 3):
        uid = row["uid"]
        if (
            not re.fullmatch(r"p\d{3}_\d{3}", uid)
            or row["wav"] != uid + ".wav"
            or row["purpose"] not in ("fit", "select")
        ):
            raise ValueError("invalid approved demo sample identity")
        raw = (manifest.parent / row["wav"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["wav_sha256"]:
            raise ValueError("approved demo sample digest changed")
        wavs[index] = raw
        menus.append((index, f"{uid} · {row['duration_seconds']:.1f} s"))
    return wavs, menus


@contextmanager
def create_server(adapter, expert, router, meta, wavs, menus, port):
    original_input, original_response = demo.input_wave, demo.inference_response

    def input_wave(body, sample):
        return (
            original_input(wavs[sample], 0)
            if not body and sample in wavs
            else original_input(body, sample)
        )

    def inference_response(*args):
        response = original_response(*args)
        if not signal_safe(response["stats"]):
            raise ValueError("unsafe output; playback rejected without clipping")
        return response

    with (
        patch.object(demo, "PAGE", comparison_page(demo.PAGE, menus)),
        patch.object(demo, "input_wave", input_wave),
        patch.object(demo, "inference_response", inference_response),
        demo.create_server(adapter, expert, router, meta, port=port) as server,
    ):
        yield server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "expert", "router"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--router-sha256", required=True)
    parser.add_argument("--demo-samples", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    adapter, expert = load_frozen(args.model, args.expert)
    router, meta = load_router(args.router, args.router_sha256)
    if meta["label_origin"] != "fit" or meta.get("admission_schema") != SCHEMA:
        raise ValueError("adaptive demo requires the N4.3 TRAIN-fitted router")
    wavs, menus = approved_samples(args.demo_samples)
    with create_server(adapter, expert, router, meta, wavs, menus, args.port) as server:
        print(f"VocoRoute-P serving http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
