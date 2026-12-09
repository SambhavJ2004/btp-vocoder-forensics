"""Loopback-only VocoRoute-P demonstrator with a native WAV input."""

import argparse
import base64
import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import soundfile as sf
import torch
from torch.nn.functional import adaptive_avg_pool2d

from ..refinement import FREQ_CORE, FREQ_TILES, TIME_CORE, patch_count
from ..vocos_adapter import SAMPLE_RATE
from .experiment import fixture
from .fit import load_router
from .inference import load_frozen, render
from .utility import Reconstruction

MAX_UPLOAD = 2 * 1024 * 1024


def input_wave(body: bytes, sample: int) -> torch.Tensor:
    if not body:
        if not 0 <= sample <= 2:
            raise ValueError("unknown synthetic sample")
        return fixture(sample)
    with sf.SoundFile(io.BytesIO(body)) as audio:
        if (
            audio.format not in ("WAV", "WAVEX")
            or audio.samplerate != SAMPLE_RATE
            or audio.channels != 1
            or audio.frames > SAMPLE_RATE * 8
        ):
            raise ValueError("use a mono 24 kHz WAV of at most eight seconds")
        return torch.from_numpy(audio.read(dtype="float32"))[None]


def wav64(wave: torch.Tensor) -> str:
    output = io.BytesIO()
    sf.write(output, wave[0].cpu().numpy(), SAMPLE_RATE, format="WAV", subtype="FLOAT")
    return base64.b64encode(output.getvalue()).decode()


@torch.inference_mode()
def inference_response(adapter, expert, router, modes, body: bytes, params: dict) -> dict:
    mode, k = params.get("mode", ["baseline"])[0], int(params.get("k", ["4"])[0])
    if mode not in modes:
        raise ValueError("routing mode is unavailable")
    source = input_wave(body, int(params.get("sample", ["0"])[0]))
    result = render(
        adapter,
        expert,
        source,
        mode,
        k,
        router=router,
        positive_only=params.get("positive", ["0"])[0] == "1",
    )
    reference = source[:, : result.waveform.shape[-1]]
    frames = result.base.shape[-1]
    stats = Reconstruction(adapter, result.base, reference).score(result.spectrum, result.waveform)
    display = result.base[0, 1:-1].abs().clamp_min(1e-5).log()[None, None]
    display = adaptive_avg_pool2d(display, (96, min(frames, 240)))[0, 0]
    display = ((display + 8) / 12).clamp(0, 1).mul(255).to(torch.uint8).tolist()
    patches = []
    for tile in result.patch_ids[0].tolist():
        t, f = divmod(tile, FREQ_TILES)
        patches.append(
            {
                "id": tile,
                "x": t * TIME_CORE / frames,
                "width": min(TIME_CORE, frames - t * TIME_CORE) / frames,
                "y": f * FREQ_CORE / 511,
                "height": min(FREQ_CORE, 511 - f * FREQ_CORE) / 511,
            }
        )
    return {
        "wave": wav64(result.waveform),
        "latency_ms": result.latency_ms,
        "samples": result.waveform.shape[-1],
        "spectrogram": display,
        "patches": patches,
        "grid_count": patch_count(frames),
        "stats": stats,
        "dense_calls": int(mode == "dense"),
        "sparse_count": len(patches),
    }


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>VocoRoute-P | Routing prototype</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101821;color:#ecf4f4;font:16px system-ui}
main{max-width:980px;margin:48px auto;padding:0 24px}
h1{margin:0;font-size:42px;letter-spacing:-.04em}
p{color:#adbfca;line-height:1.5}fieldset{background:#162330;border:1px solid #334958;
border-radius:12px;padding:18px;display:flex;gap:14px;flex-wrap:wrap;align-items:end}
label{display:grid;gap:6px;font-size:14px}select,input,button{font:inherit;color:inherit;
background:#203442;border:1px solid #526c75;padding:8px;border-radius:6px;max-width:100%}
input[type=number]{width:85px}button{background:#8de1ca;color:#0b2824;font-weight:700;cursor:pointer}
button:disabled{opacity:.5}section{margin:22px 0}h2{font-size:18px}canvas{width:100%;height:260px;
background:#192737;border:1px solid #334958;border-radius:8px;image-rendering:pixelated}
audio{width:100%;max-width:560px}pre{white-space:pre-wrap;color:#cfe1eb;font-size:14px}
#status{min-height:1.5em;color:#8de1ca}small{color:#adbfca}
</style><main>
<h1>VocoRoute-P</h1><p id="origin"></p>
<form id="controls"><fieldset><label>Sample<select id="sample">
<option value="0">Synthetic tone 1</option><option value="1">Synthetic tone 2</option>
<option value="2">Synthetic tone 3</option></select></label>
<label>Or add a mono 24 kHz WAV <input id="file" type="file" accept="audio/wav,.wav"></label>
<label>Mode<select id="mode"><option value="baseline">Frozen Vocos</option>
<option value="dense">Dense expert</option><option value="random">Random patches</option>
<option value="energy">Energy-ranked patches</option>
<option value="learned">Learned benefit</option>
</select></label><label>Patch budget<input id="k" type="number" min="0" value="4" required></label>
<label>Reject nonpositive scores <input id="positive" type="checkbox" disabled></label>
<button>Run inference</button></fieldset></form><p id="status" role="status" aria-live="polite"></p>
<section><h2>Base spectrogram</h2>
<canvas id="plot" width="768" height="260" aria-label="Spectrogram with selected cores"></canvas>
<small>Time runs left to right. Frequency runs low to high. Teal marks selected cores.</small>
</section><section><h2>Generated audio</h2><audio id="audio" controls></audio>
<pre id="result"></pre></section>
<script>
const get = id => document.getElementById(id);
const mode = get('mode'), positive = get('positive'), status = get('status');
mode.onchange = () => {positive.disabled = mode.value !== 'learned';};
fetch('/info').then(r => r.json()).then(r => {
    get('origin').textContent = r.label_origin === 'synthetic'
        ? 'Exploratory frozen expert. Learned routing uses synthetic training labels.'
        : r.label_origin === 'fit' ? 'Exploratory frozen expert with a TRAIN-fitted router.'
        : 'Exploratory frozen expert. Load a router checkpoint to enable learned routing.';
    mode.querySelector('[value=learned]').disabled = !r.label_origin;
});
function draw(matrix, patches) {
    const canvas = get('plot'), ctx = canvas.getContext('2d'), height = matrix.length;
    const grid = document.createElement('canvas');
    grid.width = matrix[0].length;
    grid.height = height;
    const pix = grid.getContext('2d'), img = pix.createImageData(grid.width, height);
    for (let f=0; f<height; f++) for (let t=0; t<grid.width; t++) {
        const p = 4*((height-1-f)*grid.width+t), v=matrix[f][t];
        img.data.set([Math.min(255,12+v),Math.min(255,22+.62*v),Math.min(255,45+.48*v),255],p);
    }
    pix.putImageData(img,0,0);ctx.imageSmoothingEnabled=false;
    ctx.drawImage(grid,0,0,canvas.width,canvas.height);ctx.strokeStyle='#8de1ca';ctx.lineWidth=2;
    for (const p of patches) ctx.strokeRect(p.x*canvas.width,(1-p.y-p.height)*canvas.height,
                                           p.width*canvas.width,p.height*canvas.height);
}
get('controls').onsubmit = async event => {
    event.preventDefault();const button=event.target.querySelector('button');button.disabled=true;
    status.textContent='Running inference…';
    get('audio').removeAttribute('src');
    get('result').textContent='';
    try {
        const params = new URLSearchParams({mode:mode.value,k:get('k').value,
            sample:get('sample').value,
            positive:!positive.disabled && positive.checked ? '1' : '0'});
        const body = get('file').files[0] || new Uint8Array();
        const r = await fetch('/infer?'+params,{method:'POST',body});
        const result=await r.json();if (!r.ok) throw Error(result.error);
        draw(result.spectrogram,result.patches);get('audio').src='data:audio/wav;base64,'+result.wave;
        status.textContent=`${result.latency_ms.toFixed(1)} ms · `
            + `${result.sparse_count} / ${result.grid_count} selected patches · `
            + `${result.dense_calls} dense calls`;
        const metrics=result.stats;
        get('result').textContent=`${result.samples} native samples\nSample-zero input reference\n`
            + `Spectral convergence  ${metrics.sc.toFixed(6)}\n`
            + `Log-magnitude MAE  ${metrics.log_magnitude.toFixed(6)}\n`
            + `Temporal phase error  ${metrics.time.toFixed(6)}\n`
            + `Frequency phase error  ${metrics.frequency.toFixed(6)}\n`
            + `Waveform MAE  ${metrics.waveform_mae.toFixed(6)}\n`
            + `New cap crossings  ${metrics.new_cap_crossings}\n`
            + `PCM16-range excursions  ${metrics.pcm16_out_of_range}`;
    } catch (error) {status.textContent=error.message;} finally {button.disabled=false;}
};
</script></main></html>"""


def create_server(adapter, expert, router=None, metadata=None, port=8765):
    modes = ("baseline", "dense", "random", "energy") + (("learned",) if router is not None else ())

    class Handler(BaseHTTPRequestHandler):
        def send_body(self, status, body, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, value, status=200):
            self.send_body(status, json.dumps(value, allow_nan=False).encode(), "application/json")

        def do_GET(self):
            if self.path == "/":
                self.send_body(200, PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/info":
                self.send_json({"label_origin": metadata["label_origin"] if metadata else None})
            else:
                self.send_error(404)

        def do_POST(self):
            path = urlparse(self.path)
            if path.path != "/infer":
                self.send_error(404)
                return
            allowed = {
                f"http://{host}:{self.server.server_port}" for host in ("127.0.0.1", "localhost")
            }
            if self.headers.get("Origin") not in allowed | {None}:
                self.send_json({"error": "inference is available only from the local demo"}, 403)
                return
            try:
                size = int(self.headers.get("Content-Length", "-1"))
                if not 0 <= size <= MAX_UPLOAD:
                    raise ValueError("missing length or WAV upload exceeds 2 MiB")
                self.connection.settimeout(10)
                body = self.rfile.read(size)
                if len(body) != size:
                    raise ValueError("incomplete WAV upload")
                result = inference_response(
                    adapter, expert, router, modes, body, parse_qs(path.query)
                )
            except (ValueError, RuntimeError, OSError) as exc:
                self.send_json({"error": str(exc)}, 400)
            else:
                self.send_json(result)

    return HTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--expert", type=Path, required=True)
    parser.add_argument("--router", type=Path)
    parser.add_argument("--router-sha256")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if bool(args.router) != bool(args.router_sha256):
        parser.error("--router and --router-sha256 are required together")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    adapter, expert = load_frozen(args.model, args.expert)
    router, metadata = load_router(args.router, args.router_sha256) if args.router else (None, None)
    with create_server(adapter, expert, router, metadata, args.port) as server:
        print(f"VocoRoute-P serving http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
