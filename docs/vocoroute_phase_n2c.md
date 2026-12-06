# Phase N2C.1 frozen Vocos CPU feasibility

This development protocol compares the original VCTK reference, the selected
N2B.5 epoch-4 backbone, and frozen official Vocos using the twenty approved DEV
recordings. Training and optimizer updates are outside the phase. The recorded
N2B.5 source is `a246c7068e3add59bb79a44d8ce9f5997e92f559`. New local evidence
records the actual adapter and evaluator source digests. The historical
forensic adapter, manifests, audio, and selection rules keep their own provenance.

## Model and native parity

Use Vocos 0.1.0 and `charactr/vocos-mel-24khz` revision
`0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21`. Use only the verified 461-byte
configuration and 54,365,991-byte weight file. `vocos_adapter.py` pins both
file digests, allowlists all classes and arguments, and uses strict state
matching with `weights_only=True` on CPU. The released feature extractor,
backbone, linear head and centered synthesis are reused. The head computation
exposes unprojected complex DC and Nyquist. The native centered reflection-padded
frontend uses a periodic Hann window of length 1,024, hop 256, and 100 HTK mel
magnitude bands at 24 kHz. The iSTFT returns `256 * floor(input_samples / 256)`
samples. All model comparisons and timing use `K=0`.

On the same runtime, capture the spectrum passed into the official iSTFT for
both forward and decode. Verify exact spectrum and waveform equality, the
original endpoint values, one synthesis call, and no routing or expert calls.
Synthetic tests cover silence, impulse, sinusoid, transient, the reflect-padding
limit, exact hops, and partial hops. The real DEV loop checks the same parity
before scoring each recording.

## Data, analysis, and listening

Pin private dataset `sambhavjainsj/vocoroute-vctk092-n2b0-expanded` (13940886,
version 1) and its 22.05-kHz generator manifest. Stage exactly twenty selected
native mono PCM16 FLACs and twenty matching prepared WAVs, plus the pinned
manifest, resampling receipt, license, and a targeted transfer receipt. The
loader verifies the complete staging inventory, file digests, headers, unique
source groups, and two DEV recordings per speaker. The declared primary list
is the first recording of each approved speaker pair, including all three
previously assessed examples. Its receipt is written before inference.

The native 24-kHz release resamples the verified 48-kHz FLAC directly with the
historically approved TorchAudio Kaiser settings. Its independent manifest
records native and prepared hashes, source identities, and lengths. Float32
outputs and native-rate references retain original gains and full bandwidth.
The common comparison uses the pinned direct 24-to-22.05-kHz conversion for
Vocos and the existing identical 7.9-kHz passband and 8-kHz stopband filter
for all three conditions. Save actual native, converted, common, and trimmed
lengths. A prefix starts at sample zero. No measured lags are corrected or
removed from the audit. The existing fixed-delay gate assesses raw, common-rate
pairs. Its status and all lags accompany the diagnostics. Playback exports
require both model alignment gates and PCM16 range checks to pass.

The common STFT metrics use a periodic Hann window, centered zero padding, FFT 1024
and hop 256. Magnitude logs and the reference phase energy mask use the existing
`1e-4` floor. Circular distance is `1 - cos(delta)`. Adjacent time and frequency
pairs are weighted by the smaller reference energy in the pair. Undefined
predicted phase costs one, and coverage is reported separately. Native spectral
consistency compares each model's raw complex prediction with the spectrum
reanalyzed from its own synthesized waveform. For this metric, use effective
real DC and Nyquist and report the first and last two frames separately from the
interior. Native consistency depends on each analysis convention.

If the alignment and PCM16 gates pass, export 60 files for the full panel and
30 copies for the primary panel. Balance conditions in each clip position, keep
keys separate, check gain after quantization, and record every WAV hash and
length. Use the included ratings sheets while keeping the condition key sealed.

## Local commands

Run from the repository root. Use a fresh evaluation or test destination where
one already exists. The installed versions and package licenses are recorded in
the run directory. The offline model path is provided explicitly.

```powershell
$run = 'runs/vocoroute-n2c1'
$python = '..\vocoroute-vocos-env\Scripts\python.exe'
$old = 'runs/vocoroute-n2b5/record-a246c70/gpu-output/training/inference'
$env:PYTHONPATH = (Resolve-Path 'src').Path
$env:HF_HUB_OFFLINE = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:NUMBA_CACHE_DIR = Join-Path (Resolve-Path $run).Path 'numba-cache'
$env:VOCOROUTE_VOCOS_MODEL = (Resolve-Path "$run/official-model").Path
& $python -B -m pip check
& $python -B -m pytest -o addopts= -q -p no:cacheprovider --basetemp "$run/pytest-new" tests/test_vocoroute_n1.py tests/test_vocoroute_vocos_adapter.py tests/test_vocoroute_vocos_feasibility.py
& $python -B -m vocoroute.vocos_feasibility --threads 2 evaluate "$run/approved-dev" "$run/official-model" $old "$run/evaluation"
& $python -B -m vocoroute.vocos_feasibility --threads 2 benchmark n2b5 "$run/evaluation/native" $old "$run/benchmark-n2b5.json"
& $python -B -m vocoroute.vocos_feasibility --threads 2 benchmark vocos "$run/evaluation/native" "$run/official-model" "$run/benchmark-vocos.json"
```

The benchmark starts a fresh process per model. It times the first complete
batch-one waveform-to-waveform inference after model load and then takes three
measurements per utterance after two warm-ups. Real-time factor uses native
input duration. File access, checkpoint load and playback processing are
outside the inference timer. Peak resident memory is for the whole process.

## Local verification on December 4, 2026

The exact native parity checks passed on all 20 approved recordings and the
synthetic fixtures. The adapter preserved all 13,908 nonzero imaginary DC and
Nyquist values in the DEV sample. `K=0` made one iSTFT call per path and zero
expert calls. The separate expert probe used 33 captured frames, 48 candidate
tiles, and selected IDs 0 and 47. One expert call consumed `[2, 8, 28, 48]`.
All-tile versus dense maximum differences were `1.20e-7` in the spectrum and
`9.31e-10` in the waveform. The fixed-denominator overlap check differed by
`6.66e-8`. The input and raw endpoints stayed exact. The gradients were finite.

The common-rate gate passed for Vocos with a modal envelope lag of zero. N2B.5
failed at +18 samples on 2 of 20 recordings. Observed envelope lags ranged from
-138 to +115 samples for N2B.5. The existing gate requires a zero modal lag.
The varied observations do not establish a uniform +18-sample offset. Keep
the raw and unshifted diagnostic results. The three-condition listening panels
remain blocked by this gate. No clipping or nonfinite samples were measured.

On the unshifted common-rate comparisons, mean spectral convergence was
0.392673 for N2B.5 and 0.191409 for Vocos. Vocos also had lower linear and log
magnitude errors and lower time and frequency phase-difference errors on all
20 recordings. Mean waveform MAE was 0.027257 for N2B.5 and 0.028328 for Vocos.
These diagnostics do not establish perceptual quality. The complete values,
lengths, lags, speakers, and hashes are in the local evaluation artifacts.

With two Torch threads on the Intel Core i5-12500H, warmed median latency was
30.08 ms for N2B.5 and 251.96 ms for Vocos. Aggregate input-duration real-time
factors were 0.00878 and 0.07310. The parameter counts verified at load were
566,144 and 13,531,650, respectively. All 80 native float32 arrays were re-read
and verified against their hashes and exact shapes. The focused CPU suite
passed 56 tests. The broader Torch-free project regression reported 1,073
passed, 18 skipped, one expected failure, and two failures from the legacy
generated-notebook CRLF/LF byte comparisons. Both are documented Windows
baseline failures. Ruff passed on `src` and `tests`. Repository-wide Ruff
reported the existing 11 findings in the generated historical notebook.

## Proposed bounded oracle diagnostic

After separate approval, freeze four DEV recordings before reviewing this
diagnostic. Compare frozen Vocos with phase-only, log-magnitude-only, and joint
reference-assisted corrections using a native-rate reference at the same
supported length. Use the existing bounds of `±pi/4` and `±0.35`, leave both
endpoints intact, and use the same blend normalization and iSTFT. For each
candidate patch, derive the ideal bounded correction from target versus base
phase and log magnitude, with a predefined low-energy mask. Retain the actual
waveform metric as the primary outcome because projected spectra can change
both magnitude and phase.

Use at most sixteen energy-ranked candidate patches per utterance with
`K = 1` and `K = 4`. Compare oracle selection against fixed energy and seeded
random placement at equal budgets, and check one adjacent and one distant
patch pair for nonadditive benefit. Also measure the full-grid bounded
correction as a diagnostic for representational headroom. A favorable oracle
result has reference access. Establishing learnable improvement would require a
local expert fitted on TRAIN-only data and tested on frozen DEV. Establishing
router benefit would require equal-budget comparisons using predicted utility
and timed sparse execution. This phase executes none of the oracle or fitting
stages.
