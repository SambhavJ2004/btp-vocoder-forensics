# N2C.2 Vocos listening and bounded oracle diagnostic

This is a local CPU development experiment on the frozen N2C.1 DEV material.
The three-condition N2C.1 comparison remains PARTIAL. Its alignment decision,
source audio, raw arrays and receipts retain their original hashes. This phase
uses saved Vocos output and frozen model replay on four local DEV examples.

## Two-condition listening

`vocoroute-n2c2-vocos-listening-v1` compares the prepared reference and saved
Vocos reconstruction. It retains the original 20 DEV IDs and 10-ID primary
subset. Each input is checked against the pinned N2C.1 evidence, rate, length,
native release and expected hop-tail loss before listening preparation.

The pair screen uses the existing 50-ms energy envelope at 24 kHz and after
conversion to 22.05 kHz. At each rate, the full-recording lag peak must be
within half of one native Vocos hop in time and the zero-lag correlation must
be at least 0.95. At least three chronological quarters must each contain at
least 1% of the reference energy. Every such quarter must meet the same lag
limit and have a zero-lag correlation of at least 0.90. This screen checks
timing at native and playback rates for every included pair. It preserves
the sample-zero origin and performs no correlation-based shifts. The new
perceptual protocol is separate from the original forensic alignment gate.

The controlled listening files use 22.05 kHz, a common sample-zero prefix,
and the existing 7.9-kHz passband and 8-kHz stopband filter on both conditions.
Their gains are unchanged apart from PCM16 quantization. The separate 24-kHz
full-band primary companion uses float WAV at the original native lengths and
the same balanced order. The original sample arrays are retained for all 20.

The ten primary pairs pass, and each condition appears first five times.
The follow-up export is blocked because `p288_027` and `p308_172` each have
only two active quarters at both rates. The full-recording zero-lag correlations
exceed 0.998 for these pairs. Their active quarters passed, so the failure is
insufficient timing evidence across the recording. All original pair evidence
is retained. A private key and blank ratings sheet accompany each completed
panel. Open the clips folders for blind listening.

## Bounded reference-assisted intervention

The prior N2C.1 report specified four DEV examples without listing IDs. This
phase froze the three earlier assessed examples, `p227_033`, `p250_314`, and
`p308_132`, plus `p257_173`, the first remaining speaker in the primary order.
All four passed both pair screens. Their Vocos spectra are recovered by replay
of the pinned checkpoint. Each replayed waveform exactly matches the saved
native output.

Freeze the 16 candidates per utterance by descending raw Vocos core energy
with ascending tile ID for ties. The single seeded random order, fixed energy
order, nearby and disjoint-support pair IDs, metric and listening conditions
are sealed before evaluating any correction. Use the sample-zero reference
prefix at the native Vocos length. In each selected context, clamp the
reference log-magnitude ratio to ±0.35 and the wrapped phase difference to
±π/4. Both base and target magnitudes must reach `1e-4` to contribute. Use
the existing 16×32 cores, 20×40 blend, 28×48 halo input, and fixed-denominator
taper. Keep native complex endpoints and the official iSTFT. The all-candidate
zero correction reproduces the base spectrum and waveform exactly.

Isolated utility is waveform MAE before minus after on the exact time
support of the edited iSTFT frames, including the Hann support. All samples
outside that interval remain exact. The budgeted comparison reports whole
waveform MAE reduction for actual K=1 and K=4 synthesis. Rank candidates by
isolated signed utility, using ascending tile ID for ties. For interactions,
subtract the sum of isolated **whole-waveform** MAE reductions from the
measured joint reduction. Log magnitude, linear magnitude, convergence,
circular phase, phase differences and consistency use native reanalysis.

## Verification and findings

All 192 signed interventions were positive within this preregistered,
high-energy pool. Mean whole-utterance MAE was 0.026051 for the base. With
K=4 oracle ranking it was 0.021901 for phase, 0.025510 for magnitude, and
0.021591 for joint correction. Joint correction reduced absolute circular
phase error from 0.987818 to 0.707275. It increased spectral convergence
error from 0.217787 to 0.236972, and both phase-difference errors increased.
The tabulated outputs had zero PCM16 out-of-range samples, nonfinite
samples, nonfinite spectrum bins, or new bins above the Vocos cap. The
largest raw magnitude was 81.793. The K=4 joint oracle ranked improvement
exceeded the energy control by 0.000039 mean MAE. Its gain versus random
was 0.003349. Nearby pair interactions had both signs, and disjoint time
supports were additive to floating-point precision.

The oracle pack has four native full-band conditions per utterance, for 16
WAVs. The condition key labels each edited condition as reference-assisted.
It uses the predeclared K=4 oracle-ranked phase, magnitude, and joint
conditions with the unmodified Vocos control. Replay after source lint fixes
reproduced all metrics, table hashes, and float32 audio samples. Float WAV
containers include a libsndfile PEAK timestamp, so each export has its own
file hashes. No model optimizer steps were run.

These four DEV recordings support a bounded reference-assisted phase
headroom result. The candidate cap, coefficient clamps and single-tile ranking
define the tested intervention and leave other possible corrections open.
A next expert experiment can start with phase-only fitting on separate approved
TRAIN data and energy-based dispatch. Any gain should survive independent
listening, reconstruction checks, and an equal-budget energy control before
allocating work to a learned router.

## Local commands

Use fresh output directories and the installed isolated CPU environment.
The native-primary companion can point to an already verified listening run.
The oracle stage keeps its frozen protocol and outputs together.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:HF_HUB_OFFLINE = '1'
$env:CUDA_VISIBLE_DEVICES = ''
$py = '..\vocoroute-vocos-env\Scripts\python.exe'
$parent = 'runs/vocoroute-n2c1/evaluation'
$run = 'runs/vocoroute-n2c2'
New-Item -Path "$run/numba-cache" -ItemType Directory -Force | Out-Null
$env:NUMBA_CACHE_DIR = (Resolve-Path "$run/numba-cache").Path
& $py -B -m vocoroute.vocos_listening $parent "$run/vocos-listening"
& $py -B -m vocoroute.vocos_listening $parent "$run/vocos-listening/native-primary" --native-primary-from "$run/vocos-listening"
& $py -B -m vocoroute.vocos_headroom $parent "$run/vocos-listening" 'runs/vocoroute-n2c1/official-model' "$run/headroom-verified"
```

The focused CPU suite passed 60 cases across N1, the pinned Vocos adapter,
N2C.1 feasibility, and N2C.2. Use the explicit local model pin and a unique
pytest scratch path to reproduce it. The separate project regression uses
the Torch-free project environment to avoid optimizer-step tests.
That regression had 1,069 passes, 21 skips, one expected failure, and four
documented Windows baseline failures. Two involved CRLF/LF notebook byte
comparisons and two involved denied directory junctions. Ruff passed on
`src` and `tests`. Repository-wide Ruff reported the 11 existing notebook
findings.

```powershell
$env:VOCOROUTE_VOCOS_MODEL = (Resolve-Path 'runs/vocoroute-n2c1/official-model').Path
$base = "$run/pytest-focused-$([guid]::NewGuid().ToString('N'))"
& $py -B -m pytest -o addopts= -q -p no:cacheprovider --basetemp $base tests/test_vocoroute_n1.py tests/test_vocoroute_vocos_adapter.py tests/test_vocoroute_vocos_feasibility.py tests/test_vocoroute_n2c2.py
$base = "$run/pytest-project-$([guid]::NewGuid().ToString('N'))"
& '.venv\Scripts\python.exe' -B -m pytest -o addopts= -q -p no:cacheprovider --basetemp $base
& '.venv\Scripts\python.exe' -B -m ruff check --no-cache src tests
```
