# VocoRoute-P N3.1 local expert infrastructure

N3.1 implements local synthetic verification and prepares an offline path for
later expert fitting. The historical forensic pipeline, its 18 invariants,
and the N2C listening and oracle results retain their original provenance and
status. The existing Vocos-only listening results support the provisional
frozen baseline. This phase adds no real-speech or perceptual evidence.
The N3.1.1 safeguards below govern future recording and GPU admission.

## Backbone and comparison arms

The released 24 kHz Vocos model has 13,531,650 frozen parameters. The loader
checks the byte count and SHA-256 of both the allowlisted configuration and
the checkpoint before parsing those same byte buffers. The checkpoint uses
`weights_only=True` and strict state loading. Enclosing `.train()` transitions
leave the official child and every descendant in evaluation mode. The expert
optimizers contain no Vocos parameters. Separate hashes cover named parameter
and buffer bytes, shapes and dtypes at start, resume, full audit boundaries
and stop. Per-microbatch checks cover modes, gradient absence and membership.

N2C.2 recorded oracle execution requires independent expected SHA-256s for
both the timing receipt and protocol. The main command takes `--record`,
`--timing-receipt-sha256` and `--timing-protocol-sha256`. A locally generated
unsealed run retains the historical path. The N2C benchmark verifies the
pinned parent receipt and provenance tables, then verifies each approved
input's bytes, dtype, shape and support before timing. It decodes the same
array bytes it hashed. These changes apply to new execution. Historical
receipts continue to identify the source revision that generated them.

| Arm | Forward path |
| --- | --- |
| A | Native Vocos iSTFT of cached raw Vocos spectrum |
| B | Dense 21,098-parameter local expert using the existing eight base-spectrum features, with gain forced to exactly zero |
| C | Same expert and initialization with both gain and phase enabled |

B and C start from the same FP32 state with zero output-head weights and
biases. The expert applies a bounded polar update to the 511 interior
frequency bins and leaves native complex DC and Nyquist intact. The bounds
are ±0.35 log gain and ±π/4 phase. The forward path sees only the predicted
Vocos spectrum and the unchanged native synthesis convention. The loss
receives the target separately. N1's halo, feature canvas, taper and sparse
geometry remain available for dense versus all-tile verification.

## Allocation and cache

The metadata verifier reproduces all 610 selected IDs and their order using
the N3.0 seed, SHA scopes and tie-breaks. The source is dataset `13940886`,
version `1`, expanded generator manifest SHA-256
`ebca098a7c7d29d2defd732cc36fdce743c940fda31b7a2dd54313f9bbd5df40`.
Allocation SHA-256 is
`a31455aaa0cdc4f7ea8d39af59c4de5f452a2b6dbc23aa2fdc427eb251a88db1`.

| Scope | Exact allocation |
| --- | --- |
| TRAIN | 50 each from p374, p265, p323, p293, p234, p302, p326, p266, p312 and p230, in speaker rank order |
| Selection DEV | 10 each from p227, p250, p257, p263, p275, p286, p288, p297, p307 and p308 |
| Listening DEV | p227_184, p250_456, p257_017, p263_281, p275_392, p286_230, p288_219, p297_135, p307_286 and p308_182 |

The two DEV subsets share speakers and use disjoint utterances. TRAIN is
speaker-disjoint from both, and the N2C 20-ID panel is excluded. The future
projector must copy the exact scoped native FLACs, verify the source dataset
version, and retain attribution, license and the source release receipts.
`prepare-cache` accepts that projection directory. It fails on a differing
inventory, source hash, header or expected sample count. It decodes verified
48 kHz mono PCM16 FLAC and applies the pinned TorchAudio Kaiser filter
directly to 24 kHz. The cache producer replays native Vocos parity. The
resampler and Vocos conventions preserve gains and the sample-zero origin.

`vocoroute-n3.1-cache-v1` stores one `complex64 [513,T]` raw spectrum and one
float32 full aligned reference array per ID. The prefix used for losses
contains `256*(T-1)` samples, so the waveform target has exactly the iSTFT
support. The centered 1,024-point Hann frontend uses reflect padding and
hop 256. `cache.json` pins source identities, both model-file identities,
resampler, code closure, runtime, named Vocos parameter and buffer hashes,
payload sizes and SHA-256s, shapes, dtypes and sample counts. Its own hash
comes from a separate trusted receipt at consumption. Verifiers reject
missing, extra, linked, mis-scoped, misshaped or changed files. Arrays are
bounded reads with validated NPY v1 headers and no pickle. Validation,
preparation and fitting stream one recording at a time. The separate
listening cache cannot be opened as a fit cache. The calibration reader
opens only TRAIN payloads and checks the common inventory from metadata.

## Objective, metrics and calibration

The provisional per-utterance objective is `SC + 0.50*logmag + 0.50*D_time +
0.50*D_freq + 0.01*residual`. SC divides the magnitude residual norm by the
reference norm floored at `1e-4`. Log magnitude applies a shared `1e-4` floor
and averages over all valid cells after native iSTFT and native STFT
reanalysis. Both circular phase-difference losses exclude DC and Nyquist,
use the smaller reference pair energy with a `1e-4` reference-magnitude
mask, and divide by the reference weight sum floored at `1e-8`. A fully
masked term is zero. Predicted magnitudes below the floor attenuate the
predicted phasor and do not remove target weight. The residual penalty
averages squared phase and log-gain offsets normalized by their bounds.

The hard DEV phase metrics charge unit cost when the prediction is below
the defined-energy threshold and report coverage. Waveform MAE, absolute
phase, whole/edge/interior spectral consistency and linear magnitude error
are reported separately. Sample-zero envelope timing is monitored in DEV.
Length, complex endpoints, finite values, PCM16 clipping and new raw cap
crossings are checked. The cap uses `100 + 4 * eps_fp32 * 100` for both
before and after. The listening release has a separate pairwise timing gate.

Before real fitting, run `calibrate` on two deterministic TRAIN examples
per fit speaker, 20 total. Both zero-head arms report raw and weighted
losses, component and combined gradient norms, weighted component norms,
and pairwise cosines (`null` for a zero gradient norm). A separately pinned
later fit checkpoint can repeat the same measurements. Review the scales,
finite head gradients and gradient conflict before accepting the proposed
coefficients. The calibration does not fit or tune coefficients. DEV stays
reserved for selection.

### Approving a recorded fit

1. After separate approval for real TRAIN calibration, run `calibrate` on
   the verified cache and retain the exact receipt bytes. Review the ordered
   TRAIN examples, each arm's diagnostics, producer and calibration source
   commits and source digests, cache and Vocos identities, and protocol hash.
   Record the receipt SHA-256 independently.
2. Finalize the candidate fit source and its code SHA-256. The `fit-spec`
   command prints the active weights, training settings and protocol hash
   on that source. If calibration leads to approved weight changes, update
   the fit coefficients in reviewed source and regenerate this spec. The
   calibration receipt keeps the coefficients it actually measured.
3. A reviewer creates the JSON described below and independently supplies
   its SHA-256 to the launch configuration. Keep that expected hash in the
   independently controlled record configuration. Generating a hash from
   whichever authorization happens to be mounted would defeat the gate.

| Authorization field | Exact value |
| --- | --- |
| `schema` | `vocoroute-n3.1.1-training-authorization-v1` |
| `calibration_receipt_sha256` | Expected SHA-256 of the calibration JSON file |
| `calibration_examples` | The ordered `fit_only` list from calibration |
| `cache` | The receipt's complete `cache` object, including the seal hash, allocation identity and RECORD producer |
| `frozen_backbone` | Receipt parameter and buffer SHA-256s for official Vocos |
| `weights`, `training`, `protocol_sha256` | Exact values from `fit-spec` on the reviewed fit source |
| `fit_source` | Object with `commit` and `code_sha256` for the recorded fit snapshot |

The fit verifies the independently pinned authorization and calibration
bytes, recomputes the ordered TRAIN set, and compares the authorization to
the mounted cache, frozen backbone and actual fit configuration before any
CUDA profiling. The verified coefficients drive the training objective and
its logged weighted terms. A coefficient-only change can reuse the approved
cache producer revision. The cache seal, payload, schema, allocation,
runtime and producer checks still apply. Approve both source identities
explicitly and generate a new authorization for the changed fit source.
If the fit protocol itself changes, the calibration protocol must match.

## Matched fitting, recovery and selection

FP32 AdamW uses LR `1e-4`, betas `(0.9, 0.999)`, epsilon `1e-8`, weight decay
`0.01` and gradient clip norm `1`. Both arms consume the same SHA-ordered
utterance per microbatch with separate optimizer states. Scale each gradient
by the actual accumulation group size, including an odd final group. Caps
are four epochs and 1,000 updates **per arm**. The atomic shared checkpoint
is written at synchronized updates, evaluation boundaries and controlled
stops, including pending gradients on a mid-group pause. It stores both
experts, optimizer moments and counters, RNG, data order, cursor, exposure,
losses and gradient norms, evaluated epochs and their weights, and frozen
model and provenance identities. The payload SHA is recorded in `run.json`.
Record-mode resume needs the independent payload SHA, verifies the same
bytes before weights-only loading, and validates configuration, cache,
source, runtime, cursor and optimizer counters. A failure between arms
leaves the last synchronized file resumable and writes a separate failure
record. Local fits accept synthetic caches.

Evaluate A once with both initialized experts, and evaluate B and C at each
complete DEV epoch. Freeze baseline macro denominators with floor `1e-4`.
Rank eligible completed checkpoints per arm by the lowest J and use the
earliest epoch on an exact tie. J averages speaker-macro SC and both hard
phase-difference ratios against A. Require a 3% J gain, a 5% gain in at least
one phase metric, at most 1% primary and 3% secondary regressions, at least
7 of 10 improved speakers and at most 5% worsening for any speaker. Identity
and signal checks must pass. Stop both arms after two consecutive complete
DEV epochs with J more than 5% worse than A in either arm. Incomplete DEV
has no checkpoint eligibility. If neither arm qualifies, retain A.

## Future private Kaggle workflow

The commands in this section are a plan for a separately approved run. Use
the existing `btpvf kaggle code --mode record --sha <user-commit>` snapshot
path. Verify the live remote SHA, snapshot tree digest and attachment
versions through `experiments.kaggle_harness`. Set `PYTHONPATH` to the
verified snapshot `src` and run `python -m vocoroute.n3_workflow code-identity`
there to obtain the closure SHA-256. Record it independently of the target
job. Use a private pinned attachment for the two verified official Vocos
files, a private CPU job for scoped corpus projection and cache preparation,
one separate versioned attachment for each sealed cache, and one private
GPU fitting notebook. Reuse the historical harness for code staging,
identity and quota checks, submission, polling and retrieval wherever it
fits. Keep the new entry point separate from historical forensic kernels.

```bash
python -m vocoroute.n3_workflow verify-allocation SOURCE_MANIFEST ALLOCATION
python -m vocoroute.n3_workflow prepare-cache SOURCE_MANIFEST ALLOCATION MODEL FIT_CACHE \
  --commit COMMIT --code-sha256 SOURCE_SHA --scope train-dev --native FIT_PROJECTION
python -m vocoroute.n3_workflow prepare-cache SOURCE_MANIFEST ALLOCATION MODEL LISTEN_CACHE \
  --commit COMMIT --code-sha256 SOURCE_SHA --scope listening --native LISTEN_PROJECTION
python -m vocoroute.n3_workflow calibrate SOURCE_MANIFEST ALLOCATION MODEL CALIBRATION_JSON \
  --commit COMMIT --code-sha256 SOURCE_SHA --cache FIT_CACHE --cache-sha256 FIT_CACHE_SHA
python -m vocoroute.n3_workflow fit-spec
python -m vocoroute.n3_workflow fit-gpu SOURCE_MANIFEST ALLOCATION MODEL OUTPUT \
  --commit COMMIT --code-sha256 SOURCE_SHA --cache FIT_CACHE --cache-sha256 FIT_CACHE_SHA \
  --authorization AUTHORIZATION_JSON --authorization-sha256 INDEPENDENT_AUTHORIZATION_SHA \
  --calibration-receipt CALIBRATION_JSON \
  --job-started-monotonic NOTEBOOK_START
python -m vocoroute.n3_workflow listen SOURCE_MANIFEST ALLOCATION MODEL OUTPUT \
  --commit COMMIT --code-sha256 SOURCE_SHA --cache LISTEN_CACHE --cache-sha256 LISTEN_CACHE_SHA \
  --checkpoint PAIRED_STATE --checkpoint-sha256 PAIRED_PAYLOAD_SHA --listeners 2
```

GPU inputs comprise the private code, verified model, allocation metadata
and TRAIN/selection-DEV cache. Keep raw corpus, listening audio and held-out
audio off the fitting mount. Verify environment pins, T4 on `cuda:0`, quota
and elapsed setup, and require FP32 deterministic gradients. The admission
probe validates native parity and zero-head parity at 308 and 1,296 frames
and retains the maximum-shape dense training probe. After synthetic
optimization at 308 frames it uses the first 49 frames for trained FP32
dense/all-tile parity. That grid exercises partial and overlapping tiles
with 64 tiles total. Hooks verify zero dispatch for K=0, three actual tile
inputs for K=3, a single dense expert input, and 64 tile inputs for K=all.
Require exact complex DC/Nyquist preservation and phase-only zero gain.
Compare complex spectra with `(atol=2e-5, rtol=3e-5)` and native waveform
with `(2e-6, 3e-5)`. Backpropagate waveform squared sum to both the input
spectrum and all expert parameters with `(2e-4, 5e-4)` to allow FP32
convolution, FFT and overlap accumulation-order differences. Parity elapsed
time and its contribution to peak allocated and reserved memory count toward
admission. The full 1,296-frame fixture uses dense execution only.

Capture `NOTEBOOK_START = time.monotonic()` at notebook entry before loading
attachments or importing training code. Pass the original reading to the
Python command on the same host. This includes process startup and imports.
One monotonic deadline spans argument handling, authorization, model
and optimizer initialization, cache verification, profiling, fitting,
DEV, checkpoints and output preservation. The 21-minute internal limit
reserves its final 60 seconds for preservation. Enforce the 25-minute
notebook timeout and 30-minute planned total GPU ceiling externally. The
probe measures warmed paired optimizer updates, DEV triplets, large cache
reads and atomic writes with a history allowance based on the planned run
size and stored epoch weights. The first unmeasured profiling operations
require a five-second allowance. Reject projected overruns or peaks above
6 GiB allocated or 8 GiB reserved. Check the remaining estimate before each
paired training unit and DEV pass. Account for measured serialization time
as checkpoints grow. An unexpectedly slow operation can consume the saving
margin. On a budget stop, preserve the prior synchronized checkpoint bytes
and record their hash and exposure in `run.json` when available.

An approved resume requires both `--resume-payload-sha256` and
`--prior-elapsed-seconds` from the previous session's trusted elapsed-time
record. Supply cumulative prior elapsed time including prior output
preservation. A value below the pinned checkpoint's recorded elapsed time
is refused. The same authorization and remaining cumulative budget apply.
Retain the latest paired state, hashes, provenance, admission and failure
receipts. CUDA behavior and Kaggle termination still require live acceptance.

The metadata projects 1,026,754,732 bytes of raw payload, about 0.96 GiB
plus NPY headers and the cache seals. Allow 2–3 GiB of CPU scratch plus
publication margin. N3.0's CPU RTF projects about 2.6 minutes per full
single backbone pass. Independent parity work requires multiple passes,
so budget more than one pass plus decoding, verification, I/O and upload.
The longest example has 1,296 frames. Its `1308 × 528 × 24` FP32 activation
is about 63 MiB. The 2–4 GiB allocated and 7–19 minutes compute estimates
remain planning figures. Actual CUDA deterministic FFT support, cache read
latency, checkpoint I/O and peak memory are unverified in N3.1.

## Listening and interpretation

Use the ten listening-only DEV recordings in the separate CPU stage.
The pinned paired checkpoint determines the common epoch before any listening
clips are rendered. Among completed DEV epochs with both experts' saved
weights, two passing signal-safety gates and at least one eligible arm,
choose the lowest arithmetic mean of B's and C's DEV J. Break ties with
the earliest epoch. Both arms are retained from that epoch. The private
receipt records the common epoch and each arm's independent best eligible
checkpoint epoch. The separate output has 30 WAVs, balanced clip
positions, a ratings template, and exact file hashes and condition keys
outside the clips folder. Keep the same sample-zero prefix, 22.05 kHz common
playback band and original gain. Check native and playback timing for each
arm versus the underlying reference before encoding, with no shifts.

The proposed pilot gate requires ten gated sets and two listeners. For each
expert versus A, require 18/20 usable ratings, 16/20 preferred-or-tied and
fewer than two recordings with a newly repeated artifact across listeners.
One listener provides preliminary evidence only. Numerical eligibility is
separate from listening evidence.

Synthetic checks exercise fitting, interruption, exact resume, dense versus
all-tile parity and the new provenance gates. They establish mechanics on
CPU, with the existing official checkpoint used for native-parity fixtures.
They provide no real-speech expert results. Obtain useful trained-expert
evidence before opening any later study of intervention utility, equal-K
baselines and patch interactions.

On Python 3.13.9 with Torch and TorchAudio 2.9.0+cpu, the focused N1/N2C/N3
suite passed 79 tests. Synthetic fitting ran two epochs with four updates
and six microbatches per arm. The weighted fixed-example objective fell
from 0.414622635 to 0.413210332 for B and 0.412772983 for C. A pause after
one microbatch resumed bitwise to the uninterrupted weights, AdamW state,
RNG, exposure and completed evaluations. With trained synthetic weights in
FP64, observed dense/all-tile max complex spectrum differences were
`4.34e-19` (B) and `1.73e-18` (C). Maximum gradients differed by
`9.02e-17` (B) and `5.33e-15` (C), over the input and expert parameters
through native synthesis. The synthetic listening test verified the
30 output WAV hashes and used a fixture receipt to exercise admission.

### N3.1.1 verification

On the same CPU runtime, the N1/N2C/N3 suite passed 93 tests. The new
tests reject missing and tampered authorization, calibration, configuration
and coefficient evidence, including a resealed coefficient mismatch at the
GPU entry point before CUDA runtime initialization. Injected clocks stop
eager cache verification and model initialization when the shared budget
expires. A slow second-arm optimizer step leaves the previous synchronized
checkpoint byte-for-byte intact and records matching exposure. Listening
tests cover order-independent common-epoch selection, earliest ties and
missing or unsafe checkpoints.

The trained FP32 parity helper passed on CPU with synthetic input. For both
arms the max complex spectrum difference was `9.54e-7`, and the max
synthesized waveform difference was `1.49e-8`. Max input-gradient differences
were `3.73e-9` (B) and `5.27e-9` (C). Max parameter-gradient differences were
`1.27e-7` (B) and `1.95e-4` (C). Both arms dispatched zero, three and 64
tiles for the three tested sparse budgets. The observed difference at C's
worst parameter was evaluated using the declared absolute and relative
tolerance together. These are CPU verification results. CUDA parity does
not yet have empirical results.
