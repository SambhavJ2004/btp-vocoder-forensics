# N3.2C.1 deterministic differentiable STFT reanalysis

## Recorded failure

Notebook 150064738 version 1 was cancelled before any GPU charge. Version 2
reached gradient-enabled iSTFT and failed because the wrapper moved Vocos
inside inference mode, leaving its copied window unsuitable for autograd.
Version 3 preserved the authorized cache handoff and moved Vocos outside
inference mode. The first 308-frame CUDA training objective was finite and its
backward call then failed with ReflectionPad1d on Torch 2.11.0+cu130. No
optimizer update, maximum-shape run or trained dense/tiled parity was reached
in that attempt. The saved version 3 provenance has SHA-256
`6407136caf795b9410a690778fd0b854be2f1729e6603fa3f9ce097a29e4bc40`.

`gpu_profile` called `predict` and then `losses`. The objective called
`native_analysis`, whose centered `torch.stft` used
`torch.nn.functional.pad(..., mode="reflect")` and hit the CUDA reflection-pad
backward kernel. PyTorch 2.11 inserts the
functional pad in the Python STFT wrapper when `center=True`. An explicit
ReflectionPad1d module delegates to the same functional pad, but the N3 call
path constructed no such module. The v2.11.0 CUDA source marks the 1D backward
kernel nondeterministic because it adds reflected gradients with atomics.
References are the [v2.11 STFT frontend](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/functional.py)
and [v2.11 reflection CUDA kernel](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/ReflectionPad.cu).

## Correction

Only the predicted waveform in the N3 differentiable reconstruction
objective uses the new path. It requires more than 512 samples, reflects
the 512 interior samples per edge by slicing and reversing them, concatenates
the two pads with the waveform, and calls uncentered STFT. The existing
periodic Hann window, FFT 1024, hop 256, one-sided complex output and
unnormalized transform remain the N3 conventions. The padded input has
length L+1024, so it yields 1+floor(L/256) frames. Frame j still centers on
original sample 256j. A reflected source sample can contribute to both its
original position and an edge position. The backward graph accumulates
these contributions through the three slice/concatenation branches.

Official Vocos inference and native iSTFT use the released code. Detached
targets, DEV metrics, historical evaluations and stored spectra use their
existing paths. Loss definitions, coefficients, clipping, optimizer
settings, acceptance gates and supported native sample counts are unchanged.
Future real-fit drivers retain the version 3 safeguards: capture the cache
after independent authorization passes and transfer Vocos outside inference
mode before asserting ordinary parameter and buffer tensors.

## Differentiable graph audit

| Stage | Inspection and remaining CUDA check |
| --- | --- |
| Inputs and features | Checked frozen cache spectra supply each training example. Vocos feature extraction is frozen and gradient-free in the live admission fixture. Any functional reflect pad in that frontend does not enter the expert backward graph. Expert feature maps use bounded magnitude/phasor transforms, adjacent differences, and constant padding. The feature graph requires spectral input gradients during parity. |
| Dense expert and residual | Conv2d, GELU, residual additions and tanh feed bounded log gain and phase. Complex polar multiplication preserves native DC and Nyquist bins by concatenating the original endpoint bins. Verify CUDA Conv2d algorithms and complex autograd under the pinned FP32 stack. |
| Native synthesis | Official centered iSTFT uses the frozen ordinary Hann buffer. Version 3 reached the finite gradient-enabled objective. The new diagnostic must verify the entire CUDA backward path through iSTFT, including overlap-add and cuFFT. |
| Predicted STFT and loss | Explicit reflection uses slices, flips and concatenation, followed by the same Fourier/window transform. The detached target keeps native STFT. Spectral convergence, log magnitude, circular phase differences and residual penalties still use their original reductions and floors. Strict CUDA backward remains to be verified. |
| Accumulation, clipping and AdamW | The trainer scales two microbatches per group and checks finite norms before matched, expert-only updates. The probe uses the same separate AdamW instances with foreach and fused disabled. Verify clipping, reductions and AdamW state on CUDA by comparing two identical fresh runs. |
| Tiled backward | The 49-frame trained parity check exercises shared dense/selected features, advanced-index tile gather, taper weights and index_add with overlapping indices, including input and parameter gradients. PyTorch 2.11 documents deterministic CUDA support for index_add under deterministic mode. The actual gather-backward and repeated-index paths still need live validation on the pinned stack. [PyTorch 2.11 deterministic-operator documentation](https://docs.pytorch.org/docs/2.11/generated/torch.use_deterministic_algorithms.html) |

## CPU equivalence and synthetic regression

The new tests use independently seeded complex cotangents for waveform
VJPs. They cover silence, near-silence, boundary impulses, sinusoids, random
waveforms, exact and off-hop lengths, minimum supported length, and the
308- and 1296-frame shapes in FP32 and FP64. They compare explicit edge
samples, shape, alignment and exact complex values. The predeclared
gradient tolerances (atol, rtol) are (2e-6, 2e-5) for FP32 and
(5e-13, 5e-11) for FP64, with a matching relative L2 limit.
Independent FP64 directional differences at length 513 use a 1e-6 central
step and (3e-9, 3e-7) tolerances. Both expert gradients are tested for
each reconstruction component and weighted loss in a bounded ten-frame
fixture. The maximum-frame CPU tests exercise reanalysis and its waveform
gradient. Maximum-frame expert memory and the full device path belong to
the GPU diagnostic.

| Comparison | Maximum absolute error | Maximum relative L2 error |
| --- | ---: | ---: |
| FP32 and FP64 complex spectra | 0 | 0 |
| FP32 waveform VJP | 7.63e-6 | 4.52e-8 |
| FP64 waveform VJP | 7.11e-15 | 7.85e-17 |
| Both experts' loss terms, weighted loss and parameter gradients | 0 | 0 |
| FP64 directional finite differences | 4.04e-11 | 2.38e-9 |

The focused CPU suite passed 118 tests, including zero-correction parity,
finite gradients, synthetic optimizer updates, exposure and accumulation,
pending-group resume, signal gates, eligibility and trained dense/tiled
parity. The FP32 tiled probe dispatched batches [3, 1, 64] for both arms.
Its largest spectrum, waveform, input-gradient and parameter-gradient
differences were 9.54e-7, 1.49e-8, 5.27e-9 and 1.95e-4, respectively,
under the existing FP32 gate.

The full CPU suite produced 1308 passes, 9 skips, 1 expected failure and
the same four failures documented in N3.1.1. Two compare CRLF checkout
bytes with LF notebook generation and two require Windows directory-link
permissions. Scoped Ruff passed. Repository-wide Ruff reported 11
existing findings in the unchanged generated Kaggle notebook.

## Proposed synthetic-only T4 diagnostic

The prepared `scripts/vocoroute_n3_cuda_diagnostic.py` runs two copies of the
committed synthetic admission probe with the 308- and 1296-frame fixtures
and the 49-frame trained parity check. It records both arms' gradients,
weights and AdamW state after each step, matches hash traces and parity
measurements across repeats, checks ordinary Vocos tensors and frozen
hashes, and enforces the existing 6/8 GiB allocated/reserved gates. It
writes a failure or pass receipt with partial trace information and timings.
Each repeat contains four updates per arm at each shape. The trace hook
copies state to the host, so these timings describe the instrumented probe.
The fit/DEV cardinalities passed to the probe size its synthetic checkpoint
I/O fixture. The diagnostic has no corpus, manifest, cache or listening
input and never calls real fitting.

The optimizer trace hook produced identical repeated CPU hash traces for
synthetic updates. The GPU diagnostic is staged for review as source and
has no submitted notebook. Version 3 ended before its first update, so it
provides no measured duration for a full T4 probe or fit.

After separate approval, snapshot the user-created commit using
`experiments.kaggle_harness.stage_snapshot(..., mode="record", sha=...)`
and record the commit, tree, script and source-closure SHA-256s. Reuse the
version 3 snapshot and offline-wheel bootstrap pattern with a new verified
code attachment, official Vocos dataset 14087006 v1 and offline wheels
14086992 v1. The private GPU driver should allow exactly those three
attachments, request NvidiaTeslaT4, disable internet and leave notebook
sources empty. Pin and verify version 3's exact Kaggle image
`gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf`.
The script checks Python 3.13.16, Torch and TorchAudio 2.11.0+cu130, the
approved dependency versions, driver 580.178.04 and T4 x2, and uses cuda:0.
The driver must capture the monotonic start before bootstrap and invoke
the script in that process with MODEL, OUTPUT, --commit, --code-sha256
and --job-started-monotonic. Save the receipt on success or failure and
keep later remote execution review separate from this source review.

Plan 240 seconds of internal time including 30 seconds for saving, a
300-second Kaggle timeout and a 60-second provision/persistence allowance.
The **360-second planning charge** is an estimate for planning under uncertain
throughput. Prior versions charged
281.643 seconds, leaving 1518.357 against the original 1800-second ceiling.
The 300-second diagnostic timeout would leave 1218.357 seconds before
platform overhead. With the full planning charge the balance would be
1158.357 seconds, 341.643 short of the unchanged 1500-second fit timeout.
Any diagnostic charge above 18.357 seconds leaves less than that timeout.
There is no approved way to schedule the diagnostic and then promise the
existing fit under the same ceiling. Treat any change to the cumulative
budget or fit configuration as a separate approval.

## Calibration and authorization

The original cache producer and the calibration receipt keep their RECORD
identity and bytes. The fit protocol schema and settings are unchanged.
The verifier requires the calibration's protocol, cache binding, frozen
backbone and ordered TRAIN examples to match, and accepts a distinct
calibration source revision. Therefore the old calibration receipt is
admissible under the existing schema and does not require recalibration
for this equivalent reanalysis after independent review. A protocol hash
change would make the existing calibration receipt inadmissible under
that contract and require a matching calibration receipt. This phase did
not access any real calibration examples.

The fit source closure changed. A reviewer must bind the eventual new
commit and closure to the original cache and calibration, exact fit spec
and proven protocol hash, then independently supply the new authorization
SHA-256. Retain the original calibration and original cache producer source
hash as separate identities. Include the CPU equivalence evidence, the
future synthetic CUDA receipt if it passes, the changed source diff and
the verified unchanged fit spec. The old authorization is for the old
source and cannot authorize this candidate. No new authorization has
been issued.

The expected candidate RECORD closure is
`ad4eecd2210ae994c01826099e92b8007f08fdee25b2cd86e9ad80c8faa176d7`.
The replay used the exact prior archive sources and Git-verified LF bytes
for the corrected module. Windows worktree CRLF differs from the archived
source bytes. Recompute the closure from the eventual user-created commit.
The protocol SHA-256 remains
`8afed0c518133b4edbadda0a93a5992731376563ef54702e8f72263f935606e3`.
The previous authorization failed the active-source check on this candidate.
The same check recomputed the 20 approved TRAIN example IDs from metadata
and matched the historical calibration binding and fit specification.
