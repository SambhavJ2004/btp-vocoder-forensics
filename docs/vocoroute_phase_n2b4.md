# VocoRoute-P N2B.4 controlled backbone improvement

## Listening closeout

The blinded key matched the N2B.3-P verification receipt. All 20 listening
WAVs matched the SHA-256 values in both sources.
The decoded clip inventory and hashes are in
`runs/vocoroute-n2b4/listening-closeout.json`.

```text
SET 1:
Best: 4
Worst: 5
Acceptable: 2,3,4
Notes: buzzing, echo on 1 and 5.

SET 2:
Best: 5
Worst: 2
Acceptable: 1,4,5
Notes: echo, buzzing.

SET 3:
Best: 4,5
Worst: 1,2
Acceptable: 3,4,5
Notes: buzzing, echo.

SET 4:
Best: 2,4
Worst: 1,3
Acceptable: 2,4,5
Notes: echo, buzzing, metallic maybe.
```

| N2B.3-P condition | Type | Acceptable / 4 | Best with ties | Worst with ties | Explicit clip-level observation |
| --- | --- | ---: | ---: | ---: | --- |
| Reference (A) | Original audio | 4 | 4 | 0 | — |
| Existing reconstruction (B) | Deployable backbone | 0 | 0 | 3 | Set 1, clip 1, named in “buzzing, echo on 1 and 5.” |
| Predicted magnitude + reference phase (C) | Reference-phase oracle | 4 | 0 | 0 | — |
| Predicted magnitude + Griffin–Lim (E) | Reference-free reconstruction | 0 | 0 | 3 | Set 1, clip 5, named in “buzzing, echo on 1 and 5.” |
| Reference magnitude + Griffin–Lim (F) | Reference-magnitude oracle | 4 | 2 | 0 | — |

| Set | Speaker / utterance | Conditions in clip order | Best | Worst | Acceptable |
| --- | --- | --- | --- | --- | --- |
| 1 | p227 / p227_138 | B, F, C, A, E | A | E | F, C, A |
| 2 | p257 / p257_248 | C, B, E, F, A | A | B | C, F, A |
| 3 | p275 / p275_045 | B, E, C, F, A | F, A | B, E | C, F, A |
| 4 | p297 / p297_012 | E, F, B, A, C | F, A | E, B | F, A, C |

Notes in sets 2–4 are set-level observations. They support no additional
clip-specific artifact claims. A dash indicates no explicit observation.

Both oracle interventions were acceptable on all four speakers, while the
existing model and reference-free Griffin–Lim on predicted magnitudes had
no acceptable ratings. Together with the prior numerical oracle
comparisons, this supports testing phase and magnitude constraints. The
previous raw consistency residual of 0.8927 supports including a consistency
arm. This listening panel did not isolate consistency as the perceptual
mechanism. It covered one listener, four utterances and reference-assisted
controls that require real audio information.

## Frozen factorial protocol

The N2B.4 arms below use independent names from the N2B.3-P condition codes.
All arms start from epoch-19 inference weights from private notebook 148606400
version 1, RECORD commit `ba9373c7ef050abaf589f7cd613fd8e752f3d8c3`. The
receipt SHA-256 is `885fc4830bb579d332b2b6372195134f7d4e06f091eb17f0e7c5965b255ad7b8`.
Weights SHA-256 is `79d0476a73a2e6d28dd37a89fb5e33bc0c05f96b68ec49d3f05f910281fa42b5`.
Fine-tuning loads weights only and creates fresh AdamW and scheduler state.
The historical trainer and inference format retain their default paths.
The N2B.4 loader verifies an exact source pin, with one explicit LF-to-CRLF
equivalence check for the sealed Windows archive. Both frontend and backbone
sources matched the sealed digests under that conversion.

| Arm | Raw magnitude coefficient | Consistency coefficient |
| --- | ---: | ---: |
| A | 0 | 0 |
| B | 0.069207 | 0 |
| C | 0 | 0.007811 |
| D | 0.069207 | 0.007811 |

All arms use the same existing 566,144-parameter backbone, deterministic FP32,
seed 20260907, batch size one, constant learning rate 0.0001 and original AdamW
settings. The original objective is waveform MAE, multiresolution linear
magnitude MAE and multiresolution log magnitude MAE, each with weight 1, plus
0.05 each for temporal and frequency phase-difference losses. It remains
active in every arm. All arms use 10 newly numbered epochs and at most
10,000 new updates. Each epoch visits the same 1,000 pilot TRAIN utterances
in identical seed/epoch order. The 200 DEV utterances from four disjoint
speakers are fixed. The shared source is private pilot dataset 13853767
version 1. The input allowlist excludes the raw corpus and held-out audio.

### Training terms

Let Z be the raw one-sided complex spectrum and R the reference STFT from
the waveform used to derive conditioning. Both use the existing 22.05 kHz,
1024 FFT, periodic Hann, hop 256, centered constant-zero padding and
unnormalized frontend. The head retains signed-real DC and Nyquist outputs.
P(Z) = STFT(iSTFT(Z, L)) uses the same frontend and exact length L.

With m = |Z|, r = |R|, N the number of one-sided time-frequency bins and
epsilon = 0.01 in native STFT magnitude units, use these per-utterance
scalars.

```text
M_linear = mean(|m - r|) / max(mean(r), epsilon)
M_log    = mean(|log1p(m / epsilon) - log1p(r / epsilon)|)
M        = 0.5 * (M_linear + M_log)
C        = ||Z - P(Z)||_2 / max(||R||_2, epsilon * sqrt(N))
```

The linear term measures relative broadband raw magnitude error. The soft-log
term reduces high-amplitude dominance and retains a bounded slope near
silence. They supervise pre-iSTFT magnitude, which the original
waveform-derived losses constrain only after synthesis. The complex
consistency norm propagates through both raw and projected branches. The
denominator uses detached reference energy and has a silence floor. A zero
spectrum is itself consistent. The waveform reconstruction loss remains
active in every arm, and the raw magnitude objective penalizes zero
predictions on energetic references wherever enabled. Evaluation also
records the diagnostic `||Z-P(Z)|| / max(||Z||, 1e-4)` for comparison with
N2B.3-P. Inference remains mel → backbone → iSTFT. The intervention changes
training objectives.

### TRAIN-only calibration

Calibration used the eight pre-existing, frozen N2B.2 reference WAVs
`p229_128`, `p265_267`, `p281_325`, `p287_015`, `p310_355`,
`p314_284`, `p351_135`, and `p364_041`. Every row matched pilot TRAIN and
every file matched its approved prepared digest. One Torch 2.9.0+cpu thread
measured forward/backward. Calibration used zero optimizer updates and
zero DEV examples.

| Unweighted term | Median loss | Median backbone gradient norm | Median gradient cosine versus original |
| --- | ---: | ---: | ---: |
| Original weighted objective | 0.802154 | 7.7894 | 1 |
| Raw magnitude | 0.803966 | 10.9361 | −0.0059 |
| Consistency | 1.793372 | 55.5834 | −0.0153 |

For each utterance, q is the auxiliary gradient L2 norm divided by the
original gradient L2 norm. For each term, take the smaller of
`0.10 / median(q)` and `0.25 / max(q)` and round down to six decimals.
Magnitude's median and maximum weighted ratios were 10.0% and 23.6%.
Consistency's maximum cap bound its coefficient. Its ratios were 5.8%
and 25.0%. The two auxiliary gradients had median cosine 0.8253.
The combined weighted gradient was 15.3% of the original in the median
and 44.3% at the maximum on this subset.

Each recording's quietest 2,048-sample window on a 256-sample stride
was probed. Window RMS ranged from 0.000365 to 0.002014. All losses and
gradients were finite. The magnitude and consistency ratios reached
maxima of 4.1% and 8.3%, and the combined ratio reached 12.2%.
The original gradient and the auxiliaries had mild negative median
agreement in these windows. These ratios describe the starting point
on a small subset.

The calibration receipt is `runs/vocoroute-n2b4/calibration.json`,
SHA-256 `3089f42e0c4431bf438acd31fdb8020ce58ffc65b350d63f1ebce20be73138b4`.
It stores per-record measurements and warm CPU timing traces. A new
calibration run produces new timing measurements and a different receipt
digest. Use the sealed receipt for this protocol.

### Evaluation, selection and listening

Evaluate every DEV utterance in evaluation mode every epoch. Select each
arm's checkpoint by the smallest equal-utterance mean **original weighted**
reconstruction objective on complete DEV epochs. Exact ties keep the
earliest. Arm A scores the epoch-19 anchor before fitting and saves its
full-dev report. All arms report common reconstruction loss, original
weighted objective, raw magnitude terms, consistency loss, raw relative
inconsistency, waveform MAE, multiresolution magnitude errors and spectral
convergence, absolute and differential phase, RMS, peak, clipping and
nonfinite counts. Retain per-utterance and per-speaker results. Compare arms
using the same metrics because the optimized totals have different terms.
Resume retains source, runtime, arm and anchor identity through the existing
checkpoint digest and cursor contract.

After four completed runs, `scripts/vocoroute_n2b4_listening.py` checks each
best checkpoint, panel WAV, source and runtime, and assembles neutral
reference, epoch-19 and A–D comparisons. A seeded ranking chooses one
utterance per DEV speaker. The full set uses the original 12-utterance
panel. Each condition occupies each position twice across the full panel,
with no repeated condition in any position of the primary panel. Forms
record echo, buzzing and metallic severity (0 absent, 4 severe),
intelligibility, voice similarity and preference (1 lowest, 5 highest).
Audio is copied byte-identically at original gain. Rate at a fixed playback
level and open the condition key after listening.

### Local preparation and GPU budget

The saved N2B.3 T4 run used 1,481.85 seconds for 20,000 updates and 20
complete DEV epochs. Scaling variable work to half gives about 741
seconds before allowing for fixed overhead, changed objectives and the
arm-A anchor evaluation. CPU forward/backward medians on one warm thread
were 278.9, 306.1, 289.9 and 304.3 ms for A–D, with 24 measurements per
arm. Differences of +9.8%, +4.0% and +9.1% measure CPU objective cost.
GPU kernel time, memory and deadline feasibility remain unmeasured.
For planning, adding 60–180 seconds for fixed work and up to 20% of the
741-second baseline proxy for auxiliary overhead gives roughly 13–18
minutes per arm. These allowances are assumptions to size the budget.

Plan two visible T4s and use `cuda:0` under the recorded N2B.3 Kaggle
runtime. Each arm has a 1,260 s admission deadline and a 1,380 s execution
timeout. The plan reserves 120 s for drain and a further 120 s for platform
overhead within 1,500 s per arm and 6,000 s total. Checkpoint every 1,000
updates, after completed DEV epochs, and at controlled stop. A partial run
can have resumable training state before a complete DEV epoch. Restrict
matched numerical comparisons to common completed epochs. A failed gate
or budget stop ends the attempt without replacement, automatic resume or
budget extension. Hard cancellation can prevent output publication.

Shared config SHA-256
`a1d0aa2fe02842a2bd4aaba92a997c5e231a4dbf51d4d6165c02e317d2c20647`.
The four arm protocol digests are in the local `draft/arm-*.json`
specifications under `runs/vocoroute-n2b4`.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
& '..\vocoroute-env\Scripts\python.exe' -B scripts/vocoroute_n2b4_plan.py runs/vocoroute-n2b4/draft
# After a user-created commit, stage all four RECORD jobs locally.
& '..\vocoroute-env\Scripts\python.exe' -B scripts/vocoroute_n2b4_plan.py runs/vocoroute-n2b4/staged --commit <existing-commit-SHA>
```

Proposed private code and two-file epoch-19 checkpoint sources are
`sambhavjainsj/vocoroute-n2b4-code` and
`sambhavjainsj/vocoroute-n2b4-epoch19`, both planned for version 1.
Before submission under separate approval, verify the pushed user-created
commit, the exact private resources and versions, input hashes, current
runtime, T4 availability and cumulative quota. Start each fresh arm from the
same anchor without mounting other arms' outputs. Remote jobs and new
datasets have yet to be created.

## Local verification

After two smoke-test corrections, the isolated Torch environment passed
all 159 VocoRoute tests, including 10 N2B.4 tests. The initial smoke run
caught a missing explicit no-grad boundary around the anchor render and
an incomplete synthetic checkpoint fixture. The final tests cover
complex gradients, quiet and silent inputs, exact disabled-objective
updates, same initialization and ordering, DEV isolation, exact-tie
selection, matching interrupted/resumed states, refusal of cross-arm
resumption, and the private RECORD staging and mount rules.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$testFiles = @(Get-ChildItem 'tests' -Filter 'test_vocoroute*.py' | ForEach-Object FullName)
& '..\vocoroute-env\Scripts\python.exe' -B -m pytest $testFiles --basetemp runs/vocoroute-n2b4/pytest-torch-d45d735f540a4347b6deb70d76527cff -p no:cacheprovider --tb=short -r s
& '.venv\Scripts\python.exe' -B -m pytest --basetemp runs/vocoroute-n2b4/pytest-project-4a73c617b42d4a90b0b8de1161ea1b99 -p no:cacheprovider --tb=short -r s
& '.venv\Scripts\python.exe' -m ruff check src tests scripts/vocoroute_n2b4_calibrate.py scripts/vocoroute_n2b4_listening.py scripts/vocoroute_n2b4_plan.py --no-cache
& '.venv\Scripts\python.exe' -m ruff check . --no-cache
```

Use a fresh `--basetemp` value for a rerun. Ruff passed on source, tests and
the three new scripts. Repository-wide Ruff found the 11 existing findings
in the generated historical notebook `notebooks/kaggle_v0.ipynb`.

The full suite in the isolated Torch environment stopped at collection with
20 missing-dependency errors. The project environment supplies the relevant
forensic dependencies and completed the full suite with **1,069 passed,
4 failed, 17 skipped, and 1 xfailed** in 1,093.47 seconds. The same four
Windows failures occurred in N2B.3:

- `TestGeneratedNotebook.test_the_committed_notebook_is_exactly_what_the_harness_generates`
  and `TestKaggleNotebook.test_the_generated_notebook_is_the_committed_one`
  compare a CRLF notebook with an LF export byte for byte.
- `TestUpstreamImportGuardThroughADirectoryLink.test_namespace_package_through_the_link_passes`
  and `test_namespace_package_from_elsewhere_fails` fail with WinError 5
  while creating directory junctions.

Eight VocoRoute modules skipped collection for missing Torch and ran in the
separate 159-test pass. The other nine skips were Windows link-creation
limitations. Source and test commands made no changes to historical
notebooks, fixtures or model artifacts.

## Changed files

Added this report, `src/vocoroute/fine_tune.py`,
`src/vocoroute/fine_tune_losses.py`, `scripts/vocoroute_n2b4_calibrate.py`,
`scripts/vocoroute_n2b4_plan.py`, `scripts/vocoroute_n2b4_listening.py` and
`tests/test_vocoroute_n2b4.py`. Modified `src/vocoroute/train_base.py`,
`src/vocoroute/training_checkpoint.py` and
`src/experiments/vocoroute_kaggle.py`. The ignored run directory contains
the decoded listening receipt, calibration receipt, four specifications,
shared config and test scratch directories. The tree is unstaged and
retains the pre-existing `.gitignore` change.
