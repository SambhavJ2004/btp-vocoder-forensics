# N2C closeout and N3.0 experiment design

December 6, 2026. This review covers the N2C working tree based on
`a246c7068e3add59bb79a44d8ce9f5997e92f559`. N3.0 is a design proposal. It
uses saved corpus metadata and authorizes no data preparation or training.

## Listening closeout

The reported observations are preserved as supplied.

> Pairs 1, 2 and 3: Both recordings equally good, natural, usable and
> indistinguishable to the user.
>
> Sets 1, 2, 3 and 4: All four recordings equally good and usable.
> No noticeable differences.
>
> The remaining Vocos pairs are unassessed.

### Assessed two-condition pairs

| Pair | Recording | Clip 1 | Clip 2 |
| --- | --- | --- | --- |
| 1 | `p308_132` | Reference | Frozen Vocos |
| 2 | `p288_285` | Frozen Vocos | Reference |
| 3 | `p227_033` | Reference | Frozen Vocos |

The controlled and full-band primary packs share this order. The user
identified pair numbers and did not specify the playback tier. Both versions
were verified. Primary pairs 4–10 remain unassessed, and their condition order
was not disclosed.

### Assessed oracle sets

| Set | Recording | Clip 1 | Clip 2 | Clip 3 | Clip 4 |
| --- | --- | --- | --- | --- | --- |
| 1 | `p227_033` | Phase | Magnitude | Joint | Frozen Vocos |
| 2 | `p250_314` | Magnitude | Joint | Frozen Vocos | Phase |
| 3 | `p257_173` | Joint | Frozen Vocos | Phase | Magnitude |
| 4 | `p308_132` | Frozen Vocos | Phase | Magnitude | Joint |

The three edited conditions are reference-assisted, oracle-ranked K=4
corrections. The closeout verified both primary keys, the delivered oracle
key, its frozen protocol and receipt, and all 28 assessed WAVs across the
two primary formats and the oracle pack. The controlled PCM16 samples
matched a reconstruction of the approved playback transform exactly.
The full-band primary samples matched the pinned N2C.1 arrays exactly.
Oracle base samples matched the saved Vocos arrays. Corrected clips matched
decoded samples from the earlier verified replay and were linked to the
same recording, correction mode, and tile IDs in the frozen protocol.
The assessed-listening verification is in
`runs/vocoroute-n3.0-design/assessed-listening-verification.json`, SHA-256
`bad1551a5be389a6441b60a9ce5622fa8e60de8011e4031bf59cb61b5e1e49a5`.

Provisionally adopt frozen Vocos. Three reported ties from one listener meet
the preliminary listening gate and leave perceptual equivalence unestablished.
The four oracle sets yielded no reported audible degradation or preference
for a correction. Audible improvement remains unproven. Defer N2C.3 full-grid
oracle work. N2C.1's three-condition comparison remains PARTIAL after the
N2B.5 alignment failure. N2C.2 remains PARTIAL because the 20-pair follow-up
was blocked by insufficient active-quarter coverage for `p288_027` and
`p308_172`. Neither comparison is reopened by these observations.

## Combined source review

| Area | Findings |
| --- | --- |
| Native parity | The adapter uses the released Vocos mel extractor, backbone, head operations and centered iSTFT. It retains raw complex DC and Nyquist, the cap, and the native hop-tail loss. The independent hook compares both released entry points against adapter K=0. The pinned CPU fixtures and saved 20-example receipt support exact same-runtime parity. |
| Model identity | The loader checks expected file bytes and SHA-256, uses safe YAML with an exact allowlist, requires Vocos 0.1.0, and uses CPU `weights_only=True` with strict key and shape matching. The read-only local model and published revision are explicit. |
| Data isolation | N2C.1 admits an exact DEV-only audio inventory. The pinned manifest binds source roles, byte digests, speaker and source identities. N2C.2 restricts its pairs to the pinned N2C.1 outputs and four predeclared oracle IDs. Names repeat across primary and follow-up by design. |
| Timing and length | Native rate, mono headers and ceil resampling are checked. The Vocos output begins at sample zero and drops only the expected native hop tail. The old cohort gate and the new pair-level coverage gate are distinct. A coverage failure with high envelope correlation has no implication of an established fixed delay. |
| Sparse execution | K=0 bypasses all refinement. Positive K enters the existing selected-patch gather and runs the expert on the selected tile batch. N2C.1 verified two of 48 tiles, exact endpoints, fixed-denominator overlap, finite gradients, and dense/all-tile agreement within FP32 tolerance. This supports execution correctness. The development probe did not measure production latency at sparse K. |
| Oracle methodology | The oracle derives target-assisted residuals on the capped candidate pool. It reuses the deployed geometry and native iSTFT. Patch utility uses identical before/after support, and K=4 uses actual joint synthesis. Isolated gains are directional under a reference-assisted construction. Energy preselection and one random ordering per utterance limit routing conclusions. |
| Reproducibility | Candidate pools and scoring rules precede interventions. Source, protocol, weights, input and output hashes bind the local evidence. Clip order can be recovered from saved seeds. The stored float WAV SHA-256 includes a libsndfile PEAK timestamp, while replay reproduced decoded samples exactly. |
| Historical compatibility | The new code lives in `vocoroute`. Historical adapters, training rules, artifacts and manifests have no tracked diff. The notebook CRLF/LF and Windows junction exceptions are historical regression findings. |

### Follow-up findings before N3 execution

1. **Pin the timing admission root.** `vocos_headroom.py` obtains the timing
   digest from a receipt loaded from the supplied directory. It verifies the
   child against that digest, so the CLI alone does not authenticate a replaced
   receipt-and-child pair. Require an independently approved receipt and
   protocol hash in future scientific runs. This closeout used the independently
   recorded N2C.2 pins for the assessed files.
2. **Bind standalone benchmark inputs to the manifest.**
   `vocos_feasibility.py` selects fixed names for the benchmark and calls
   `np.load` directly. It does not itself require the native payload hashes,
   shape, dtype or source release. For a recorded N3 benchmark, perform the
   same checks as the main inference/data path before timing.
3. **Keep Vocos mode and optimizer membership explicit.** The adapter freezes
   parameters and sets eval at construction. A call to `train()` on the
   enclosing module can propagate training mode into the registered Vocos
   child. Keep the backbone outside the training module or enforce eval on
   each transition. Check model and buffer digests throughout the run and
   build optimizer groups from the expert alone.
4. **Use immutable inputs and pin the execution closure.** The loader hashes
   each file before reopening it for parsing/loading. A sealed read-only
   mount or single-read verified byte buffer closes that race for remote
   execution. Pin the committed source archive, runtime, resampler and all
   helpers that affect cached spectra. The host's current listening record
   is local development evidence.

These findings guide the future design. The N2C Python files and earlier
phase documents retain their existing bytes.

### Intended commit inventory

| Group | Complete file paths relative to the repository |
| --- | --- |
| N2C.1 | `src/vocoroute/vocos_adapter.py`, `src/vocoroute/vocos_feasibility.py`, `tests/test_vocoroute_vocos_adapter.py`, `tests/test_vocoroute_vocos_feasibility.py`, `docs/vocoroute_phase_n2c.md` |
| N2C.2 | `src/vocoroute/vocos_listening.py`, `src/vocoroute/vocos_headroom.py`, `tests/test_vocoroute_n2c2.py`, `docs/vocoroute_phase_n2c2.md` |
| Closeout and design | `docs/vocoroute_n2c_closeout_n3_design.md` |

Ten new files are intended for review. The tracked diff excluding
`.gitignore` is empty and the index is empty. Generated data, keyed artifacts,
checkpoints, package caches, environments and run logs stay outside the
inventory. Rerun on the pinned CPU runtime completed 60 focused tests. Ruff
passed on `src` and `tests`. The repository-wide lint run reported the 11
existing generated-notebook findings.

## Proposed N3.0 data and cache

Base selection on the saved expanded release 13940886 v1 and published
generator manifest SHA-256
`ebca098a7c7d29d2defd732cc36fdce743c940fda31b7a2dd54313f9bbd5df40`.
Use the existing TRAIN and DEV roles, native mono FLAC recorded at 48 kHz,
and global seed 20260907. The metadata-only projection picks the ten TRAIN
speakers with lowest SHA-256 rank, then the fifty eligible recordings with
lowest rank per speaker. Use all ten existing DEV speakers. Select ten
DEV examples per speaker for checkpoint selection, then one additional
example per speaker for listening only. Exclude the entire N2C 20-utterance
panel from both N3 DEV uses. Existing speaker, source group and byte identities
are unique across the selected uses. DEV speakers are disjoint from TRAIN.
Listening-only examples share DEV speakers with the model-selection subset
and have distinct source recordings.

Order by the SHA-256 hex digest of UTF-8
`vocoroute-n3.0-v1|20260907|<scope>|<speaker>|<utterance>` and break ties by ID.
Omit the utterance field for the `train-speaker` scope. Use
`train-utterance`, `dev-select`, and `dev-listen` for the three utterance
selections. Choose the listening subset after excluding the selection subset.
The ten selected TRAIN speakers are p230, p234, p265, p266, p293, p302, p312,
p323, p326 and p374. The candidate projection is
`runs/vocoroute-n3.0-design/proposed-allocation.json`, SHA-256
`a31455aaa0cdc4f7ea8d39af59c4de5f452a2b6dbc23aa2fdc427eb251a88db1`.
This file is a metadata proposal. The current phase opened no new corpus
audio. Freeze the selected manifest, receipt and output identities before
any future preparation or fit.

| Purpose | Recordings / speakers | Native duration | Complex spectrum bytes |
| --- | ---: | ---: | ---: |
| TRAIN fit | 500 / 10 | 29m 11.55s | 675,140,832 |
| DEV selection | 100 / 10 | 5m 47.32s | 133,897,104 |
| DEV listening only | 10 / 10 | 33.70s | 12,989,160 |
| Total | 610 / 20 unique | 35m 32.57s | 822,027,096 |

In the future CPU preparation job, admit selected mic-2 native FLACs by exact
hash and header. Resample directly from 48 to 24 kHz with the existing
TorchAudio Kaiser pin. Decode gains unchanged. Reject missing or unexpected
files and keep the fixed allocation on failure. Preserve attribution, source
metadata, hashes, speaker groups, rates, lengths and Vocos revision. Report
repeated text separately when transcript identities are available.

Cache the frozen raw `complex64 [513,T]` spectrum, including complex DC and
Nyquist, and the matching mono float32 source-to-24-kHz waveform. Preserve
the complete input for Vocos, and use the right-trimmed sample-zero prefix
of length `256*(T-1)` as the target support. Pin source and output hashes and
the cache generator runtime, record dtype, shape, padding, sample counts and
model/config hashes, and validate each record before first use. Keep targets
out of the inference feature path. Use local indexed arrays for exact
lengths and deterministic streaming order. A verified cache A control and
both arms use the same cached spectrum and iSTFT runtime. A GPU live-backbone
probe must separately show exact same-runtime no-correction parity. Report
CPU-cache versus live GPU drift explicitly if that bridge is used.

The waveform payload is 204,727,636 bytes and the total spectra-plus-waveforms
payload is 1,026,754,732 bytes, approximately 0.96 GiB before headers and
receipts. Stage approximately 2–3 GiB of CPU scratch for a source subset,
one cache, and a verified handoff copy. The selected native PCM16 decoded
payload is 204,727,056 bytes. Compressed FLAC transfer sizes depend on file
inventory. The frozen CPU baseline RTF of 0.0731 suggests roughly 2.6 minutes
of model compute for one 610-example cache pass at the same throughput.
Allow roughly 5–12 minutes of CPU job time for inference, verification and
I/O, with publication overhead measured separately. A waveform cache for
Vocos-generated audio is optional and would add about 0.19 GiB. Cache A's
metrics and synthesize waveforms from spectra when needed.

## Proposed matched dense expert comparison

| Arm | Forward and fitted parameters |
| --- | --- |
| A | Frozen official Vocos plus its native iSTFT. No expert call or optimizer. |
| B | Same base, existing 21,098-parameter dense expert, exact zero log-gain plane, bounded learned phase. |
| C | Same base and initialization as B, with bounded log gain and phase active. |

Use the existing eight base-spectrum feature maps and geometry. Zero the
two correction-output weights and biases at expert construction. B and C
start from a byte-identical expert state and use separate optimizers. Force
B's log-gain output to exact zero on all calls, while C enables both planes.
Keep the log-gain and phase bounds ±0.35 and ±π/4. Keep the native complex
endpoints untouched. The unpadded whole utterance goes through the existing
single dense feature-canvas path. The polar update is
`S' = S × exp(log_gain + i × phase_offset)`, followed by the released
iSTFT. Reference phase contributes supervision through training losses.
The expert receives only features from the frozen predicted spectrum. In
deployment, the upstream Vocos path accepts mel and no reference waveform
or phase target.

Warm up on synthetic inputs in the future approved GPU job and verify
FP32 complex gradients, dense zero parity, and the maximum planned shape.
Use one CPU/GPU device for the corresponding checks, deterministic
algorithms, and no mixed precision. Keep Vocos evaluation mode and
parameters frozen. Only the expert belongs to optimizer state.

For both arms, reanalyze synthesized audio on the native centered
1,024-point STFT and 256-sample hop, with the Hann window and reference
analysis on the same supported length. For one utterance use

```text
L = 1.0 SC + 0.50 L_log + 0.50 D_time + 0.50 D_freq + 0.01 R
```

- `SC = || abs(reanalyzed) - abs(reference) ||2 / max(||abs(reference)||2, e)`.
- `L_log` is the mean absolute difference of natural log magnitudes after
  applying the shared floor `e = 1e-4`. The mean uses all valid nonpadded
  spectral cells. Report both linear and log magnitude error separately.
- `D_time` and `D_freq` use the weighted mean of
  `1 - Re(d_pred * conj(d_ref))`. Form each adjacent phase increment as
  `u[j]*conj(u[i])` for `u[z] = z/max(abs(z),e)`. Use the smaller
  reference-bin energy of the pair, mask pairs with either reference
  magnitude below `e`, exclude DC/Nyquist, and divide by
  `max(sum(ref_weights),e*e)`. A completely unweighted phase term is zero.
  Small predicted magnitude attenuates the phasor and cannot remove
  reference weight. Retain the existing hard-defined coverage diagnostic
  separately from this differentiable loss.
- `R` is the mean over valid interior cells of squared phase and gain
  offsets divided by their squared bounds. B contributes only the phase
  part. Use averaged per-utterance losses and accumulation weights so
  long utterances do not dominate by frame count.

These coefficients are proposed for a single matched feasibility test and
are fixed before fitting. Absolute waveform MAE, absolute phase, and raw
consistency remain evaluation metrics. The prior oracle improved absolute
waveform MAE while some native reanalyzed spectral errors worsened, which
motivates the spectral and phase-difference objective.

## Budget, checkpoint selection and gates

Use deterministic epoch order, one utterance per microbatch, accumulation of
two examples, FP32 AdamW with constant `1e-4`, betas `(0.9,0.999)`,
`eps=1e-8`, weight decay `0.01`, and global expert gradient clip norm
`1.0`. Use the same examples, ordering, seed and loss in both arms. Validate
A and B/C at initialization and on every completed epoch. Cap at four epochs,
**1,000 updates per arm**, and the last common completed DEV epoch. A
budget-stopped run retains matched state, incomplete-epoch progress and exact
stop reasons. It cannot select an unfinished DEV epoch.
Save expert weights, optimizer state, data-order and RNG state, counters,
and the source, cache, and config digests at matched checkpoint boundaries.
Record the frozen Vocos identity in each checkpoint receipt.

The largest selected example has 1,296 frames. The padded expert canvas
tops out at 1,308 × 528. One width-24 FP32 activation at this shape uses
about 63 MiB. Plan roughly 2–4 GiB allocated for dense FP32 expert
backpropagation, iSTFT, workspace and allocations. Confirm the actual
peak on representative and maximum-size synthetic input. Use initial
admission ceilings of 6 GiB allocated and 8 GiB reserved. Aggregate
compute is about 1.94 trillion expert forward MAC per TRAIN epoch and
about 50 trillion MAC for both arms across training and DEV under a
3× forward estimate for training. Backend, FFT, streaming and overhead
depend on the runtime.

For planning, 0.10–0.25 seconds per training microbatch and 0.04–0.12
seconds per DEV forward imply approximately 7–19 minutes compute for
4,000 training example presentations plus 900 DEV presentations.
Reserve additional setup and checkpoint time. Propose one private GPU
notebook, one approved T4 device on `cuda:0`, a **21-minute internal
admission deadline**, **25-minute notebook timeout**, and a **30-minute
total planned GPU charge ceiling**. These are estimates and a later
approval request. Verify availability, current quota, observed step-time,
runtime pins, peak memory and save margin before actual fit. Decline
admission if paired work cannot fit. Use an approved existing code/model
resource where possible, otherwise one private pinned code/weights input,
one private TRAIN/DEV-selection cache input from a CPU preparation
notebook, and the one GPU notebook with outputs. Keep listening-only
items out of the GPU training mount and render them with selected
checkpoints in a separate approved local or CPU session. Attach no raw
full corpus or held-out audio to fitting jobs.

### Acceptance and stopping

Use macro means across the ten DEV speakers, giving each speaker equal
weight. Freeze A's denominators on the same 100 examples. Select the
earliest eligible completed epoch minimizing
`J = mean(SC/SC_A, D_time/D_time_A, D_freq/D_freq_A)`, computing terms from
macro means with denominator floors of `1e-4`.

1. **Identity and mechanics.** Require exact same-runtime released Vocos,
   adapter K=0, dense-zero spectrum and waveform parity. Check shape,
   lengths, raw endpoints and reference-independent inference inputs.
   Check frozen parameter and buffer bytes at start and at checkpoint
   boundaries. No Vocos gradients or optimizer membership. Require
   finite losses, gradients and weights and nonzero finite expert
   head gradients at the smoke check.
2. **Eligibility.** Require at least 3% improvement in J and at least
   5% improvement in one of the two phase-difference errors. Each of
   SC and both phase-difference errors may worsen by at most 1%.
   Log magnitude, absolute phase, native raw consistency and waveform
   MAE may each worsen by at most 3%. At least seven of ten DEV
   speakers must improve in their paired J and no speaker may worsen by
   more than 5%. Report per-utterance and per-speaker spread, defined
   phase energy coverage, and edge/interior consistency.
3. **Signal safety and timing.** Require zero nonfinite bins/samples,
   zero PCM16 out-of-range samples, exact output lengths and zero added
   raw cap crossings beyond the documented FP32 margin. Monitor
   envelope alignment at sample zero, without any shift. Require the
   frozen pair timing checks for the listening release. Report low
   coverage as insufficient evidence and keep the cohort fixed.
4. **Experimental stopping.** Stop both arms on an identity failure,
   nonfinite state, or unusable memory/time margin. Stop after two
   completed DEV epochs with J more than 5% above A in either arm.
   Compare matched epochs and update counts. If no checkpoint clears
   the numerical gates, retain A and label both expert arms exploratory.
5. **Blinded listening.** Use ten separate DEV listening IDs, a common
   analysis band and identical sample-zero playback, a balanced A/B/C
   order, unchanged gains and separate keys. Require all ten gated
   sets and two listeners for the proposed pilot judgment. For each
   expert versus A, require at least 18/20 usable ratings, at least
   16/20 preferred-or-tied ratings, and fewer than two recordings
   showing a newly repeated artifact across listeners. Report all
   counts, ties and preferences independently of the numerical gates.
   This small listening gate supports a pilot decision. Equivalence
   claims and generalization are outside the evidentiary scope.

## Later intervention and router gate

After selecting a useful trained expert, measure each selected patch's
actual signed utility using the frozen expert weights, iSTFT and
reanalysis. Use the predeclared same affected support and later score
actual joint selections at equal K. Use reference-aware error ranking as
a diagnostic comparator. Evaluate a deployable base-only error proxy
separately if used. Compare intervention ranking with raw energy,
seeded random across multiple draws, and uniform grid coverage. Report
negative benefits, selected versus dense benefit, nearby interactions,
paired DEV results and actual dispatched calls and latency. Begin with
low budgets such as K=1 and 4, then add a larger equal-budget point only
within the declared compute budget. An independently defined pool should
cover low-energy and edge tiles as well as high-energy tiles, because
energy preselection limited the N2C oracle.

Prioritize the phase-only arm, retain the joint arm as a matched
ablation, and use frozen Vocos as the fallback. The N2C oracle found
waveform headroom without a listener preference, and energy selection
captured 99.1% of its K=4 joint waveform-MAE gain. Require utility of a
trained expert and a reproducible margin above the strongest equal-budget
simple policy before allocating data or compute to a learned router.
