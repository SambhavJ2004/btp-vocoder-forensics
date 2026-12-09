# N4.3 baseline-safe benefit routing

N4.3 amends TRAIN admission and adds an adaptive budget sweep. N4.2 remains an immutable RECORD experiment. Its reference-assisted oracle gate passed on selection DEV at K=1 and K=4, and the original TRAIN safety gate stopped fitting. The frozen N3.2C.6 epoch-4 joint expert remains exploratory and numerically ineligible under its original expert-selection protocol.

## TRAIN admission and local CPU fit

`vocoroute.n4.baseline_safe` verifies the completed N4.2 run receipt, train plan, original label bytes, original ordered 40-record roster, role, frozen model identities and the historical cache seal. Screen each original recording using only the frozen baseline counters. Exclude the entire recording for failed baseline safety regardless of any signed benefit. Reconcile all retained patch identities and signed labels with the pinned source. Any retained intervention that changes the native endpoints, adds magnitude-cap crossings, leaves the PCM16 range or has a nonfinite quality metric blocks all optimization. No replacements or clipping are permitted. The existing N4.2 admission stays unchanged.

`p230_044` alone failed baseline safety. The frozen baseline already had two PCM16-range excursions. Every one of its 48 recorded isolated interventions also had two, and none added a magnitude-cap crossing. The N4.2 evidence records counts. Excursion positions, magnitudes and worsening cannot be recovered from those counts. The optional `--inspect-exclusions` stage uses the original TRAIN-only sealed spectrum to measure those details before loading selection DEV. It never emits audio.

The existing 577-parameter 16 → 32 → 1 GELU router keeps the same TRAIN feature standardization, RMS utility scaling, seed `20260907`, and 200 full-batch CPU AdamW optimizer steps at a constant `0.005`. The 39 retained utterances span 10 speakers and provide 1,872 isolated patch examples. The local CPU fit used Python 3.13.9 and Torch 2.9.0+cpu with two threads. No selection DEV was used to fit or tune it. The saved checkpoint uses the existing bounded, digest-checked `weights_only=True` loader and is round-trip checked before reporting success.

| Verified local TRAIN quantity | Value |
|---|---:|
| Positive / negative / near-zero labels at ±1e-7 | 1,505 / 357 / 10 |
| Minimum / median / maximum signed utility | −4.25875e-4 / +1.27554e-5 / +1.50716e-3 |
| Mean signed utility | +2.26397e-5 |
| Scaled MSE before → after 200 updates | 1.094524 → 0.486101 |
| Scaled TRAIN MSE reduction | 55.59% |
| Raw TRAIN MSE after updates | 3.41770e-9 |
| TRAIN Pearson correlation | 0.695463 |

| Identity | SHA-256 |
|---|---|
| N4.2 receipt, notebook 150694805 v1 | `8e132041f74c03ab714241209e86477c2dfe530f1351622411d236b5af053f22` |
| Original TRAIN labels, file bytes | `526990af66fa80d95a0144c2bddc9482d23194733cab76776a4b8d153d85aa86` |
| Historical fit-cache seal | `a7f7862142ad7923644e0b1c89138bf96329a886b03e72a325107ce29a03ecac` |
| Revised cohort, canonical JSON | `4df56b8ca6a7e27f0f5621ec3beb3eb2a3486aede2ef07cad160d196f57910d3` |
| Revised labels, canonical JSON | `e44499dfd9cd8b63e74792ee1e9a02b5f02ca4b0dade5dd6bbedbed6bfabc0b4` |
| Amended admission, file bytes | `91dca0e9d088d5817a1057ff42bdd6f05b48a20b046e0290605c1589330d1b88` |
| Local TRAIN-fitted router, file bytes | `2c699b8740f8f0f0281763cf9d5a5ef4d6a27edb9d23174f40aec79db930dfb0` |

These are TRAIN fit statistics. A Windows checkpoint demonstrates local execution and is labeled provisional until the manually saved RECORD reproduction. It does not establish selection-DEV routing utility or a perceptual improvement.

## Matched budget sweep

`vocoroute.n4.budget_sweep` freezes the plan before inference and uses the original 20 selection-DEV recordings from ten disjoint speakers. K is fixed to 0, 1, 4, 8 and 16. The original 48-candidate pools, original isolated utility labels and five seeds (705, 1207, 20260907, 73019, 1801) are pinned. All K=0 policies share one exact zero-dispatch control per scope. Include dense refinement, energy, uniform, five random controls, fixed learned and adaptive learned within each scope. Reference-assisted oracle ranking is restricted to the same frozen pool as its comparators. Its selections are evaluated as actual joint interventions, including joint-minus-sum effects. The unrestricted scope includes deployable policies across the full grid.

Adaptive selection scores all eligible tiles once and executes up to K patches with scores strictly above zero. Candidate ID resolves ties. The scope threshold remains fixed at zero. This is a single selection followed by dispatch. The expert hook records `[K_actual, 8, 28, 48]` for sparse calls and an empty list at zero. Quality uses the original score on native synthesized and reanalyzed outputs (spectral convergence plus 0.5 each for log-magnitude, temporal phase and frequency phase), with waveform MAE reported separately. Harm is utility below −1e-7, with the strictly-negative count also reported. Report every output's signal checks and pair-level timing result and the common baseline-aligned sensitivity subset. A change in recorded baseline alignment classifications blocks a final sweep summary. Unsafe configurations remain visible and cannot enter the Pareto frontier.

Per-record JSON, all-20 speaker-macro tables, matched fixed/adaptive and learned/heuristic differences, actual dispatch and zero-patch counts are written to the run directory. Warmed CPU timing uses the shortest, middle and longest recordings by pinned frame counts, two warm-ups and three measurements per condition and recording. Each measurement starts from the same cached complex spectrum and covers selection, expert dispatch, fusion and native synthesis. The matching three-record quality table and nondominated configurations are separate by scope. This boundary excludes Vocos feature extraction and backbone, cache input and quality scoring. The reference-assisted oracle receives quality measurements without a deployable timing row. The matched sweep remains pending the manually submitted RECORD notebook.

## Mel inference and loopback dashboard

`vocoroute.n4.mel_api.synthesize_mel` consumes official 24 kHz Vocos FP32 log-mel `[1, 100, T]`, FFT/window 1024 with centered padding, hop 256 and safe-log magnitude convention. Supply mel features generated by the official extractor or an exactly compatible frontend. WAVs and reference phase are unnecessary at inference. Returns the native waveform, corrected spectrum, selected patch IDs, rate and requested budget. The native `(T−1)×256` support, endpoints, finite outputs, original magnitude cap and PCM16 range are checked. The cap-aware expert is required for refinement; fixed/adaptive K=0 bypass it exactly.

`vocoroute.n4.adaptive_demo` reuses the local dashboard and the three hash-verified N4.2 demo WAVs, when the saved manifest is provided. It runs a separate frozen baseline request for comparative metrics and playback. Its primary inference latency is separate from the extra baseline request and quality scoring. Choose **Learned** with the checkbox off for fixed dispatch, or on for positive-only adaptive dispatch. The dashboard identifies the local TRAIN-fitted router and exploratory expert. It rejects an unsafe result without clipping.

## Manual RECORD handoff

After the user creates the N4.3 commit and pushes it to `origin/main`, stage it with the repository RECORD harness. Verify the exported archive against committed blobs, the six reviewed files and historical source closure. Stage a new private N4.3 code dataset and read back its numeric ID, exact saved version, SHA-256 and file sizes. The unrelated working-tree `.gitignore` edit stays out of the archive. The local handoff folder `runs/vocoroute-n4.3/` contains the post-commit staging and notebook preparation procedure. Until the user-created commit and private code readback exist, no importable RECORD notebook can truthfully identify N4.3.

Preserve Private visibility, Accelerator None, Internet Off, two deterministic FP32 CPU threads, the approved 1,500-second internal budget and an intended 1,800-second external timeout. Reuse Kaggle CPU image `gcr.io/kaggle-images/python@sha256:7de5e1496c568335455c8bb1f86f5c36f0591e87e92e9aa9f0eefcd07f227c66` with verified Python 3.13.18, Torch/TorchAudio 2.11.0+cpu and three preverified offline wheels imported without installing. The notebook checks versions, package fingerprints and zero CUDA devices. Check whether the Kaggle editor exposes the exact image and timeout before saving. Confirm the saved settings and source versions independently at closeout.

| Private Kaggle attachment | Identity |
|---|---|
| N4.3 RECORD code | New attachment, pending user-created commit and private readback |
| Official Vocos | Dataset 14087006 v1, `sambhavjainsj/vocoroute-n3-2a-official-vocos` |
| Offline wheels | Dataset 14086992 v1, `sambhavjainsj/vocoroute-n3-2a-offline-deps` |
| Paired checkpoint with exploratory joint epoch-4 weights | Dataset 14192237 v1, `sambhavjainsj/vocoroute-n4-2-joint-epoch4` |
| Sealed TRAIN and selection-DEV cache | Notebook output 150042560 v1, `sambhavjainsj/vocoroute-n3-2a-fit-cache` |
| Parent N4.2 receipts, candidate pools and labels | Notebook output 150694805 v1, `sambhavjainsj/vocoroute-n4-2-benefit-routing` |

The one CPU experiment rederives TRAIN admission and fits before reading selection-DEV payloads. It saves the router, receipts, frozen sweep plan, excluded baseline excursion findings and a per-recording sweep. The final summary requires a completed, verified cohort. Outputs are written under `/kaggle/working/n4-3-budget-sweep`. The user submits through **Save Version → Save & Run All**. The evaluated policies remain exploratory even if their numerical benefit is positive.
