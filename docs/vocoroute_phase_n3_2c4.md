# N3.2C.4 cap-aware spectral refinement

## Evidence and cause

The N3.2C.3 paired run stopped under the original selection-DEV signal gate after 250 updates per arm. Arm B had J = 1.000138. Arm C had J = 0.997317 and introduced 23 raw spectral-magnitude cap crossings across 12 selection-DEV examples. The saved checkpoint contains both experts, optimizer states, per-record metrics and crossing counts. It contains neither complex-bin values nor per-bin residuals. Which specific base magnitudes, gains and angles produced the 23 real crossings is unresolved. The failed run and its numerical and perceptual conclusions retain their original identity.

The official Vocos 0.1.0 `ISTFTHead.forward` clips the exponentiated magnitude at 100 before constructing cosine/sine complex components. `VocosAdapter.spectrum` mirrors this computation. The gate in `n3_expert.evaluate_prediction` counts a new crossing when `abs(Z_corrected) > T` and `abs(Z_base) <= T`, where `T = 100 + 4 * eps(float32) * 100 ≈ 100.000047684`. It measures the raw complex spectrum before synthesis. A crossing is independent of waveform clipping. The stop and eligibility checks in `n3_train` retain this gate.

`PhaseExpert.forward` proposes log gain in ±0.35 and phase correction in ±π/4. The former implementation multiplied interior complex bins by `polar(exp(g), phase)`. A sufficiently positive gain raises a near-cap magnitude beyond the head cap. Both recorded experts evaluated through dense inference, so tiled fusion did not cause their recorded crossings. DC and Nyquist were copied through unchanged. A unit-modulus phase rotation preserves magnitude in exact arithmetic. FP32 complex rotation can cross the safety ceiling when the baseline itself is at the edge of the tolerance. The nominal cap leaves a floating-point margin for ordinary phase-only bins. The corrected application handles the marginal case explicitly.

## Common residual application

Let `M = 100`, `T` be the original safety ceiling, `m = abs(Z_base)`, `g` the predicted or fused log gain, and `p` the predicted or fused phase. For each interior bin, compute

```text
d = clamp(m, M * exp(-2 * 0.35), M)
s = min(exp(g), M / d)
Z_candidate = Z_base * polar(s, p)
Z_out = Z_candidate * (M / abs(Z_candidate)) if m <= T and abs(Z_candidate) > T
Z_out = Z_candidate otherwise
```

The lower denominator clamp keeps division finite at zero and leaves the entire positive-gain range available on quiet bins. For `m <= M` the headroom constrains upward gain to the nominal cap. For `m >= M` the maximum permitted scale is one, which preserves the baseline at zero correction and permits negative gain. The final projection only closes a new floating-point crossing. Its target is nominal `M`, leaving the existing tolerance for FP32 re-rounding. An already over-ceiling baseline retains its original identity at zero correction. The same native DC and Nyquist complex coefficients pass through.

`DenseExpert` opts in to the cap constraint. `predict` and dense inference apply it after computing the full proposal. Sparse inference applies it after fixed-denominator taper fusion, so a residual outside selected support remains zero. `K=0` bypasses the expert and the cap application. Phase-only `MaskedExpert` still emits exactly zero log gain. Its residual phase is retained, with the roundoff guard only when needed. The standalone N1 refiner and archived N2C oracle continue to use their original unconstrained application.

The loss still penalizes the proposed residual using the original coefficient, even when the synthesis path caps positive gain. This preserves the penalty on a proposal that would otherwise be hidden by saturation. The cap adds no parameters. It adds pointwise work over the interior grid and performs no additional expert convolutions. Targets and reference phase remain outside prediction.

## Local CPU evidence

The saved epoch-1 weights were loaded for synthetic inference only. On a deterministic 49-frame test grid, the historical joint application crossed the cap at 594 bins with base magnitudes 99.101532–100.000008 and proposed log gains 0.00001645–0.03094188. The corrected dense path and three-tile path had zero crossings. This reproduces the positive-gain mechanism with the actual weights, while the original 23 selection-DEV crossings remain observable only as saved counts. The phase-only expert had zero crossings on this nominal-cap fixture. The tests also reproduce a pure-FP32 crossing by deliberately placing baseline magnitudes at the safety ceiling and checking a unit-scale rotation.

The focused CPU suite with the pinned official Vocos checkpoint enabled passed 121 tests. It covers finite differences for gain, phase, and base magnitude away from nondifferentiable boundaries, plus silence, subnormals, negative gain, unit-gain identity, old-path crossing reproduction, trained dense and all-tile backward parity, K-selected dispatch, 1,296-frame optimizer steps for both arms, frozen-backbone integrity and exact pending-gradient resume. On a separate trained 49-frame active-cap FP32 fixture, maximum errors across the two arms were `1.079e-5` for the spectrum, `5.215e-8` for the waveform, `5.376e-6` for input gradients, and `2.861e-6` for parameter gradients. Both arms dispatched `[3, 1, 64]` for selected, dense and all-tile calls. The existing tolerances apply.

Both experts retain 21,098 trainable parameters. A one-thread Torch `2.9.0+cpu` microbenchmark of residual application alone measured legacy/corrected medians of 1.022/3.610 ms at 49 frames, 4.983/19.822 ms at 308 frames, and 29.647/94.648 ms at 1,296 frames. These timings exclude feature extraction, convolutions, iSTFT and GPU execution. Future live admission must measure the corrected CUDA path again.

## Calibration and protocol

The zero head reproduces the frozen base spectrum and synthesized waveform exactly. Below the active cap the gain derivative at initialization is the legacy derivative. At an exact unit-scale tie, `torch.minimum` splits the derivative, so the derivative with respect to the proposed gain is half the legacy value. In the saturated positive-gain region that derivative is zero, and valid negative gain and phase retain their gradients. These local changes can alter the per-loss joint-expert gradient norms and cosines. Phase-only gain stays masked.

The fit protocol now binds the named gain policy, nominal cap, and unchanged safety ceiling. The protocol digest and fit source closure change. The calibration and authorization schema formats stay the same. The existing verifier requires the calibration protocol to match the fit, so the historical TRAIN-only calibration remains evidence for the old experiment and cannot authorize the corrected fit. An independent reviewer needs a new TRAIN-only calibration on the same ordered 20 examples with the original coefficients, followed by a new authorization and separately supplied SHA-256. This phase does not recalibrate on real audio, change weights using DEV feedback or issue an authorization.

The corrected protocol SHA-256 is `975d86ff3368efd0d18e9d7ef89540280bb8b17b9ac9d3cd87e9a4ec292f83d2`. The expected corrected RECORD closure is `5e6b276e110434111527678a311753e83a64b28bb5f62d3614e2acfac16e931c`. Its calculation uses the verified previous archive bytes with LF-normalized overlays for the four changed source modules. Recompute it against the actual user-created archive. The raw Windows worktree hashes differ under local line-ending conversion.

The frozen Vocos model and its native spectra, sealed TRAIN/selection-DEV cache and producer provenance, allocation, original RECORD artifacts, and listening-only/held-out boundaries retain their existing identities. The historical fit receipt and checkpoint are retained for audit. Both corrected experts must start fresh from the matched initial seed. The new run retains the original 500 TRAIN and 100 selection-DEV examples, AdamW settings, seed, four epochs, 1,000 updates per arm, loss coefficients, DEV gates, matched exposure and checkpoint selection rules.

## Future recorded execution

After an independent review, use an existing user-created commit and verify the archived source bytes and closure before staging. Reuse the verified model and cache attachments. Bind the corrected closure, policy, fresh TRAIN-only calibration and independent authorization to the wrapper. Exercise the active cap and unchanged parity tolerances on the pinned CUDA stack and retain the complete live admission on the authorized fit cache. Keep the 21-minute internal deadline, 60-second saving margin, 25-minute Kaggle timeout and 6/8 GiB memory caps. Recheck actual available GPU quota before handoff. The user submits through **Save Version → Save & Run All**. Flag any image or numeric timeout setting that cannot be independently verified. Local synthetic results establish mechanics only. Selection DEV motivated this engineering correction, and generalization and perceptual eligibility still require separate evidence.
