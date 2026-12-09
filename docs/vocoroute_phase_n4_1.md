# N4.1 exploratory VocoRoute-P routing prototype

N4.1 uses the frozen joint expert from N3.2C.6 epoch 4 as an exploratory component. Its selection-DEV J was 0.991236, a 0.876% improvement, with gains for all ten selection-DEV speakers and zero new magnitude-cap crossings. It remained ineligible under the preregistered N3 thresholds. N4.1 leaves that decision and the forensic pipeline intact. No real speech or perceptual claim follows from the synthetic prototype.

## Inference path

The local loader verifies the 2,855,894-byte paired checkpoint against file SHA-256 `801582337f0213238869fd84895149c8bb45522a318dc13d5d2745c9cee85393`, its committed payload and the independently recorded joint epoch-4 tensor digest `8cabe06fa6c06b396b03ac198415cc8346993387091c15f9def1bd538f408907`. It checks the fit identity and loads only the frozen joint epoch-4 expert. The official Vocos config, checkpoint, parameter and buffer identities are verified separately. Vocos has 13,531,650 parameters, the joint expert has 21,098, and the router has 577. Only the router has an optimizer path in N4.1.

The router pools the existing eight base-spectrum maps over each valid 16 × 32 core. It concatenates eight means and eight population standard deviations. Partial cores exclude padding. A shared `Linear(16, 32) → GELU → Linear(32, 1)` predicts signed utility. Router feature normalization and the positive label scale use fit labels exclusively. Stable descending rank breaks ties by increasing tile ID. Fixed K and optional rejection of nonpositive predicted scores are independently selectable.

The existing `DenseExpert.refine_selected` receives the chosen IDs before expert computation. With K=4 it receives four 8 × 28 × 48 context tensors. Fusion keeps the existing denominators, taper, endpoint identity, cap guard and native iSTFT. Convolutions run only on those patches. Feature extraction and post-fusion output still touch the full spectral grid. K=0 returns the original spectrum and waveform without scorer or expert calls. Dense is a separate control.

## Counterfactual utility

N4.1 runs the actual expert once per candidate, applies the existing bounded correction, synthesizes at native 24 kHz, and reanalyzes with the official 1024-point window and 256-sample hop. Each before/after score uses the same full native waveform prefix and reference STFT, with no timing shifts. The objective is spectral convergence plus 0.5 log-magnitude MAE plus 0.5 temporal and 0.5 frequency energy-weighted circular phase-difference loss. The reference STFT is reused across interventions. Gain-penalty terms are excluded from this reconstruction objective. A single whole-utterance domain makes utilities comparable across patches and supports actual joint comparisons. This is a separate objective from the earlier N2C.2 local waveform-MAE study.

The JSON evidence preserves signed `baseline loss − corrected loss`, including zero and harmful changes. `|utility| ≤ 1e-7` is the reporting bin for near zero. Candidates cover energy rank tertiles, four frequency bands, early/middle/late time rows and edge/interior geometry. Each available marginal category gets a turn before the seeded round-robin over occupied strata. Half-overlap edges still follow the existing fusion implementation. Pool/frame counts and stratum coverage accompany each utterance. The pool is the full grid when it fits the limit and is explicitly restricted otherwise.

Oracle ranks isolated measured utility. Energy ranks mean unlogged core power. Five seeded random orders and a deterministic maximin grid order provide controls. Every policy uses the same pool and K=1 and K=4 budgets. The K=4 output is actually synthesized and rescored. `interaction` is joint utility minus the sum of its isolated utilities. The oracle is a reference-assisted ranking diagnostic and has no role in inference. Scoring also records waveform MAE, endpoint identity, PCM16-range excursions and new cap crossings. Nonfinite or length-mismatched outputs fail the score path.

## Local demo and synthetic verification

From the repository root, run in PowerShell with the existing CPU environment. The synthetic artifact can be regenerated into a fresh directory with `python -m vocoroute.n4.experiment synthetic` and the same `--model` and `--expert` arguments.

```powershell
$env:PYTHONPATH = Join-Path $PWD 'src'
$env:HF_HUB_OFFLINE = '1'
$python = '../vocoroute-vocos-env/Scripts/python.exe'
$example = 'runs/vocoroute-n4.1/synthetic-final'
$receipt = Get-Content "$example/synthetic-evaluation.json" -Raw | ConvertFrom-Json
& $python -B -m vocoroute.n4.demo `
  --model 'runs/vocoroute-n2c1/official-model' `
  --expert 'runs/vocoroute-n3.2c6/manual-150516018-v1/paired-state.bin' `
  --router "$example/router.pt" --router-sha256 $receipt.router_sha256
```

Open `http://127.0.0.1:8765/`. Choose a generated non-speech tone or provide a mono 24 kHz WAV up to eight seconds. The browser sends the file to the loopback server in memory. The service returns actual float WAV samples, the base spectrogram, selected core rectangles, actual sparse patch count, dense call count, synchronized native inference time and evaluation against the input prefix. The timing includes Vocos inference, routing, refinement and synthesis. It excludes dashboard plotting, metrics, serialization and HTTP. The learned mode identifies its synthetic training origin.

The synthetic exercise uses the pinned official Vocos and the actual joint epoch-4 expert. Eight generated tones supply fit labels and two separate generated tones supply engineering checks. Some targets use the frozen baseline and others use actual sparse interventions to make signed behavior testable. Those targets are constructed fixtures. They establish the numerical pipeline and cannot establish performance on speech. The demo normally scores against the unmodified input signal. The synthetic evidence includes the actual signed labels, checkpoint and equal-budget outcomes under `runs/vocoroute-n4.1/`.

The 192 generated fit labels contained 20 positive, 170 negative, and two near-zero utilities. Over 200 CPU optimizer steps, normalized fit MSE fell from 1.000474 to 0.017198. The learned scorer's mean utility across the two separate generated tones was −0.00744 at K=1 and −0.00875 at K=4, compared with +0.00632 and +0.02142 for the reference-assisted ranking. Energy yielded −0.00690 and +0.01065. The learned policy therefore demonstrates working inference with weak transfer in this fixture setup. One oracle K=4 case measured +0.04432 jointly against +0.02695 from summing its isolated interventions. Those two examples cover 24 of 32 tiles each. The longer sampling fixture tests time interiors and partial edge coverage.

The loopback HTTP smoke test loaded the actual weights, exercised all five modes, and saw a 4 × 8 × 28 × 48 expert input in each K=4 sparse mode. K=0 made zero expert calls and returned the exact baseline audio bytes. Repeated learned K=4 calls returned identical IDs and audio. The JavaScript passed `node --check`. Six focused tests passed, including cap-active dense/all-tile comparison, exact bypass, signed labels and checkpoint checks. [Synthetic results](../runs/vocoroute-n4.1/synthetic-final/synthetic-evaluation.json) · [HTTP smoke](../runs/vocoroute-n4.1/dashboard-smoke/http-smoke.json)

## Frozen real-speech experiment handoff

The pinned TRAIN/selection-DEV cache is saved notebook 150042560 v1, with seal `a7f7862142ad7923644e0b1c89138bf96329a886b03e72a325107ce29a03ecac`. The cohort book `runs/vocoroute-n4.1/cohorts.json` comes from its existing metadata, SHA-256 `006e8d89d220dad9b63a24b30f4b95829eab49dea3ec56562595e1dd20ed8983`. It selects two recordings per selection-DEV speaker and four per TRAIN speaker, deterministically ranked by SHA-256 with seed 20260907. The 20 selection-DEV and 40 TRAIN recordings have disjoint speakers. Selection DEV was used during N3 expert assessment, so this is a development diagnostic. Reserve the independently frozen router roles for any later confirmatory work.

After source review and the user-created commit, use the existing Kaggle harness to stage RECORD source from that commit. Reuse the sealed fit-cache output, the pinned official Vocos and the verified offline wheelhouse. Attach the exact paired checkpoint under a private pin or reuse its precise notebook-output file only if the mount can be restricted to the authorized artifacts. The workflow needs the checkpoint input and these already prepared data, with no regeneration. Use CPU and the verified offline environment for the first bounded diagnostic. The notebook can run `freeze --role select` first to materialize ordered per-utterance candidate IDs and parameters, seal the plan, and then run `diagnostic --plan ... --plan-sha256 ...`. Both commands receive the same `--cache`, `--manifest`, `--allocation`, `--model` and `--expert` inputs. Use distinct `--output` paths. Put the plans, artifacts and hashes in notebook output. The user saves and runs the private notebook manually with Internet Off.

Treat oracle headroom as useful for a prototype only if, at a frozen K, the speaker-macro utility is positive, exceeds energy, uniform and the mean of the five random draws, beats each of those three comparators for a majority of selection-DEV speakers, and every reported intervention is signal-safe. Report both budgets, all five random draws, and signed per-speaker margins. A failure leaves the synthetic prototype usable and ends the exploratory fit path. A pass justifies a separate TRAIN phase. Run `freeze --role fit`, then `labels` with its independent plan hash. The TRAIN cache reader refuses selection-DEV payload access. Fit from those labels with `fit --labels ... --labels-sha256 ... --cache-seal ... --output ...`. `fit` refuses selection-DEV labels and checks recorded TRAIN identities against the sealed cohort. A later `diagnostic --router ... --router-sha256 ...` can evaluate the TRAIN-fitted scorer on the same development protocol. Inference on the unrestricted grid is a separate scope from same-pool comparisons.

The local phase freezes cohort membership using metadata only. Real candidate IDs depend on cloud-resident base spectra. Real-speech utility, the headroom decision, a real-speech-trained router and later RECORD staging remain pending. No held-out or listening-only files are needed.
