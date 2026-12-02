# VocoRoute-P N2B.5 expanded training feasibility

## N2B.4 listening closeout

All 24 primary WAV digests matched the primary condition key, the full condition key, and the N2B.4 integrity record. Primary key SHA-256 was `b484eefe66b62973d156134fc8278237c222472a46d3eeab991de1e747ccfc07`.

| Set | DEV speaker and recording | Conditions in clip order 1–6 | Best | Marked usable |
| --- | --- | --- | --- | --- |
| 1 | p227, `p227_138` | C, A, B, D, epoch 19, reference | Reference (6) | Reference (6) |
| 2 | p257, `p257_366` | D, reference, A, epoch 19, C, B | Reference (2) | Reference (2) |
| 3 | p297, `p297_170` | B, C, epoch 19, A, reference, D | Reference (5) | Unassessed |
| 4 | p275, `p275_045` | Reference, epoch 19, D, B, A, C | Reference (1) | Unassessed |

All five remaining clips in each row were marked worst. The listener described all five generated clips in set 1 as echoing, robotic, and nonfluent. The set 2 note was “echo+robotic” at set level. Sets 3–4 had no artifact notes.

| Condition | Best | Worst | Marked usable among the two assessed sets |
| --- | ---: | ---: | ---: |
| Reference | 4 | 0 | 2/2 |
| Original epoch 19 | 0 | 4 | 0/2 |
| A | 0 | 4 | 0/2 |
| B | 0 | 4 | 0/2 |
| C | 0 | 4 | 0/2 |
| D | 0 | 4 | 0/2 |

This four-utterance assessment showed no meaningful generated improvement or listening basis to prefer another arm. Use D as the numerical starting candidate for the scale test. Its selected epoch had weighted DEV objective 0.7727283, common reconstruction loss 0.7453633, raw magnitude loss 0.3995867, reference-normalized consistency 0.7101142, and raw-relative inconsistency 0.6687385. Preserve the starting weights separately for comparison if expanded fitting worsens the result.

| Arm D initialization evidence | Identity |
| --- | --- |
| Source | `sambhavjainsj/vocoroute-n2b4-fine-tune-d`, notebook 149085225, version 1, selected epoch 10 |
| RECORD commit | `a9c0db37b47f59d9d5b98bdfd356e8e6f3be77db` |
| Kernel receipt SHA-256 | `0e1668cb034853abfbbd84fc422f5d307aa4419b8e4e6f0d7c7d5f3222801a32` |
| Protocol SHA-256 | `d4356a932723f6f4cdfdc60b7af6d71740e0d887c5ad2280fdac8efa2fa704e6` |
| Inference receipt SHA-256 | `3229c545a82a511746ef74a5f108801b38d6727e210be751943b6e9f57677872` |
| `base.pt` SHA-256 | `7c6c9ebd7bfedeeb2e9e6d7b16cac7f83f8634d32897e82afdd99d2b0c168d40` |

## Corpus and cloud attachment

The saved private source is `sambhavjainsj/vocoroute-vctk092-n2b0-train-dev`, notebook 147338652, version 1. Expanded manifest SHA-256 is `ebca098a7c7d29d2defd732cc36fdce743c940fda31b7a2dd54313f9bbd5df40`. Freeze SHA-256 is `39ae136dbf240762a8c2abd38e39f8c56f9d246cd191c6f7dae014400808ec6b`. Local verification loaded the two pinned manifests and found all 1,000 pilot TRAIN rows and 200 pilot DEV rows as exact matches within their expanded roles. The training loader enforced disjoint speaker and source groups, unique paths, and unique recording-byte identities. The earlier N2B.0 audit found 1,145 distinct shared normalized transcripts, affecting 3,410 TRAIN and 1,419 DEV utterances. The development protocol measures speaker-disjoint performance and includes repeated text.

| Role | Utterances | Speakers | Prepared samples | Duration | Native and prepared bytes |
| --- | ---: | ---: | ---: | --- | ---: |
| TRAIN | 12,000 | 60 | 899,976,597 | 11 h 20 m 15.27 s | 3,295,614,161 |
| DEV | 2,000 | 10 | 147,274,042 | 1 h 51 m 19.09 s | 537,228,213 |

After separate approval, use the saved notebook output as the sole corpus input to a private CPU projection. Run `python -B -m vocoroute.expanded <saved-n2b0-train-dev-root> <fresh-expanded-output>` from the approved code snapshot with the project source on `PYTHONPATH`. The projection copies only the expanded native FLAC and prepared WAV pairs listed in TRAIN/DEV rows, plus `manifest.json`, `dataset-receipt.json`, `freeze.json`, `source/resampling-receipt.json`, and `source/license_text.txt`. Preserve its receipt outside the files selected for the dataset. The saved file index lists every required file. The projected mount must contain 28,005 files and 3,841,964,767 bytes (~3.58 GiB). Its path-to-SHA inventory digest is `ff1026aebc2239d60d23492b73e364e5b4103328afe7f041b70ec71715c84296`. The corpus dataset receipt digest is `506e484c72d60de7f2b83ac4551bb21df413278f7d9f14bc7486099be3e714f5`.

Publish the projected directory as `sambhavjainsj/vocoroute-vctk092-n2b0-expanded`, private version 1, using cloud-side transfer. Confirm whether the platform can preserve the tree directly. If a ZIP is needed, use a ZIP-only handoff with flat archive-root placement. Check the saved mount after expansion and the dataset version independently. A copy plus ZIP can require ~7.16 GiB of scratch, so reserve at least 9 GiB free and verify platform storage before a job. Keep all audio transfers on Kaggle. The training notebook mounts the sealed code, this expanded dataset, and a private Arm D bundle with only `base.pt` and `checkpoint.json`. Exact inventory, metadata, content hashes, and audio headers are checked before fitting. The manifest retains held-out role metadata and the attachment excludes held-out recordings, the raw archive, pilot material, and unrelated files.

## Frozen training and evaluation

Training starts from the verified 566,144-parameter weights with fresh AdamW and exponential scheduler state. The fixed LR is 0.0001 with gamma 1, seed 20260907, batch size one, deterministic FP32, and two visible T4s using `cuda:0`. The full training objective is the original weighted reconstruction objective plus Arm D’s 0.069207 raw spectral magnitude and 0.007811 reference-normalized consistency terms. Both phase-difference terms remain at 0.05. The objective callable, its coefficients, and its loss implementation digest match Arm D. The frontend, model, optimizer defaults, and historical loss functions are reused.

Evaluate all 2,000 DEV utterances on the Arm D start before the first update and on every completed epoch. Save that anchor result separately, with per-speaker and per-utterance records and an initialization listening render. Fit TRAIN only for at most four epochs and 48,000 cumulative updates. Select the earliest completed epoch with the minimum mean original weighted DEV objective. Track common reconstruction, the original objective, both added terms, raw-relative inconsistency, projected phase and magnitude errors, amplitude, clipping, and nonfinite counts. Periodic resume snapshots occur every 1,000 updates, each finished epoch is saved before its listening render, and a final checkpoint is saved at a controlled stop. Preserve the latest resume state and best completed epoch separately. An incomplete DEV epoch never qualifies for selection. If the deadline prevents a complete starting evaluation, no optimizer updates are allowed. A resumed attempt restores state only under the same identities and numerical caps. Any resumed job requires separate approval and preservation of the earlier attempt receipts and audio.

### Listening panel

Retain the 12 original pilot DEV IDs. Add three recordings per additional expanded DEV speaker by deterministic SHA-256 rank of the recording IDs and the frozen seed. The additional speakers are p250, p263, p286, p288, p307, and p308. The primary set covers all 10 DEV speakers with one fixed recording each. Its IDs are `p227_033`, `p250_314`, `p257_248`, `p263_134`, `p275_045`, `p286_124`, `p288_188`, `p297_262`, `p307_221`, and `p308_132`. The exact 30-ID follow-up is in the frozen protocol. Selection uses no predictions or metric scores.

Compare the reference, the starting Arm D checkpoint, epochs 1 and 2, and the selected expanded checkpoint. The primary and follow-up folders contain 50 and 150 clips respectively when all five conditions exist. Rotate deterministic condition order to balance position and hold separate keys outside the listening folders. Verify every hash, sample length and original reference identity. Copy with original gain and explicitly track PCM16 clipping. Record intelligibility, echo/doubling, robotic or metallic sound, buzz, speaker similarity, naturalness, and usability. A selected epoch that is also an intermediate yields a repeated checkpoint condition. Record that identity in the keys. Preserve existing snapshots if the budget prevents a planned stage. All listening uses development material, and the pilot speakers were previously used for model selection.

## Budget estimate

Measured N2B.4 worker seconds were 631.52 (A), 530.35 (B), 614.03 (C), and 525.58 (D). Arm D had 10,000 train updates and 2,000 DEV evaluations, with no full starting evaluation for that arm. N2B.5 has at most 48,000 updates and 10,000 DEV evaluations including the starting pass. Centered STFT frame totals scale by 4.84× and 5.17× respectively. Scaling the slowest observed entire worker by the larger ratio gives 54 m 25 s. Allow 8 min for mount and hashes, 8 min for additional I/O and checkpoint writes, and 5 min for listening and uncertainty. Projected total is 75 m 25 s, about 8 m 35 s below the 84-minute admission deadline. Four epochs are reasonably feasible under this projection. Actual mount latency, per-utterance length variance, output upload time and platform overhead remain unmeasured on expanded data.

Use 5,040 s admission, a separately enforced 5,280 s execution timeout, and a 5,400 s planned quota cap. The last 4 min of execution are for draining, checkpoint and output saving, with 2 min additional platform margin. Before submission, confirm the actual launcher timeout, available private storage, current remaining quota, T4 x2 availability, and the pinned runtime from Arm D. Track elapsed time and quota during the single run. Preserve partial results and require explicit approval for any second job. N2B.4’s saved total GPU charge was 2,349.901 s and its saved remaining quota was 101,753.798 s. These are historical figures.

## Reproduction and gates

Local plan generation reads only N2B.0 metadata and the saved Arm D checkpoint and receipts. Use the isolated environment and a fresh output directory.

```powershell
$env:PYTHONPATH=(Resolve-Path src).Path
& '..\vocoroute-env\Scripts\python.exe' -B scripts/vocoroute_n2b5_plan.py runs/vocoroute-n2b5/draft
```

The canonical config and protocol digests are `6a64c5eb5ec9abd057887a88287eabc42f96b31f0fe4348fb5af957e96f87d3c` and `fef3a7f1788465caa55f64d71e858c860e00125f9b7ffd54245c3897531ce452`. For future local RECORD staging, add `--commit <existing-user-created-commit>` and use a fresh output path. Production staging requires the new expanded module in that commit. The future run must pass private dataset version verification, byte/layout checks, runtime and quota preflight, and separate execution approval. The local feasibility work uses synthetic CPU runs and historical receipts. Expanded cloud mount, GPU timing and perceptual outcomes are still pending.

After one verified RECORD attempt produces all conditions, use `python -B -m scripts.vocoroute_n2b5_listening <pinned-expanded-manifest> <saved-kernel-output> <verified-kernel-receipt-sha256> <fresh-listening-dir>` from the repository root. If earlier snapshots are spread across an authorized resume, preserve both output trees for receipt-checked assembly. The single-attempt helper requires all verified stages from one output.
