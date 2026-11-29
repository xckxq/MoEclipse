# Quickstart

Run commands from the checkout root. In Linux and WSL use `python3`. From Windows PowerShell, use `python` and Windows paths. See [installation](installation.md).

## Quick Demo

The [release bootstrap](prebuilt-resources.md#run-quick-demo) downloads the model, matching LoRA and replay assets, then creates the local KKOT snapshot. Use the following preparation command when building a separate benchmark pool from source assets.

```sh
python3 -B demo.py quick-demo --prepare-to /path/to/replay \
  --model /path/to/OLMoE-1B-7B-0125-Instruct \
  --adapter /path/to/final_adapter_state.pt
```

Use Windows Python for preparation when PyTorch is installed on Windows. The launcher runs the native generators in WSL and verifies the complete pool from Windows. Preparation writes `resources.json` and `offline_material.json` to the selected directory. The receipt covers model checks, dealer builds, W0/APC, Semi2k, P2, SCI/KKOT, and integrity verification. On the validated Windows and WSL setup, this command prepared the full 16-layer benchmark pool in 60.75 s, including 1.89 s of final verification. The pool contained 9,322 files totaling 2,165,883,049 bytes, excluding the receipt.

```sh
python3 -B demo.py quick-demo --config /path/to/replay/resources.json \
  --network local --token-id-output --run-root /path/to/quick-results
```

The fixed public prompt `The capital of France is` returned token `7785` (` Paris`) in 79.00 s on CPU with the Local profile, matching the independent FP32 result and ground truth. Omit `--token-id-output` to decode the result with `tokenizers`. The default network profile is `local`. Use `--network lan` to apply the LAN benchmark settings. Online metrics are written to a fresh `replay-*/result.json` in the selected run directory, or in `runs/` by default.

The Rich interface shows one live layer progress bar, the model reply, online performance and peak memory. Each successful run saves its detailed terminal log as `terminal.log` beside `result.json` and keeps the benchmark-only safety notice visible.

## Full Reproduction

Use the [release bootstrap](prebuilt-resources.md#run-full-reproduction) to install the prebuilt static cache and tensors in WSL 2 Ubuntu 24.04. Use `init` below when building a static cache from source assets.

```sh
python3 -B demo.py full-reproduction init --cache ~/moeclipse-static \
  --model /path/to/OLMoE-1B-7B-0125-Instruct \
  --adapter /path/to/final_adapter_state.pt
python3 -B demo.py full-reproduction prepare --cache ~/moeclipse-static \
  --stock ~/moeclipse-stock --output ~/moeclipse-preparation-1
python3 -B demo.py full-reproduction run --cache ~/moeclipse-static \
  --stock ~/moeclipse-stock --output ~/moeclipse-result-1
```

The init phase creates the static cache and records its time and size in `static.json`. Repeat init with the same cache to verify and reuse it. Use `--factor-dir` to reuse the pinned factors exported by Quick Demo, or `--reuse-tensors` to reference an existing compatible W0/APC tensor catalog.

Preparation counts compatible unallocated ranges in the stock and fills deficits in W0/APC candidate records, finite Semi2k streams, P2 material and the user input mask. Four resident GPU lanes handle linear production when enough tiles need replenishment. Run opens the prepared stock locally. During inference, the online command reveals the final vocabulary winner to Edge and each issued grant needs paired native acknowledgements. The independent CPU FP32 reference returns `Paris` (token `7785`).

Preparation writes `preparation.json` with elapsed time and newly stored bytes. A completed inference writes `online.json` and `result.json` with pure online latency, online communication, and the consumed material payload bytes. A failed phase writes `failure.json`. Reuse the static cache and the same stock directory for subsequent prepare and run commands. The terminal reports per-token metrics using the five input tokens.

The independent reference is included in `fresh_request/quick-fp32.json`. To regenerate it, use the validated Python environment with PyTorch, Transformers, Safetensors and Tokenizers.

```sh
python3 -B fp32_reference.py --model /path/to/OLMoE-1B-7B-0125-Instruct \
  --adapter /path/to/final_adapter_state.pt --output /path/to/fp32.json
```

### Validation

The frozen GPU workers and the role-local native W0/APC consumers passed isolated exactness checks with new material. The resident two-tile test took 2.991 s and passed exact native verification.

The workspace compatibility probe ran layer 0 for five real tokens using the five release Semi2k programs, the frozen GPU generator, and the existing role-local consumers. It completed with 45 W0 records, 160 APC records from live routing, and 25 P2 packets. All 194 material allocations had paired native consumption acknowledgements. Both roles returned the expected 163,840-byte output share.

| Single-layer probe on the validated Windows and WSL setup | Measured |
| --- | ---: |
| Initial fresh material preparation | 55.07 s |
| APC material preparation after routing | 74.90 s |
| Total fresh material preparation | 129.97 s |
| Generated material bytes across both roles, including material headers and excluding work files | 872,558,869 bytes |
| Online layer execution, with APC preparation timed separately | 171.54 s |
| Online loopback transmission | 206,318,920 bytes |

The probe used a public input fixture and stopped at the layer output shares. Timing excludes calibration of the compiled Semi2k programs. Quick Demo layer 0 took 4.43 s and transmitted 206,106,352 bytes. The fresh probe verifies receipt and shape consistency. A coordinate-wise cross-mode layer comparison and a fresh integration of the persistent fast path remain unverified.

The Quick Demo workers use replay-specific material readers. The persistent P2 worker loads a benchmark snapshot. The fresh worker's per-packet grant contains bounded, seekable files and separate signed confirmations. Direct delivery through the fast path requires changes to the worker readers and role-local scheduling.

### Standalone readout

Semi2k distributes normal input shares directly. The finite input files supply the masks for private output. The original readout plan used compiler upper bounds that include both. The corrected plan uses the paired native counts and retains the original exact-count and FIFO checks.

| Public fixture with fresh finite materials | Actual input tuples by owner | Material preparation | Online wall time | Online loopback bytes | Fixture result |
| --- | --- | ---: | ---: | ---: | --- |
| Final RMSNorm | 2,048 / 2,048 | 9.00 s | 5.67 s | 431,868 | All 2,048 coordinates within 1 Q20 unit of the independent reference for the frozen inverse-square-root approximation |
| Full-vocabulary argmax | 0 / 1 | 312.51 s | 7.01 s | 484,970,360 | Winner 50303 as expected across 50,304 rows, ahead of the runner-up by one Q40 unit |

The two fixtures used only the corresponding readout materials. RMSNorm received eight role acknowledgements and argmax received six. These component results leave the historical full-request failure and the unverified fast-path integration status intact.

### Full-request preparation

The durable prepare validation used WSL 2 Ubuntu 24.04 and an RTX 4090. It reused the static cache and its external tensor catalog. A short admission check populated the initial ledger with five W0 records, two APC records for one expert tile, 2,121 Semi2k input tuples for final RMSNorm and one user mask. The public prepare command reopened that ledger and generated the missing records.

| Durable prepare validation | Time | New material bytes |
| --- | ---: | ---: |
| Static cache check, with 825,635,988 cached bytes and 71,689,043,968 bytes of referenced tensors | 3.73 s | 0 |
| Initial ledger admission check | 4.70 s | 701,872 |
| Public prepare deficit fill | 1,259.46 s | 17,166,875,869 |
| Repeat prepare with complete stock | 0.53 s | 0 |

The complete stock holds 17,167,577,741 bytes of material payloads and headers. The deficit fill added 21,193 linear records in 4,239 tiles and 245 nonlinear batches. Each of the four GPU lanes used one setup per worker. The Run loader reopened the stock in 8.08 s and verified 4,240 linear tile scopes and 1,559 finite slices. It selected the existing W0 and user mask pools, the APC split of two existing and three newly generated records, and the existing final RMSNorm input0 slice. The check stopped before inference with zero allocations and zero claims.

#### Historical preparation and timing breakdown

The earlier 16-layer run completed preparation in **1,304.90 s** on WSL 2 Ubuntu 24.04 with an RTX 4090. Four resident GPU lanes each generated 1,060 tiles in 403.54–406.57 s, with one initialization for each BFV and Joye–Libert worker. The preparation total includes tape calibration, the concurrent CPU producers, and verification and admission of both roles' materials.

| Material | Records | Stored bytes | Last admission (s) | Producer time (s) |
| --- | ---: | ---: | ---: | ---: |
| W0 | 720 | 44,728,320 | 1,241.13 | Shared GPU lanes |
| APC | 20,480 | 2,684,354,560 | 1,291.99 | Shared GPU lanes |
| KKOT8 | 290,979,840 | 2,909,845,443 | 929.98 | 442.17 |
| KKOT16 | 324,075,520 | 5,833,406,696 | 922.34 | 526.04 |
| Semi2k bits | 111,748,723 | 3,575,959,136 | 965.05 | 974.17 |
| Semi2k triples | 15,064,453 | 1,446,187,488 | 1,293.63 | 1,236.39 |
| Semi2k input masks (Cloud owner) | 877,084 | 42,100,032 | 939.51 | 7.75 |
| Semi2k input masks (Edge owner) | 877,084 | 42,100,032 | 940.69 | 8.06 |
| PWL triples | 1,310,720 | 125,829,120 | 1,210.86 | 115.75 |
| daBits | 13,762,560 | 467,927,040 | 956.30 | 113.26 |
| User input mask | 10,240 | 163,840 | Before concurrent production | |
| **Total** | | **17,172,601,707** | | |

Last admission is elapsed time from the start of concurrent production. CPU producer time sums the wall times of a material type's batches, which may overlap. Stored bytes include both roles' material payloads and headers. This historical run completed all 16 layers in 2,995.6 s and failed the final RMSNorm material-count check before the full-vocabulary argmax.

The earlier preparation measured 1,293.636 s from the start of concurrent production through admission and 11.262 s before that point. The five tape calibration executions account for 6.999 s of the earlier total. The remaining 4.263 s includes unseparated calibration staging, readout checks, user mask generation and orchestration. Static model tensor export and the finite-wrapper build were outside this preparation timer. The resident BFV worker's per-tile `PRECOMPUTE` timing was read from the native worker and discarded, so its aggregate time cannot be recovered from this run. The frozen worker has no persistent export or import for that device state.

The separate static init completed in **65.37 s** and stored **825,635,988 bytes**, excluding its result receipt. It referenced **71,689,043,968 bytes** across 12,368 existing W0/APC tensor files and reused the measured tape quotas. The static init is a separate measurement from the earlier 1,304.90 s fresh preparation. The durable prepare measurements cover partial-stock and complete-stock cases. Replenishment after consumption by a full request remains unmeasured.
