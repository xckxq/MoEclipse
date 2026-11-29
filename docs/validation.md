# Release validation

## Isolated Quick Demo

The self-contained package passed an Ubuntu 24.04 validation with the original experiment directories and model cache hidden and external networking disabled. It generated two local SCI/KKOT snapshots and executed all 16 layers plus the 50,304-row readout. The secure answer, token 7785 (`Paris`), matched ground truth and the independent CPU FP32 reference.

| Local profile measurement | Result |
| --- | ---: |
| Asset installation | 992.69 s |
| Quick Demo command | 86.79 s |
| Online inference | 82.66 s |
| Cloud/Edge loopback transmission, including headers | 3,783,312,208 bytes |
| Per input token | 16.53 s and 756.66 MB |

The [Rich terminal capture](assets/quick-demo.png) was rendered by the release's terminal code using the saved log and result from this run. The same installation check loaded the Full Reproduction static cache and CUDA runtime and checked 4,240 linear scopes. It ended before full online inference.

## Earlier benchmark and component measurements

Quick Demo ran the public prompt `The capital of France is` on the Local profile and returned token **7785** (` Paris`). The independent full-vocabulary CPU FP32 reference and ground truth agreed.

| Measurement | Scope | Result |
| --- | --- | ---: |
| Material preparation | Quick Demo, all 16 layers and all benchmark material families, including asset checks and integrity verification | 60.75 s |
| Stored material | Complete Quick Demo pool, excluding its inventory receipt | 2,165,883,049 bytes across 9,322 files |
| Online inference | Quick Demo on CPU, 16 layers and 50,304-token readout | 79.00 s |
| Cloud/Edge communication | Quick Demo loopback transmit bytes, including headers | 3,783,341,769 bytes |
| Per-input-token metrics | Quick Demo, five input tokens | 15.80 s/token, 756.67 MB/token |
| Frozen GPU generator | Mean of two four-lane L0 BFV/Joye–Libert generator benchmarks, 265 tiles and 1,325 records per run | 50.31 records/s |
| Static initialization with existing W0/APC tensors | Reuses 71,689,043,968 bytes of tensors and the pinned calibration receipt | 65.37 s and 825,635,988 new bytes |
| Full Reproduction deficit fill | Public prepare with the existing static cache and a partially stocked ledger | 1,259.46 s and 17,166,875,869 new bytes |
| Full Reproduction stored material | Complete durable stock for 16 layers and final readout, including 701,872 bytes admitted before the deficit fill | 17,167,577,741 bytes |
| Full Reproduction stock reuse | Repeat prepare against the same complete stock | 0.53 s and 0 new bytes |
| Full Reproduction Run loader | Cache and complete stock loaded up to the inference call | 8.08 s and zero material allocations |

The isolated frozen-GPU component test generated five W0 router records in 1.90 s (174,080 payload bytes) and five APC records in 2.75 s (655,360 payload bytes). The original one-use native consumers verified 320 W0 and 5,120 APC output coordinates.

The two-tile resident BFV/Joye–Libert test took 2.991 s and passed exact native verification. The durable deficit fill used four resident lanes for 4,239 tiles, with one setup per worker. The earlier 1,304.90 s preparation included 6.999 s of tape calibration that the static cache now reuses. See the [material and timing breakdown](#full-request-preparation).

The fresh compatibility probe executed layer 0 for five tokens in 171.54 s with the role-local consumers. Quick Demo layer 0 took 4.43 s. The probe checked output share sizes and paired native acknowledgements. A coordinate-wise cross-mode comparison and fresh-material use of the persistent benchmark workers remain unverified. See [fresh layer compatibility](#fresh-layer-compatibility).

After correcting the finite input counts, the independent fresh readout tests took 5.67 s for RMSNorm and 7.01 s for the 50,304-row argmax. Both passed the original paired native consumption checks. See [standalone readout results](#standalone-readout).

### Quick Demo preparation comparison

| Windows and WSL preparation | Work before final check | Final integrity check | Total |
| --- | ---: | ---: | ---: |
| Earlier run, with preparation time recovered from file timestamps and a separately timed check | 70.35 s | 3.25 s | 73.60 s, reconstructed |
| Previous release candidate, measured together | 65.95 s | 247.30 s | 313.25 s |
| Current release candidate, measured together | 58.86 s | 1.89 s | 60.75 s |

The slow run spent most of its time in final integrity verification with per-file path resolution over the Windows drive from WSL. The launcher now scans and hashes that drive on Windows in one pass and uses the LoRA factor hashes computed during export for the manifest. It still hashes every file in the benchmark pool.

## Fresh layer compatibility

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

## Standalone readout

Semi2k distributes normal input shares directly. The finite input files supply the masks for private output. The original readout plan used compiler upper bounds that include both. The corrected plan uses the paired native counts and retains the original exact-count and FIFO checks.

| Public fixture with fresh finite materials | Actual input tuples by owner | Material preparation | Online wall time | Online loopback bytes | Fixture result |
| --- | --- | ---: | ---: | ---: | --- |
| Final RMSNorm | 2,048 / 2,048 | 9.00 s | 5.67 s | 431,868 | All 2,048 coordinates within 1 Q20 unit of the independent reference for the frozen inverse-square-root approximation |
| Full-vocabulary argmax | 0 / 1 | 312.51 s | 7.01 s | 484,970,360 | Winner 50303 as expected across 50,304 rows, ahead of the runner-up by one Q40 unit |

The two fixtures used only the corresponding readout materials. RMSNorm received eight role acknowledgements and argmax received six. These component results leave the historical full-request failure and the unverified fast-path integration status intact.

## Full-request preparation

The durable prepare validation used WSL 2 Ubuntu 24.04 and an RTX 4090. It reused the static cache and its external tensor catalog. A short admission check populated the initial ledger with five W0 records, two APC records for one expert tile, 2,121 Semi2k input tuples for final RMSNorm and one user mask. The public prepare command reopened that ledger and generated the missing records.

| Durable prepare validation | Time | New material bytes |
| --- | ---: | ---: |
| Static cache check, with 825,635,988 cached bytes and 71,689,043,968 bytes of referenced tensors | 3.73 s | 0 |
| Initial ledger admission check | 4.70 s | 701,872 |
| Public prepare deficit fill | 1,259.46 s | 17,166,875,869 |
| Repeat prepare with complete stock | 0.53 s | 0 |

The complete stock holds 17,167,577,741 bytes of material payloads and headers. The deficit fill added 21,193 linear records in 4,239 tiles and 245 nonlinear batches. Each of the four GPU lanes used one setup per worker. The Run loader reopened the stock in 8.08 s and verified 4,240 linear tile scopes and 1,559 finite slices. It selected the existing W0 and user mask pools, the APC split of two existing and three newly generated records, and the existing final RMSNorm input0 slice. The check stopped before inference with zero allocations and zero claims.

### Historical preparation and timing breakdown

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
