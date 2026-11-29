# MoEclipse

MoEclipse is a research demo for five-token OLMoE inference. The demo uses the fixed public prompt `The capital of France is` and a 50,304-row vocabulary. The [self-contained release](docs/prebuilt-resources.md) supplies the pinned upstream model, original LoRA checkpoint, prebuilt tensors, compiled programs and benchmark fixtures.

| Mode | Material source | Release candidate status |
| --- | --- | --- |
| Quick Demo | Independent, prepared benchmark material | Verified end to end on CPU |
| Full Reproduction | Persistent static cache and locally stored one-use material | Preparation, stock reuse and the Run loader verified. The readout fix passed standalone RMSNorm and full-vocabulary argmax tests. The historical 16-layer run failed at final RMSNorm. |

Quick Demo replays benchmark preprocessing for a fixed public prompt. The replay pool is intended for performance and reproducibility experiments with that prompt.

Use the [v1.0.0 GitHub Release](https://github.com/xckxq/MoEclipse/releases/tag/v1.0.0). Each mode downloads and verifies its own assets, configures local resources and runs the matching entry point.

```sh
RELEASE=https://github.com/xckxq/MoEclipse/releases/download/v1.0.0
curl -fL "$RELEASE/reproduce.py" -o reproduce.py
python3 -B reproduce.py quick --release "$RELEASE"
python3 -B reproduce.py full --release "$RELEASE"
```

Quick Demo creates its SCI/KKOT snapshot locally on first use. Full Reproduction creates one-use material in a separate private stock and supports independent `--phase prepare` and `--phase run` calls.

## Measured results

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

The two-tile resident BFV/Joye–Libert test took 2.991 s and passed exact native verification. The durable deficit fill used four resident lanes for 4,239 tiles, with one setup per worker. The earlier 1,304.90 s preparation included 6.999 s of tape calibration that the static cache now reuses. See the [material and timing breakdown](docs/quickstart.md#full-request-preparation).

The fresh compatibility probe executed layer 0 for five tokens in 171.54 s with the role-local consumers. Quick Demo layer 0 took 4.43 s. The probe checked output share sizes and paired native acknowledgements. A coordinate-wise cross-mode comparison and fresh-material use of the persistent benchmark workers remain unverified. See [validation details](docs/quickstart.md#validation).

After correcting the finite input counts, the independent fresh readout tests took 5.67 s for RMSNorm and 7.01 s for the 50,304-row argmax. Both passed the original paired native consumption checks. See [standalone readout results](docs/quickstart.md#standalone-readout).

### Quick Demo preparation comparison

| Windows and WSL preparation | Work before final check | Final integrity check | Total |
| --- | ---: | ---: | ---: |
| Earlier run, with preparation time recovered from file timestamps and a separately timed check | 70.35 s | 3.25 s | 73.60 s, reconstructed |
| Previous release candidate, measured together | 65.95 s | 247.30 s | 313.25 s |
| Current release candidate, measured together | 58.86 s | 1.89 s | 60.75 s |

The slow run spent most of its time in final integrity verification with per-file path resolution over the Windows drive from WSL. The launcher now scans and hashes that drive on Windows in one pass and uses the LoRA factor hashes computed during export for the manifest. It still hashes every file in the benchmark pool.

See [installation](docs/installation.md), [quickstart](docs/quickstart.md) and [configuration](docs/configuration.md).

## License

MoEclipse-owned source code is available under the [MIT License](LICENSE). Third-party source code, dependencies, the upstream OLMoE model and related assets retain their respective licenses and copyright notices. See [third-party notices](licenses/) and the notices shipped with each [release asset group](docs/prebuilt-resources.md#release-inventory).
