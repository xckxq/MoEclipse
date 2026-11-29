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

See [release validation](validation.md) for timings, component tests and the historical full-run result.
