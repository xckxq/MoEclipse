# Configuration

## External assets

Both modes bind the original OLMoE-1B-7B-0125-Instruct model and rank-8 adapter. Supply the following files locally.

- Model directory containing `config.json`, `model.safetensors.index.json`, `tokenizer.json` and the three Safetensors shards.
- Adapter file `final_adapter_state.pt` with SHA-256 `9e1b0a2c7931ffa941ac9ac116cf6ece25e5aa3f6bda1533d8eed61f87a7583e`.

Model file fingerprints are in `runtime.py`. Material preparation verifies all pinned files. Paths to the model and adapter can be overridden using `--model` and `--adapter`.

## Benchmark resources

Use the `resources.json` written by `quick-demo --prepare-to`. For existing prepared benchmark assets, use `resources.example.json` as a template.

| Key | Contents |
| --- | --- |
| `model` | Model directory |
| `lora` | Pinned adapter file |
| `materials.w0_manifests.cloud`, `materials.w0_manifests.edge` | Role-specific benchmark W0 catalogs |
| `materials.apc_index` | Benchmark expert material index |
| `materials.semi2k` | Benchmark Semi2k files |
| `materials.p2` | Benchmark daBit and triple files |
| `materials.kkot` | Benchmark SCI/KKOT snapshots |
| `path_mappings` | Optional absolute catalog prefix mappings for relocated resources |

Relative paths are resolved from the configuration file. Output metadata can be redirected with `--run-root`. Local and LAN benchmark timing settings are in `network_profiles.json`. The replay pool stays outside the source package. Its `offline_material.json` receipt records the file inventory, SHA-256 hashes, and generation and integrity timings. A Windows launcher hashes the pool on the Windows host after WSL generation finishes. Linux performs both steps locally.

## GPU worker configuration

The release worker manifest is `gpu/bin/SHA256SUMS`. `gpu/runtime.py` resolves the frozen executables, Troy and CUDA runtime, and verifies the worker fingerprints. Use `CUDA_HOME` for a nondefault CUDA Toolkit 12.4 installation. Source rebuilds can override `BUILD_DIR`, `SEAL_SOURCE`, `SEAL_BUILD`, `TROY_SOURCE`, `TROY_LIB`, `BICYCL_SOURCE` and `CGBN_SOURCE`.

## Full Reproduction resources

Use the same `--cache` for init, prepare and run, and the same `--stock` for preparation and inference. The static cache holds the quantized tensors or a pinned reference to them, public model constants, the readout projection, calibrated tape quotas and the finite wrapper. The source option `--factor-dir` accepts the Quick Demo pool's `apc` directory. The `resources.json` file configures Quick Demo.

The validated layouts use four-record packed BFV over the frozen modulus sets and the existing Joye–Libert parameters. Each role reads its own material, uses a distinct W0/APC record per active row, and acknowledges native consumption. Finite Semi2k streams must match the compiled program, role, logical count and physical padding. P2 packets use operation-specific KKOT, daBit and triple streams. Preparation admits compatible pools into the stock. The online launcher binds each allocated range to a request and stages Cloud and Edge consumers in separate filesystem scopes.

Keep one authoritative stock at its original location with its paired ledger, user mask book and receipts. Do not clone it or restore an earlier ledger snapshot. A new request can take a compatible unallocated APC range, including a suffix of a previously used pool. APC records can span pools for the same layer, expert and projection. Each W0 tile needs a contiguous five-record range within a single pool. Allocation advances the durable cursor before delivery. A failed or ambiguous allocation remains unavailable. Fully acknowledged, exhausted payload files can be reclaimed while their ledger identities remain recorded. The stock remains private to the local experiment.

The result records online loopback transmit bytes, offline linear ciphertext traffic and offline nonlinear loopback traffic separately. Both terminal modes divide per-token metrics by the five input tokens and use decimal MB.

The fresh readout uses `fresh_request/readout_budget.json` for native finite quotas. The runtime checks the VM, shared library and tape fingerprints before using these quotas. The compiler receipts under `programs/` continue to describe the compiler's upper bounds.
