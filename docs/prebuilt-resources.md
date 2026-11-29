# Self-contained reproduction release

Use Ubuntu 24.04 x86-64 or its WSL 2 distribution with system Python 3.12. Download the [MoEclipse v1.0.0 assets](https://github.com/xckxq/MoEclipse/releases/tag/v1.0.0) with an authenticated GitHub CLI session that has access to the private repository. For a draft release, use an account with write access.

```sh
assets=./moeclipse-assets
gh release download v1.0.0 -R xckxq/MoEclipse -D "$assets" --skip-existing
```

The bootstrap verifies the release manifest and the selected mode's assets, unpacks them and binds local paths under `~/.local/share/moeclipse-v1`. A different Linux filesystem path can be set with `--root`. Use `both --setup-only` to install both modes without starting inference. The bootstrap uses bundled Python modules and a private decompressor. For missing Ubuntu application packages it runs APT against the included packages without fetching from another repository. Ubuntu, WSL, CPU instruction support and the GPU host driver are host prerequisites.

### Download one mode

Set `mode` to `quick` or `full` to fetch only the required assets. Run this in Bash with GitHub CLI and Python 3.12 available.

```bash
mode=quick
assets=./moeclipse-assets
repo=xckxq/MoEclipse
gh release download v1.0.0 -R "$repo" -D "$assets" --skip-existing \
  -p manifest.json -p SHA256SUMS
(cd "$assets" && sha256sum -c --ignore-missing SHA256SUMS)
mapfile -t names < <(python3 -c 'import json, sys; print(*json.load(open(sys.argv[1]))["profiles"][sys.argv[2]]["assets"], sep="\n")' "$assets/manifest.json" "$mode")
patterns=()
for name in "${names[@]}"; do patterns+=(--pattern "$name"); done
gh release download v1.0.0 -R "$repo" -D "$assets" --skip-existing "${patterns[@]}"
```

## Run Quick Demo

```sh
python3 -B "$assets/reproduce.py" quick --release "$assets"
```

Quick Demo uses the pinned Ai2 BF16 weights, configuration and tokenizer, the original MoEclipse LoRA checkpoint, and all 16 layers of APC, W0, Semi2k and P2 replay fixtures. On first setup the existing snapshot-only launcher creates two SCI/KKOT snapshots over isolated loopback using the bundled P2 material. The snapshots and the generated configuration stay under `quick-local/`. Later runs reuse those local snapshots for the same public benchmark. The secure answer for the reference prompt is token 7785 (`Paris`).

## Run Full Reproduction

```sh
python3 -B "$assets/reproduce.py" full --release "$assets" --phase prepare
python3 -B "$assets/reproduce.py" full --release "$assets" --phase run
```

Full Reproduction requires an RTX 4090 with the working WSL 2 NVIDIA host driver. The bootstrap binds the prebuilt tensors and cache with the included A/B factor export and CUDA userspace runtime. It then calls `prepare` and `run` with the same private stock. Use `--phase prepare` to stop after material preparation or `--phase run` to use already prepared compatible stock. Later preparation fills deficits in eligible unallocated material. Allocated ranges remain unavailable to later requests.

Full Reproduction's static and online loading interfaces have been checked separately from full inference. The historical full online run failed at final RMSNorm. See [standalone readout validation](validation.md#standalone-readout) for the corrected final RMSNorm and full-vocabulary argmax results.

## Release inventory

`manifest.json` lists every asset, decompressed archive member and model shard with its exact byte count and SHA-256. It also lists the selected download assets and total per mode.

| Asset group | Included files or payload |
| --- | --- |
| `moeclipse-source.tar.zst` and `reproduce.py` | Matching source, native workers, compiled tapes, bundled dependency sources, configuration and licenses |
| `moeclipse-ubuntu24.04-runtime.tar.gz` | Python modules, offline Ubuntu application packages, decompressor package, redistributable CUDA userspace library and notices |
| `olmoe-model-metadata.tar.zst` and eight `.safetensors.partNN` assets | Original model configuration, Safetensors index, tokenizer, upstream attribution and all three exact BF16 shards |
| `final_adapter_state.pt` | Original checkpoint, 303,990,935 bytes |
| `quick-demo-apc.tar.zst` | 9,233 original APC catalog, factor and role replay files, 796,709,838 download bytes |
| `quick-benchmark-public.tar.zst` | 86 original W0, Semi2k and P2 replay files, 137,959,756 download bytes |
| `static-runtime.tar.zst` | Reusable static cache, program and runtime assets, 275,717,157 download bytes |
| `layer-00-weights.tar.zst` through `layer-15-weights.tar.zst` | All public Q20 W0/APC matrices, 15,314,975,355 download bytes |

The Quick profile downloads the model, replay fixtures, source and runtime. The Full profile downloads the prebuilt public tensors, cache, the A/B factor archive, source and runtime. Model files and fixture archives are checked against their existing pinned versions. Allow 40 GB for Quick, 120 GB for Full, or 150 GB for both. These budgets include retained downloads and room for the Linux run workspace. The Full and combined budgets include one full one-use stock. If the WSL virtual disk has limited host space, set `--assets-dir` to a directory on a larger drive for public assets and downloads. The installation root, local snapshots and one-use stock stay on the Linux filesystem.

The upstream model is `allenai/OLMoE-1B-7B-0125-Instruct` at `f9c6e102cd473343986c3d74774fb97a049161e9`. Its Apache 2.0 text, model card and the referenced Gemma terms accompany the model files. The runtime archive includes CUDA redistribution terms and Ubuntu package provenance. [Ai2 checkpoint and terms](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct#license-and-use) · [NVIDIA CUDA 12.4 redistribution terms](https://docs.nvidia.com/cuda/archive/12.4.1/eula/index.html#attachment-a)

### Reusable static data

| Contents of the original external catalog | Files | Bytes |
| --- | ---: | ---: |
| W0 projection and router weights | 80 | 2,164,260,864 |
| APC base-model weights | 4,096 | 68,719,476,736 |
| LoRA A factors | 4,096 | 536,870,912 |
| LoRA B factors | 4,096 | 268,435,456 |
| **Original total** | **12,368** | **71,689,043,968** |

The Q20 base-model matrices include 17,179,869,184 bytes of fixed unit padding in the Down tiles. The loader uses 7,168 distinct A/B factor files from the benchmark APC archive, totaling 671,088,640 bytes. The original layout contained 134,217,728 duplicate A bytes. The original separate 825,635,988-byte static cache contains the vocabulary projection, public prompt embedding, layer constants, finite VM build and pins.

### Benchmark and formal material

The published APC package is supplied with the original, publicly distributed MoEclipse LoRA. Use the replay assets only for the fixed public benchmark. Release archives exclude serialized OT seeds, private keys, user-mask ledgers and all formal one-use stock. The bootstrap keeps the benchmark-only snapshots and the Full Reproduction ledger in separate local directories.
