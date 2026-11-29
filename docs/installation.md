# Installation

Use x86-64 Linux or WSL 2. Validation used Ubuntu 24.04 under WSL 2 with Python 3.12 for the native runtime. On Windows, use the existing Windows Python with PyTorch and NumPy for benchmark preparation. The launcher starts the Linux tools in the `Ubuntu` WSL distribution by default.

The release bootstrap uses Ubuntu 24.04 x86-64 and its system Python 3.12 to configure bundled Python modules, Ubuntu application packages and the CUDA userspace runtime. Ubuntu, WSL, CPU support and the NVIDIA host driver are platform prerequisites. See [release installation](prebuilt-resources.md).

## Quick Demo on CPU

- CPU with AVX2, AES and RDSEED.
- Python 3.12 and NumPy for inference. The terminal launcher uses `rich`. Install `tokenizers` in the launcher environment to decode text, or use `--token-id-output`.
- GNU Time at `/usr/bin/time`, `unshare`, `mount`, `umount` and `ip`. The launcher uses a private loopback namespace and mounts tmpfs for the native FIFO paths. The `lan` profile also uses `tc`, `sysctl`, HTB and netem.
- The bundled Linux workers use glibc with `GLIBC_2.38`, libstdc++ with `GLIBCXX_3.4.32`, GNU OpenMP, GMP/GMP C++, OpenSSL 3, libsodium and Boost.Filesystem and Boost.Iostreams 1.83.
- Benchmark preparation also uses PyTorch and NumPy in the launcher environment, and GCC with C++17 support in Linux or WSL.

Keep the pinned model and adapter outside the checkout. Allow about 2.17 GB for the benchmark pool, plus the model and preparation workspace. On Windows, choose a Windows drive for the pool so the Windows launcher can verify the files on the host after WSL generates them. See [configuration](configuration.md).

## Frozen GPU linear generator

Use an NVIDIA RTX 4090 with a functioning Linux CUDA driver interface. For WSL, install the CUDA-capable driver on the Windows host and use the Linux CUDA runtime in WSL. The worker binaries target Ada `sm_89` and the CUDA Toolkit 12.4 runtime. The BFV Cloud evaluator and Joye–Libert GPU tables and kernels use CUDA. BFV Edge encryption and decryption and the Quick Demo online engine use CPU.

The release bootstrap binds the bundled CUDA 12.4 userspace runtime automatically. For source rebuilds, place CUDA Toolkit 12.4 at `/usr/local/cuda-12.4` or set `CUDA_HOME` to its root. The layout must provide `bin/nvcc` for rebuilds and `targets/x86_64-linux/lib/libcudart.so.12` for the workers. The pinned binaries are under `gpu/bin/` with SHA-256 fingerprints.

To rebuild the GPU workers from the included sources, run from the checkout root in Linux or WSL. A C++17 compiler with OpenMP, CUDA 12.4, and GMP development files are required. The matching SEAL, Troy, BICYCL and CGBN files are included in `gpu/dependencies/`.

```sh
export CUDA_HOME=/path/to/cuda-12.4
bash gpu/build.sh
```

The build writes to `gpu/build/` or an explicit `BUILD_DIR`. Full Reproduction uses the pinned worker binaries in `gpu/bin/`.

## Full Reproduction

- Download and import the [prebuilt static resources](prebuilt-resources.md) to reuse the public tensors, constants, vocabulary projection and compiled programs.
- Use the WSL 2 Ubuntu 24.04 Python 3.12 environment with NumPy. Validation uses an RTX 4090.
- The kernel must provide Landlock ABI 3, unprivileged user and network namespaces, and a Linux `/dev/shm`. WSL workers use `/dev/dxg` and `/usr/lib/wsl/lib` for CUDA.
- The pinned fresh protocol binaries need the Linux libraries listed for Quick Demo. The launcher uses GCC with C++17 support and the OpenSSL development headers to compile the finite accounting wrapper for the bundled tapes.
- Keep the material stock in a separate, owner-only directory on the WSL Linux filesystem. Allow about 17.17 GB for the complete five-token stock, plus ledger and receipt files. Budget about 80 GB for a newly exported static cache. The `--reuse-tensors` option references existing compatible tensor files.
- PyTorch is used to export Q20 adapter factors. A validated Quick Demo pool's `apc` directory can supply the already exported factors through `--factor-dir`. Every used factor is checked against the pinned layout.

The prepare phase needs CUDA when linear records are missing. With complete compatible stock, prepare validates the existing material and writes a new receipt. The online phase uses the CPU consumers and a private shared-memory workspace.

The finite readout quotas are pinned to the bundled Semi2k executable, shared library and tapes. Use that combination to reproduce the standalone readout validation.

## Optional CPU source rebuilds

```sh
python3 -B build_fast_workers.py
python3 -B build_p2.py --eigen-include /usr/include/eigen3
python3 -B programs/compile_front.py
python3 -B readout.py compile build/readout
```

Linear builds use GCC, OpenMP and Boost headers and replace the two CPU linear workers in `bin/`. The P2 build uses CMake, GCC, Eigen, OpenSSL and GMP and writes to `build/p2/`. Both MPC commands use the included MP-SPDZ compiler and write candidate tapes to `build/`.
