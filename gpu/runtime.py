"""Locate the pinned linear workers and the CUDA runtime in Linux or WSL."""

import hashlib
import os
from pathlib import Path


FILES = (
    "bfv_cloud_stage4", "bfv_edge_stage4", "bfv_reference.so", "jl_stage4_cloud", "jl_stage4_edge",
    "troy/src/libtroy.so",
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def worker_files():
    directory = Path(__file__).resolve().parent / "bin"
    pins = {}
    for line in (directory / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ", 1)
        if name in pins or name not in FILES:
            raise ValueError("Unexpected frozen GPU worker manifest")
        pins[name] = digest
    if set(pins) != set(FILES):
        raise ValueError("Incomplete frozen GPU worker manifest")
    workers = {name: {"path": str(directory / name), "sha256": pins[name]} for name in FILES}
    for name, entry in workers.items():
        if sha256(Path(entry["path"])) != entry["sha256"]:
            raise RuntimeError(f"Frozen GPU worker differs from its manifest: {name}")
    toolkit = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda-12.4"))
    cuda = (toolkit / "targets/x86_64-linux/lib/libcudart.so.12").resolve(strict=True)
    workers["libcudart.so.12"] = {"path": str(cuda), "sha256": sha256(cuda)}
    return workers
