"""Produce only one role's tuple. The public directory carries keys and ciphertexts."""

import hashlib
import os
from pathlib import Path
import re
import subprocess

from .common import SYSTEM, deny_paths, isolate
from privacy_exp.production.apc_role import Worker


class Native(Worker):
    def __init__(self, executable, args, own, environment, *, enter=None):
        self.log = (own / (executable.name + ".stderr")).open("xb")
        self.p = subprocess.Popen([str(executable), *args], cwd=own,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                  encoding="ascii", bufsize=1, env=environment, preexec_fn=enter)

    def __enter__(self):
        return self

    def read(self, label, count=None):
        try:
            return super().read(label, count)
        except RuntimeError as error:
            # Diagnostics are a fixed vocabulary, never native output or tuples.
            child_error = Path(self.log.name).read_text(errors="replace")
            known = {
                "no CUDA-capable device": "CUDA_DEVICE_UNAVAILABLE",
                "operation not permitted": "NATIVE_OPERATION_NOT_PERMITTED",
                "cannot read complete W0 file": "NATIVE_WEIGHT_NOT_READABLE",
                "CUDA error": "NATIVE_CUDA_ERROR",
                "CUDA driver": "NATIVE_CUDA_DRIVER_ERROR",
                "system not yet initialized": "NATIVE_CUDA_NOT_INITIALIZED",
                "unknown error": "NATIVE_CUDA_UNKNOWN_ERROR",
                "initialization error": "NATIVE_CUDA_INIT_ERROR",
                "Permission denied": "NATIVE_PERMISSION_DENIED",
            }
            code = next((v for k, v in known.items() if k in child_error), "NATIVE_PROTOCOL")
            if label == "W0_CHANNEL_PROGRESS":
                diagnostic = next((line[6:] for line in child_error.splitlines() if line.startswith("ERROR=")), "")
                if diagnostic and re.fullmatch(r"[A-Za-z_ .:\[\]()-]+", diagnostic):
                    code = re.sub(r"[^A-Za-z_]+", "_", diagnostic).strip("_")[:64]
            raise RuntimeError(f"{code}_{label}") from error

    def __exit__(self, exc, *_):
        try:
            if exc is None:
                self.close()
        finally:
            if self.p.poll() is None:
                self.p.kill()
                self.p.wait()
            self.p.stdin.close()
            self.p.stdout.close()
            self.log.close()


def enter_cuda_role(own, wire, peer):
    # WSL's CUDA driver names a thread it creates using
    # open("/proc/self/task/<tid>/comm", O_WRONLY | O_TRUNC | O_CREAT).
    # The thread IDs are only known after the worker starts.
    proc = Path("/proc") / str(os.getpid())
    readonly = [*SYSTEM, "/usr/lib/wsl", "/sys", "/proc/cpuinfo",
                "/proc/sys/vm/mmap_min_addr", proc / "maps"]
    isolate(readonly, [own, wire, "/dev/dxg", proc / "task"])
    deny_paths(peer)


def ints(native, label, count):
    return list(map(int, native.read(label, count)))


def ready(native, role):
    values = native.read("READY")
    if values[0] != role.upper():
        raise RuntimeError("NATIVE_ROLE_MISMATCH")
    return values


def progress(native, label, indices):
    for index in indices:
        if int(native.read(label)[0]) != index:
            raise RuntimeError("NATIVE_PROGRESS_MISMATCH")


def encode(values):
    return b"".join(value.to_bytes(16, "little") for value in values)


def masks(native, label, width, rows, seen):
    values = ints(native, label, width * rows)
    output = []
    for offset in range(0, len(values), width):
        raw = encode(values[offset:offset + width])
        tag = hashlib.sha256(raw).digest()
        if tag in seen:
            raise RuntimeError("ROLE_MASK_REPEATED")
        seen.add(tag)
        output.append(raw)
    return output
