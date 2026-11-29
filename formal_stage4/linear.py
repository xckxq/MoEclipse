"""Dispatch scoped batches through an isolated, metadata-only coordinator."""

from functools import cache
import json
import os
from pathlib import Path
import select
import signal
import time

from .common import INPUT, OUTPUT, PRIVACY, ROLES, digest, load, sha
from gpu.runtime import worker_files
from prepare_materials import EXPERTS, LAYERS, w0_tasks


@cache
def requirements():
    return load(PRIVACY / "config/material_requirements.json")["requirements"]


@cache
def static_layers():
    catalog = os.environ.get("MOECLIPSE_FRESH_TENSOR_CATALOG")
    if catalog:
        return load(catalog)["layers"]
    root = Path(os.environ["MOECLIPSE_FRESH_TENSORS"]).resolve(strict=True)
    layers = {}
    for layer in range(LAYERS):
        cloud, edge = root / "cloud" / str(layer), root / "edge" / str(layer)
        w0, apc = {}, {}
        for name, projection, _half, _rows, columns in w0_tasks():
            pin = requirements()[f"W0:L{layer}:{name}"]["details"]
            w0[name] = dict(columns=columns, W_path=str(cloud / f"{projection}.bin"), W_sha256=pin["W_sha256"])
        for expert in range(EXPERTS):
            for projection, half in ((0, 0), (1, 0), (2, 0), (2, 1)):
                key = f"E{expert}_P{projection}_H{half}"
                pin = requirements()[f"APC:L{layer}:{key}"]["details"]
                apc[f"{expert}:{projection}:{half}"] = dict(
                    W_path=str(cloud / f"{key}.bin"), A_path=str(edge / f"{key}_A.bin"),
                    B_path=str(edge / f"{key}_B.bin"),
                    **{f"{name}_sha256": pin[f"{name}_sha256"] for name in ("W", "A", "B")},
                )
        layers[str(layer)] = {"W0": w0, "APC": apc}
    return layers


def linear_scope(layer, kind, tile):
    if not 0 <= layer < 16 or kind not in ("W0", "APC"):
        raise ValueError("Invalid linear production scope")
    spec = static_layers()[str(layer)][kind][tile]
    columns = spec["columns"] if kind == "W0" else OUTPUT
    if kind == "W0":
        primitive = f"W0:L{layer}:{tile}"
        half = int(tile.rsplit("_", 1)[1])
    else:
        expert, projection, half = map(int, tile.split(":"))
        primitive = f"APC:L{layer}:E{expert}_P{projection}_H{half}"
    req = requirements()[primitive]
    names = ("W",) if kind == "W0" else ("W", "A", "B")
    tensors = {name: {"path": spec[f"{name}_path"], "sha256": spec[f"{name}_sha256"]}
               for name in names}
    if any(tensors[name]["sha256"] != req["details"][f"{name}_sha256"] for name in names):
        raise RuntimeError("PRODUCTION_TENSOR_COMPATIBILITY_MISMATCH")
    if kind == "W0":
        tensors["W"].update(slice=True, offset_words=half * INPUT * OUTPUT)
        expected = {"cloud": columns * 16, "edge": (INPUT + columns) * 16}
    else:
        expected = dict.fromkeys(ROLES, 65536)
    if req["record_bytes"] != expected:
        raise RuntimeError("PRODUCTION_LAYOUT_MISMATCH")
    return primitive, columns, req, tensors


@cache
def pins(backend):
    if backend != "gpu-stage5":
        raise ValueError("Full Reproduction requires the frozen GPU workers")
    artifacts = worker_files()
    sources = {name: sha(Path(__file__).with_name(name))
               for name in ("linear.py", "linear_role.py", "common.py", "admission.py")}
    sources["frozen_apc_role.py"] = sha(PRIVACY / "production/apc_role.py")
    return artifacts, digest({name: entry["sha256"] for name, entry in artifacts.items()}), digest(sources)


def stop_role(child):
    if child.poll() is None:
        os.killpg(child.pid, signal.SIGKILL)
    child.wait(timeout=10)
    child.stdin.close()
    child.stdout.close()


def read_message(child, expected, fields=(), *, timeout=120):
    deadline = time.monotonic() + timeout
    line = bytearray()
    while not line.endswith(b"\n"):
        if not select.select([child.stdout], [], [], max(0, deadline - time.monotonic()))[0]:
            raise TimeoutError(f"Native role did not reach {expected}")
        byte = child.stdout.read(1)
        if not byte:
            raise RuntimeError(f"Role exited before {expected}")
        line.extend(byte)
        if len(line) > 16 * 1024:
            raise RuntimeError("ROLE_METADATA_LIMIT")
    value = json.loads(line)
    if value.get("kind") == "FAILED":
        code = value.get("code", "")
        if not isinstance(code, str) or not code.replace("_", "").isalnum() or len(code) > 160:
            code = "FAILED"
        raise RuntimeError(f"Role refused {expected}: {code}")
    if value.get("kind") != expected or set(value) != {"kind", *fields}:
        raise RuntimeError("ROLE_METADATA_SCHEMA_MISMATCH")
    return value
