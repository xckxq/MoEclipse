"""Host-side preparation for the public benchmark replay material library."""

import hashlib
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

from prepare_materials import (
    EXPERTS, HIDDEN, LAYERS, PROJECTIONS, RANK, RECEIPT, TILE, factor_paths, finish, generate, json_file, verify,
)
from readout import HERE
from replay_resources import legacy_key, load
from runtime import model_identity


def quantize(tensor, shape, scale):
    import torch

    if tuple(tensor.shape) != shape:
        raise ValueError(f"Expected LoRA shape {shape}, got {tuple(tensor.shape)}")
    q = torch.round(tensor.float() * scale)
    if not ((q >= -(1 << 31)) & (q < (1 << 31))).all():
        raise ValueError("LoRA value outside Q20 storage range")
    return q.int().contiguous().numpy().astype("<i8")


def export_lora(adapter, root):
    import numpy as np
    import torch

    torch.set_num_threads(4)
    tensors = torch.load(adapter, map_location="cpu", weights_only=True)
    if len(tensors) != 2 * LAYERS * EXPERTS * len(PROJECTIONS):
        raise ValueError("Unexpected LoRA state size")
    pins = {}

    def write_factor(relative, values):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        encoded = values.tobytes(order="C")
        path.write_bytes(encoded)
        pins[relative.as_posix()] = hashlib.sha256(encoded).hexdigest()

    for layer in range(LAYERS):
        for expert in range(EXPERTS):
            prefix = f"model.layers.{layer}.mlp.experts.{expert}."
            for proj in PROJECTIONS:
                name = prefix + proj + "_proj"
                width, height = (TILE, HIDDEN) if proj == "down" else (HIDDEN, TILE)
                a, bs = factor_paths(layer, expert, proj)
                q_a = quantize(tensors[name + ".lora_A"], (RANK, width), 1 << 20)
                q_b = quantize(tensors[name + ".lora_B"], (height, RANK), 2 << 20)
                if width != HIDDEN:
                    padded = np.zeros((RANK, HIDDEN), dtype="<i8")
                    padded[:, :width] = q_a
                    q_a = padded
                write_factor(a, q_a)
                for half, b in enumerate(bs):
                    write_factor(b, q_b[half * TILE:(half + 1) * TILE])
        print(f"LoRA factor export {layer + 1}/{LAYERS} layers", flush=True)
    return pins


def wsl_path(prefix, flag, path):
    command = [*prefix, "wslpath", flag, str(path)]
    return subprocess.check_output(command, encoding="utf-8").strip()


def asset_paths(args, wsl):
    config = load(args.config) if args.model is None or args.adapter is None else {}

    def location(reference):
        if wsl and reference.startswith("/") and not reference.startswith("//"):
            return Path(wsl_path(wsl, "-w", reference)).resolve(strict=True)
        return (args.config.parent / (reference if wsl else legacy_key(reference))).resolve(strict=True)

    model = args.model or location(config["model"])
    adapter = args.adapter or location(config["lora"])
    return model, adapter


def prepare_cli(args):
    if args.output is None:
        raise ValueError("prepare requires --output DIRECTORY")
    output = args.output.resolve()
    print("BENCHMARK_REPLAY_ONLY=YES | PRODUCTION_REUSE_SAFE=NO", flush=True)
    if args.verify_only:
        began = time.monotonic()
        receipt = verify(output)
        print(f"Verified {len(receipt['files']):,} artifacts | {int(receipt['stored_bytes']):,} bytes"
              f" | {time.monotonic() - began:.3f} s", flush=True)
        return 0
    if output.exists():
        raise FileExistsError(f"Use a new material directory: {output}")
    wsl = ["wsl.exe", "-d", args.wsl_distro, "--exec"] if os.name == "nt" else None
    model, adapter = asset_paths(args, wsl)
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.parent / f".{output.name}.prepare.lock"
    with lock.open("x"):
        pass
    try:
        if output.exists():
            raise FileExistsError(f"Use a new material directory: {output}")
        with TemporaryDirectory(prefix=".moeclipse-prepare-", dir=output.parent) as temporary:
            root = Path(temporary).resolve() / "pool"
            root.mkdir()
            began = time.monotonic()
            print("Checking pinned model weights and LoRA", flush=True)
            model_identity(model, adapter, verify_weights=True)
            factor_pins = export_lora(adapter, root / "apc")
            input_seconds = time.monotonic() - began
            if wsl:
                worker = wsl_path(wsl, "-u", HERE / "prepare_materials.py")
                pins_path, stages_path = root.parent / "factors.json", root.parent / "stages.json"
                json_file(pins_path, factor_pins)
                paths = [wsl_path(wsl, "-u", path) for path in (model, adapter, root, pins_path, stages_path)]
                subprocess.run([*wsl, "python3", "-B", worker, "generate", *paths, str(input_seconds)],
                               check=True)
                receipt = load(stages_path)
            else:
                receipt = generate(model, adapter, root, input_seconds, factor_pins)
            receipt = finish(root, receipt, factor_pins)
            receipt["elapsed_seconds"] = time.monotonic() - began
            json_file(root / RECEIPT, receipt)
            if output.exists():
                raise FileExistsError(f"Use a new material directory: {output}")
            root.rename(output)
    finally:
        lock.unlink()
    print(f"Benchmark replay materials ready in {time.monotonic() - began:.3f} s | "
          f"config {output / 'resources.json'}", flush=True)
    return 0
