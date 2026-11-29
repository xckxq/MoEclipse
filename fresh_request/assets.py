"""Expand the pinned public model into the validated linear tensor layout."""

import hashlib
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from formal_stage4.common import INPUT, OUTPUT
from formal_stage4.linear import requirements
from prepare_materials import EXPERTS, LAYERS, PROJECTIONS, factor_paths, w0_tasks
from readout import PublicModel
from runtime import model_identity


def checked_write(path, data, expected):
    if hashlib.sha256(data).hexdigest() != expected:
        raise RuntimeError(f"Static tensor differs from the validated model layout: {path.name}")
    path.write_bytes(data)


def export_layer(model, factors, root, layer):
    import numpy as np

    pins_by_scope = requirements()
    prefix = f"model.layers.{layer}."
    cloud, edge = root / "cloud" / str(layer), root / "edge" / str(layer)
    cloud.mkdir(parents=True)
    edge.mkdir(parents=True)

    def weights(key, shape):
        return model.quantize(model.array(prefix + key, shape))

    for name, projection, half, rows, _ in w0_tasks():
        if half:
            continue
        key = "mlp.gate.weight" if projection == "router" else f"self_attn.{projection}_proj.weight"
        values = weights(key, (rows, INPUT))
        checked_write(cloud / f"{projection}.bin", values.astype("<i8", copy=False).tobytes(),
                      pins_by_scope[f"W0:L{layer}:{name}"]["details"]["W_sha256"])
    for expert in range(EXPERTS):
        for index, projection in enumerate(PROJECTIONS):
            name = f"mlp.experts.{expert}.{projection}_proj.weight"
            down = projection == "down"
            values = weights(name, (INPUT, OUTPUT) if down else (OUTPUT, INPUT))
            if down:
                # Canonical Down weights use the frozen replay layout's unit padding.
                values = np.pad(values, ((0, 0), (0, INPUT - OUTPUT)), constant_values=1)
            a, b = factor_paths(layer, expert, projection)
            for half in range(2 if down else 1):
                key = f"E{expert}_P{index}_H{half}"
                pins = pins_by_scope[f"APC:L{layer}:{key}"]["details"]
                rows = values[half * OUTPUT:(half + 1) * OUTPUT]
                checked_write(cloud / f"{key}.bin", rows.astype("<i8", copy=False).tobytes(), pins["W_sha256"])
                for name, source in (("A", a), ("B", b[half])):
                    checked_write(edge / f"{key}_{name}.bin", (factors / source).read_bytes(),
                                  pins[f"{name}_sha256"])


def stage_assets(model_dir, adapter, factors, root):
    started = time.monotonic()
    model_identity(model_dir, adapter, verify_weights=True)
    with ExitStack() as stack:
        if factors is None:
            from prepare import export_lora

            factors = Path(stack.enter_context(TemporaryDirectory(prefix=".lora-", dir=root)))
            export_lora(adapter, factors)
        model = PublicModel(model_dir)
        for layer in range(LAYERS):
            export_layer(model, factors, root, layer)
            print(f"Static tensors {layer + 1:02}/{LAYERS} ready", flush=True)
    return time.monotonic() - started
