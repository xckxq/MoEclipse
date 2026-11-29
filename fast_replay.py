"""Connect the unchanged layer engine to read-only benchmark resources."""

from functools import cache
import os
import signal
import time

from engine.layer_runtime import PromptLayer
from engine.shares import ROLES, write_words
from replay_resources import legacy_key, load


class ReplayCatalogs:
    def __init__(self, resources, local, model):
        self.resources, self.model = resources, model
        self.weights = local / "weights"
        self.weights.mkdir()

    @cache
    def shard_alias(self, shard):
        alias = self.weights / shard.name
        alias.symlink_to(shard)
        return alias

    def weight(self, directory, key, name, shape, first=0, rows=None):
        shard, offset = self.model.bf16_slice(name, shape)
        height, width = shape
        descriptor = directory / (key + ".w")
        encoding = "BF16_REPLAY_DOWN" if width == 1024 else "BF16"
        descriptor.write_text(
            f"{encoding} {self.shard_alias(shard)} {offset + 2 * width * first} {rows or height} {width} 2048\n")
        return descriptor

    def w0(self, directory, index):
        for role, manifest in zip(ROLES, (self.resources.cloud_manifest, self.resources.edge_manifest)):
            masks = load(self.resources.resolve(load(manifest)["w0"][str(index)]["masks"], manifest.parent))
            own = directory / role
            own.mkdir(parents=True)
            rows = []
            for name in ("q", "k", "v", "o", "router"):
                columns = 64 if name == "router" else 1024
                weight = "-"
                if role == "cloud":
                    suffix = "mlp.gate.weight" if name == "router" else f"self_attn.{name}_proj.weight"
                    weight = self.weight(own, name, f"model.layers.{index}.{suffix}",
                                         (64 if name == "router" else 2048, 2048))
                for half in range(1 if name == "router" else 2):
                    key = f"{name}0_{half}"
                    mask = masks[key]
                    values = mask["P_C"][:columns] if role == "cloud" else mask["R_E"] + mask["P_E"][:columns]
                    material = own / (key + ".bin")
                    write_words(material, values)
                    rows.append(f"{key} {columns} {weight} {material}")
            (own / "catalog.tsv").write_text("\n".join(rows) + "\n")
        return directory

    @cache
    def apc_sources(self):
        return load(self.resources.apc_index)["apc"]

    def apc_layer(self, index):
        source = self.apc_sources()[str(index)]
        pool = self.resources.resolve(source["pool"], self.resources.apc_index.parent)
        bundles = load(self.resources.resolve(source["catalog"], pool))["bundles"]
        if any(f"l{index}_e{expert}_g0" not in bundles for expert in range(64)):
            raise ValueError(f"Layer {index} requires the full 64-expert APC replay catalog")
        return pool, bundles

    def apc(self, directory, plan):
        began = time.monotonic()
        pool, bundles = self.apc_layer(plan.layer_id)
        tasks = {}
        for projection, name in enumerate(("gate", "up", "down")):
            for task in plan.matmuls(name):
                tasks.setdefault((task.expert_id, projection, task.output_half), name)
        active = {expert: f"l{plan.layer_id}_e{expert}_g0" for expert, _, _ in tasks}
        for role in ROLES:
            own = directory / role
            own.mkdir(parents=True)
            rows, paths = [], {}
            for expert, key in active.items():
                paths[expert] = own / (key + ".json")
                paths[expert].symlink_to(self.resources.resolve(bundles[key][role + "_material_path"], pool))
            for (expert, projection, half), name in tasks.items():
                w = "-"
                if role == "cloud":
                    tensor = f"model.layers.{plan.layer_id}.mlp.experts.{expert}.{name}_proj.weight"
                    shape = (2048, 1024) if name == "down" else (1024, 2048)
                    w = self.weight(own, f"{expert}_{projection}_{half}", tensor, shape, 1024 * half, 1024)
                rows.append(f"{expert}:{projection}:{half} {w} {paths[expert]} {active[expert]}_{name}_{half}")
            (own / "catalog.tsv").write_text("\n".join(rows) + "\n")
            if role == "edge":
                # Keep historical digests for the two down slices sharing A.
                factors = {legacy_key(path): (self.resources.resolve(path, pool), digest)
                           for key in active.values()
                           for path, digest in bundles[key]["artifact_sha256"].items()
                           if legacy_key(path).rsplit("/", 1)[-1] in ("A.bin", "B.bin")}
                with (own / "lora_paths.tsv").open("w", encoding="utf-8") as catalog:
                    for ref, (path, digest) in factors.items():
                        fields = (ref, str(path), digest)
                        if any("\t" in field or "\n" in field or "\r" in field for field in fields):
                            raise ValueError("LoRA paths may not contain tab or newline characters")
                        catalog.write("\t".join(fields) + "\n")
        self.apc_catalog_seconds = time.monotonic() - began
        return directory


def run_layer(local, resources, catalogs, inputs, output, launch, usage, record_usage):
    processes = []
    meters = output.parent / (output.name + ".meters")
    meters.mkdir()

    def start(command, **kwargs):
        command = list(map(str, command))
        rank = int(command[command.index("-p") + 1]) if "-p" in command else int(command[1])
        role = ("cloud", "edge")[rank]
        meter = meters / f"{len(processes):02d}-{role}.txt"
        child = launch(["/usr/bin/time", "-v", "-o", str(meter), "--", *command],
                       start_new_session=True, **kwargs)
        processes.append((child, role, meter))
        return child

    try:
        receipt = PromptLayer(inputs, output, local=local, resources=resources, catalogs=catalogs,
                              launch=start, timeout=900, capacity=8192).run()
    except BaseException:
        for child, _, _ in processes:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for child, _, _ in processes:
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        raise
    for child, role, meter in processes:
        if child.wait() != 0:
            raise RuntimeError(f"The {role} worker exited with {child.returncode}")
        record_usage(usage, role, meter)
        meter.unlink()
    meters.rmdir()
    receipt["apc_catalog_seconds"] = catalogs.apc_catalog_seconds
    return receipt
