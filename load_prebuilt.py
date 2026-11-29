"""Bind extracted MoEclipse release resources to reviewer-local files."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from formal_stage4.common import ROOT, canonical, load, sha, write_json
from formal_stage4.linear import requirements
from fresh_request.readout_budget import finite_readout_costs
from fresh_request.static_cache import read_cache
from prepare_materials import EXPERTS, LAYERS, PROJECTIONS, factor_paths, w0_tasks
from replay_resources import ReplayResources
from runtime import ADAPTER_HASH, MODEL_FILES, model_identity


def tensor_catalog(assets, private_apc):
    pins = requirements()
    files = {}
    layers = {}

    def bind(path, digest, *, private=False):
        path = path.resolve(strict=True)
        if path not in files:
            if not path.is_file() or any(char.isspace() for char in str(path)):
                raise ValueError(f"Invalid tensor path: {path}")
            if private and sha(path) != digest:
                raise ValueError(f"Private LoRA factor differs from the pinned adapter: {path}")
            files[path] = (path.stat().st_size, digest)
        elif files[path][1] != digest:
            raise ValueError(f"Conflicting tensor hashes: {path}")
        return str(path)

    for layer in range(LAYERS):
        cloud = assets / "tensors/cloud" / str(layer)
        w0, apc = {}, {}
        for key, name, _, _, columns in w0_tasks():
            digest = pins[f"W0:L{layer}:{key}"]["details"]["W_sha256"]
            w0[key] = {"columns": columns, "W_path": bind(cloud / f"{name}.bin", digest),
                       "W_sha256": digest}
        for expert in range(EXPERTS):
            for index, projection in enumerate(PROJECTIONS):
                a, halves = factor_paths(layer, expert, projection)
                for half, b in enumerate(halves):
                    key = f"E{expert}_P{index}_H{half}"
                    details = pins[f"APC:L{layer}:{key}"]["details"]
                    row = {}
                    for label, path in (("W", cloud / f"{key}.bin"), ("A", private_apc / a),
                                        ("B", private_apc / b)):
                        digest = details[f"{label}_sha256"]
                        row[f"{label}_sha256"] = digest
                        row[f"{label}_path"] = bind(path, digest, private=label != "W")
                    apc[f"{expert}:{index}:{half}"] = row
        layers[str(layer)] = {"W0": w0, "APC": apc}
    catalog = {"version": 1, "model_config_sha256": MODEL_FILES["config.json"],
               "LoRA_sha256": ADAPTER_HASH, "layers": layers}
    return catalog, sum(size for size, _ in files.values())


def bind_static(assets, private_apc, cache):
    if cache.exists():
        raise FileExistsError(cache)
    static = assets / "static"
    receipt = load(static / "static.template.json")
    report = "vm/reports/fresh_vm_accounting_build.json"
    catalog, tensor_bytes = tensor_catalog(assets, private_apc)
    files = {*receipt["file_sha256"], "head.q20",
             *(f"vm/{name}" for name in load(static / report)["files"])}
    for name in files:
        (static / name).resolve(strict=True)

    with TemporaryDirectory(prefix=".moeclipse-bind-", dir=cache.parent) as temporary:
        staged = Path(temporary)
        for name in sorted(files):
            destination = staged / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.symlink_to(static / name)
        external = staged / "vm/external"
        external.mkdir()
        (external / "MP-SPDZ").symlink_to(ROOT / "bin", target_is_directory=True)
        catalog_path = staged / "tensor-catalog.json"
        write_json(catalog_path, catalog)
        receipt.update(external_tensors={"path": str(catalog_path), "sha256": sha(catalog_path)},
                       tensor_bytes=tensor_bytes, external_tensor_bytes=tensor_bytes)
        draft = staged / "static.json"
        write_json(draft, receipt)
        verified = read_cache(staged)
        finite_readout_costs(verified["costs"])
        receipt["external_tensors"]["path"] = str(cache / catalog_path.name)
        draft.write_text(canonical(receipt) + "\n", encoding="utf-8")
        if cache.exists():
            raise FileExistsError(cache)
        staged.rename(cache)
    return cache


def bind_quick(assets, model, adapter, local_replay, config):
    model_identity(model, adapter)
    public = assets / "benchmark"
    config_data = {
        "model": str(model), "lora": str(adapter),
        "materials": {"w0_manifests": {role: str(public / f"w0/{role}.json")
                                      for role in ("cloud", "edge")},
                      "apc_index": str(local_replay / "apc/index.json"),
                      "semi2k": str(public / "semi2k"), "p2": str(public / "p2"),
                      "kkot": str(local_replay / "kkot")},
        "path_mappings": [],
    }
    encoded = json.dumps(config_data, indent=2) + "\n"
    with TemporaryDirectory(prefix=".moeclipse-config-", dir=config.parent) as temporary:
        draft = Path(temporary) / config.name
        draft.write_text(encoded, encoding="utf-8")
        ReplayResources.from_file(draft).check_paths()
    with config.open("x", encoding="utf-8") as file:
        file.write(encoded)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    full = modes.add_parser("full", help="Bind an extracted static cache and local LoRA factors")
    full.add_argument("--assets", type=Path, required=True)
    full.add_argument("--private-apc", type=Path, required=True, help="Local directory containing factors/")
    full.add_argument("--cache", type=Path, required=True, help="New cache directory")
    quick = modes.add_parser("quick", help="Bind public replay resources and the local replay supplement")
    quick.add_argument("--assets", type=Path, required=True)
    quick.add_argument("--model", type=Path, required=True)
    quick.add_argument("--adapter", type=Path, required=True)
    quick.add_argument("--local-replay", type=Path, required=True, help="Local directory containing apc/ and kkot/")
    quick.add_argument("--config", type=Path, required=True, help="New local configuration file")
    args = parser.parse_args()
    if args.mode == "full":
        cache = bind_static(args.assets.resolve(strict=True), args.private_apc.resolve(strict=True), args.cache.resolve())
        print(f"Verified prebuilt static cache | {cache}")
    else:
        config = bind_quick(args.assets.resolve(strict=True), args.model.resolve(strict=True),
                            args.adapter.resolve(strict=True), args.local_replay.resolve(strict=True),
                            args.config.resolve())
        print(f"Verified Quick Demo resource paths | {config}")


if __name__ == "__main__":
    main()
