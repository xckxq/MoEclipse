"""Initialize and bind immutable, model-scoped inputs for Full Reproduction."""

import os
from pathlib import Path
import time

import readout
from replay import PROMPT_IDS
from runtime import ADAPTER_HASH, MODEL_FILES, local_public_inputs, model_identity
from formal_stage4 import front, linear, resident_linear
from formal_stage4.common import INPUT, PRIVACY, ROOT, digest, load, sha, write_json
from privacy_exp.runtime.semi2k import program_digest

from .assets import stage_assets
from .protocol import TAPES, calibrate, release_vm, wrapper_source


def program_identity():
    return {
        "vm": sha(ROOT / "bin/semi2k-party.x"),
        "library": sha(ROOT / "bin/libSPDZ.so"),
        "budgets": {stage: program_digest(TAPES / stage, f"attention_{stage}") for stage in front.LABELS},
        "readout": readout.load_stages(ROOT / "programs"),
        "requirements": sha(PRIVACY / "config/material_requirements.json"),
        "model": MODEL_FILES, "adapter": ADAPTER_HASH, "tokens": list(PROMPT_IDS),
    }


def bind_tensors(cache, external=None):
    linear.static_layers.cache_clear()
    if external is None:
        os.environ.pop("MOECLIPSE_FRESH_TENSOR_CATALOG", None)
        os.environ["MOECLIPSE_FRESH_TENSORS"] = str(cache / "tensors")
    else:
        os.environ["MOECLIPSE_FRESH_TENSOR_CATALOG"] = str(external)
        data = load(external)
        if data["model_config_sha256"] != MODEL_FILES["config.json"] or data["LoRA_sha256"] != ADAPTER_HASH:
            raise RuntimeError("External tensor catalog is for a different model or adapter")


def tensor_inventory():
    paths = set()
    for layer, kind, tile in resident_linear.all_tiles(range(16)):
        for spec in linear.linear_scope(layer, kind, tile)[3].values():
            path = Path(spec["path"])
            if not path.is_absolute() or not path.is_file() or any(char.isspace() for char in str(path)):
                raise RuntimeError(f"Invalid static tensor path at layer {layer}")
            paths.add(path)
    if len(paths) != 12_368:
        raise RuntimeError("Incomplete W0/APC tensor catalog")
    return sum(path.stat().st_size for path in paths)


def init(cache, model_dir, adapter, factors, external, work):
    if (cache / "static.json").exists():
        value = read_cache(cache)
        print(f"Reused static cache | {value['storage_bytes']:,} bytes", flush=True)
        return value
    start = time.monotonic()
    pins = program_identity()
    if external is None:
        tensors = cache / "tensors"
        tensors.mkdir(exist_ok=True)
        stage_assets(model_dir, adapter, factors, tensors)
    else:
        external = external.resolve(strict=True)
        model_identity(model_dir, adapter)
    bind_tensors(cache, external)
    tensor_bytes = tensor_inventory()
    static_budget = load(Path(__file__).with_name("front_budget.json"))
    if static_budget["vm"] == pins["vm"] and static_budget["library"] == pins["library"] and \
            {key: row["program_sha256"] for key, row in static_budget["stages"].items()} == pins["budgets"]:
        budgets = static_budget["stages"]
    else:
        budgets = calibrate(work)
    model = readout.PublicModel(model_dir)
    public = cache / "public"
    if not (public / "constants.json").exists():
        if not public.exists():
            _, layers = local_public_inputs(model, public, tokens=PROMPT_IDS)
            write_json(public / "constants.json",
                       {"layers": layers, "gamma": model.q20("model.norm.weight", (INPUT,))})
        else:
            raise RuntimeError("Incomplete public input initialization")
    head = cache / "head.q20"
    if not (cache / "head.json").exists():
        weights = model.array("lm_head.weight", (readout.VOCAB, INPUT))
        with head.open("xb") as stream:
            for start_row in range(0, readout.VOCAB, 256):
                stream.write(model.quantize(weights[start_row:start_row + 256]).astype("<i8", copy=False).tobytes())
            stream.flush()
            os.fsync(stream.fileno())
        write_json(cache / "head.json", {"sha256": sha(head)})
    elif load(cache / "head.json")["sha256"] != sha(head):
        raise RuntimeError("Cached vocabulary projection changed")
    runtime = cache / "vm"
    if not runtime.exists():
        release_vm(runtime, readout=True)
    runtime_report = runtime / "reports/fresh_vm_accounting_build.json"
    files = ("public/constants.json", "public/embedding.r128", "head.json",
             "vm/reports/fresh_vm_accounting_build.json")
    cached_bytes = sum(path.stat().st_size for path in cache.rglob("*") if path.is_file() and not path.is_symlink())
    verify_vm(runtime, runtime_report)
    hashes = {key: sha(cache / key) for key in files}
    result = dict(version=1, compatibility=digest(pins), budgets=budgets, costs=pins["readout"],
                  external_tensors={"path": str(external), "sha256": sha(external)} if external else None,
                  static_seconds=time.monotonic() - start, storage_bytes=cached_bytes,
                  tensor_bytes=tensor_bytes, external_tensor_bytes=tensor_bytes if external else 0,
                  calibrations_reused=budgets is static_budget["stages"],
                  file_sha256=hashes)
    write_json(cache / "static.json", result)
    print(f"Static initialization {result['static_seconds']:.2f} s | {cached_bytes:,} local bytes", flush=True)
    return result


def verify_vm(runtime, report):
    if ((runtime / "external/MP-SPDZ").resolve(strict=True) != (ROOT / "bin").resolve(strict=True)
            or (runtime / "build/fresh_vm_accounting/fresh_vm_accounting.cpp").read_text() != wrapper_source(readout=True)
            or any(sha(runtime / name) != expected for name, expected in load(report)["files"].items())):
        raise RuntimeError("Cached finite wrapper differs from pinned runtime")


def read_cache(cache):
    value = load(cache / "static.json")
    if value["version"] != 1 or value["compatibility"] != digest(program_identity()):
        raise RuntimeError("Static cache is incompatible with this release")
    for name, expected in value["file_sha256"].items():
        if sha(cache / name) != expected:
            raise RuntimeError(f"Cached static file changed: {name}")
    if load(cache / "head.json")["sha256"] != sha(cache / "head.q20"):
        raise RuntimeError("Cached vocabulary projection changed")
    external = value["external_tensors"]
    if external and sha(external["path"]) != external["sha256"]:
        raise RuntimeError("External static tensor catalog changed")
    bind_tensors(cache, Path(external["path"]) if external else None)
    verify_vm(cache / "vm", cache / "vm/reports/fresh_vm_accounting_build.json")
    return value
