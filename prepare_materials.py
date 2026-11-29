"""Offline preparation for the frozen benchmark replay ABI."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import json
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from build_fast_workers import weight_header
from readout import HERE, PublicModel, digest
from runtime import ADAPTER_HASH, HIDDEN, LAYERS

ROLES = ("cloud", "edge")
EXPERTS, RANK, TILE, PACKET = 64, 8, 1024, 8192
PROJECTIONS = ("gate", "up", "down")
TILES = tuple((name, half) for name in PROJECTIONS for half in range(2 if name == "down" else 1))
# Source pool lengths for the replay FIFO, in records per role/owner.
BANKS = {
    "decoder_front_norm_raw": (1048885, 8989, 12322),
    "decoder_front_attention": (532775, 55045, 16463),
    "decoder_front_post": (1048885, 8989, 16463),
    "decoder_front_router": (52924, 97970, 202),
    "combine_t0": (262196, 0, 18483),
}
HEADER = bytes.fromhex("0a000000000000005a325e31323880000000")
RING_MASK = (1 << 128) - 1
SNAPSHOT_TAG = "limb_ctx00"
SNAPSHOT_BYTES = (10556275, 1044339)
RECEIPT = "offline_material.json"
MARKERS = {"BENCHMARK_REPLAY_ONLY": True, "PRODUCTION_REUSE_SAFE": False}


def json_file(path, document):
    path.write_text(json.dumps(document, separators=(",", ":")) + "\n", encoding="utf-8")


def factor_paths(layer, expert, projection):
    root = Path("factors") / f"l{layer}_e{expert}" / projection
    b_paths = (root / "0/B.bin", root / "1/B.bin") if projection == "down" else (root / "B.bin",)
    return root / "A.bin", b_paths


def bundle_key(layer, expert):
    return f"l{layer}_e{expert}_g0"


def bank_dir(root, name):
    return root / "semi2k" / name / "Player-Data/2-DR-128"


def bank_files(bits, triples, inputs):
    for rank in range(2):
        yield f"Bits-DR-P{rank}", bits * 16
        if triples:
            yield f"Triples-DR-P{rank}", triples * 48
        for owner in range(2):
            yield f"Inputs-DR-P{rank}-{owner}", inputs * (32 if rank == owner else 16)
        yield f"Opens-DR-P{rank}", 0


def word(data):
    return int.from_bytes(data, "little")


def unpack(data):
    return [word(data[i:i + 16]) for i in range(0, len(data), 16)]


def expect_size(path, size):
    if path.stat().st_size != size:
        raise ValueError(f"Incorrect material size for {path}")


def linear_record(path, fields):
    data = path.read_bytes()
    if len(data) != 16 * sum(count for _, count in fields):
        raise ValueError(f"Incorrect linear dealer output for {path}")
    values = unpack(data)
    result, offset = {}, 0
    for name, count in fields:
        result[name] = values[offset:offset + count]
        offset += count
    return result


def w0_tasks():
    for projection in ("q", "k", "v", "o", "router"):
        columns = 64 if projection == "router" else HIDDEN
        for half in range(1 if projection == "router" else 2):
            yield f"{projection}0_{half}", projection, half, columns, min(columns, TILE)


def write_tasks(directory, layer, model, weights, apc_view):
    prefix = f"model.layers.{layer}."
    tasks = []

    def descriptor(name, key, shape, first, rows, encoding):
        shard, offset = model.bf16_slice(prefix + name, shape)
        columns = shape[1]
        path = directory / (key + ".w")
        line = f"{encoding} {weights / shard.name} {offset + 2 * first * columns} {rows} {columns} {HIDDEN}"
        path.write_text(line + "\n", encoding="ascii")
        return path

    for key, proj, half, columns, outputs in w0_tasks():
        name = "mlp.gate.weight" if proj == "router" else f"self_attn.{proj}_proj.weight"
        weight = descriptor(name, proj, (columns, HIDDEN), 0, columns, "BF16")
        tasks.append(f"{key} {weight} - - {half} {outputs} {columns}")
    for expert in range(EXPERTS):
        for proj, half in TILES:
            key = f"{expert}_{proj}_{half}"
            shape = (HIDDEN, TILE) if proj == "down" else (TILE, HIDDEN)
            encoding = "BF16_REPLAY_DOWN" if proj == "down" else "BF16"
            weight = descriptor(f"mlp.experts.{expert}.{proj}_proj.weight",
                                key, shape, half * TILE, TILE, encoding)
            a, bs = factor_paths(layer, expert, proj)
            tasks.append(f"{key} {weight} {apc_view/a} {apc_view/bs[half]} 0 {TILE} {TILE}")
    (directory / "dealer.tsv").write_text("\n".join(tasks) + "\n", encoding="ascii")


def export_layer(root, directory, layer, factor_pins):
    for role in ROLES:
        masks = {}
        for key, _, _, _, outputs in w0_tasks():
            fields = (("P_C", outputs),) if role == "cloud" else (("R_E", HIDDEN), ("P_E", outputs))
            masks[key] = linear_record(directory / role / key, fields)
        json_file(root / "w0" / role / f"l{layer}.json", masks)

    apc = root / "apc"
    bundles = {}
    for expert in range(EXPERTS):
        key = bundle_key(layer, expert)
        bundle = {"artifact_sha256": {}}
        for proj in PROJECTIONS:
            a, bs = factor_paths(layer, expert, proj)
            for path in (a, *bs):
                key_path = path.as_posix()
                bundle["artifact_sha256"][key_path] = factor_pins[key_path]
        for role, suffix in zip(ROLES, ("C", "E")):
            payload = {}
            fields = ((f"R_{suffix}", HIDDEN), (f"P_{suffix}", TILE), (f"T_{suffix}", TILE))
            for proj, half in TILES:
                record = linear_record(directory / role / f"{expert}_{proj}_{half}", fields)
                if role == "edge":
                    a, bs = factor_paths(layer, expert, proj)
                    record.update(A_path=a.as_posix(), B_path=bs[half].as_posix())
                payload[f"{key}_{proj}_{half}"] = record
            path = f"{role}/{key}.json"
            json_file(apc / path, payload)
            bundle[f"{role}_material_path"] = path
        bundles[key] = bundle
    json_file(apc / "layers" / f"l{layer}.json", {"bundles": bundles})


def check_linear_sample(root, directory, layer, model):
    """Check one output row per projection, including both padded Down tiles."""
    import numpy as np

    prefix = f"model.layers.{layer}."

    def q20_row(name, shape, row):
        return model.quantize(model.array(prefix + name, shape)[row]).tolist()

    def dot(left, right):
        return sum(x * y for x, y in zip(left, right))

    cloud, edge = directory / "cloud", directory / "edge"
    c = linear_record(cloud / "router0_0", (("P", 64),))
    e = linear_record(edge / "router0_0", (("R", HIDDEN), ("P", 64)))
    w = q20_row("mlp.gate.weight", (64, HIDDEN), 0)
    if ((c["P"][0] + e["P"][0] - dot(w, e["R"])) & RING_MASK) != 0:
        raise ValueError(f"Incorrect W0 correlation at layer {layer}")

    expert = layer % EXPERTS
    apc = root / "apc"
    fields = (("R", HIDDEN), ("P", TILE), ("T", TILE))
    for proj, half in TILES:
        key = f"{expert}_{proj}_{half}"
        c = linear_record(cloud / key, fields)
        e = linear_record(edge / key, fields)
        shape = (HIDDEN, TILE) if proj == "down" else (TILE, HIDDEN)
        w = q20_row(f"mlp.experts.{expert}.{proj}_proj.weight", shape, half * TILE)
        if proj == "down":
            w.extend([1] * TILE)
        a, bs = factor_paths(layer, expert, proj)
        left = np.fromfile(apc / a, dtype="<i8").reshape(RANK, HIDDEN).tolist()
        right = np.fromfile(apc / bs[half], dtype="<i8", count=RANK).tolist()
        z = dot(right, [dot(row, c["R"]) for row in left])
        if ((c["P"][0] + e["P"][0] - dot(w, e["R"])) & RING_MASK) != 0:
            raise ValueError(f"Incorrect APC W0 correlation at layer {layer}, tile {key}")
        if ((c["T"][0] + e["T"][0] - z) & RING_MASK) != 0:
            raise ValueError(f"Incorrect APC LoRA correlation at layer {layer}, tile {key}")


def build_dealers(work):
    source = HERE / "native/prepare"
    (work / "weight_view.hpp").write_text(weight_header(), encoding="utf-8")
    for name, flags in (("prepare_generic", []), ("prepare_linear", ["-mavx2"])):
        subprocess.run(["g++", "-O3", "-std=c++17", *flags, "-I", work,
                        source / (name + ".cpp"), "-o", work / name], check=True)


def prepare_linear(root, directory, model_path, factor_pins):
    model = PublicModel(model_path)
    weights, apc_view = directory / "weights", directory / "apc"
    weights.mkdir()
    for name in set(model.index.values()):
        (weights / name).symlink_to(model_path / name)
    apc_view.symlink_to(root / "apc", target_is_directory=True)
    for role in ROLES:
        (root / "w0" / role).mkdir(parents=True)
        (root / "apc" / role).mkdir()
    (root / "apc/layers").mkdir()

    def prepare_layer(layer):
        began = time.monotonic()
        with TemporaryDirectory(prefix=f"l{layer}-", dir=directory) as temporary:
            scratch = Path(temporary)
            for role in ROLES:
                (scratch / role).mkdir()
            write_tasks(scratch, layer, model, weights, apc_view)
            subprocess.run([directory / "prepare_linear", scratch], check=True)
            check_linear_sample(root, scratch, layer, model)
            export_layer(root, scratch, layer, factor_pins)
        return time.monotonic() - began

    durations = {}
    with ThreadPoolExecutor(max_workers=4) as workers:
        pending = {workers.submit(prepare_layer, layer): layer for layer in range(LAYERS)}
        try:
            for future in as_completed(pending):
                layer = pending[future]
                durations[str(layer)] = future.result()
                print(f"Linear material {len(durations)}/{LAYERS} layers | "
                      f"layer {layer:02} | {EXPERTS} experts | {durations[str(layer)]:.3f} s", flush=True)
        finally:
            for future in pending:
                future.cancel()
    for role in ROLES:
        json_file(root / "w0" / f"{role}.json",
                  {"w0": {str(layer): {"masks": f"{role}/l{layer}.json"} for layer in range(LAYERS)}})
    json_file(root / "apc/index.json",
              {"apc": {str(layer): {"pool": ".", "catalog": f"layers/l{layer}.json"}
                       for layer in range(LAYERS)}})
    return durations


def save_snapshots(root, directory):
    """Run the original save-only setup inside a fresh loopback namespace."""
    subprocess.run(["ip", "link", "set", "lo", "up"], check=True)
    processes = []
    env = {**os.environ, "SCI_BENCHMARK_NUM_TOKENS": "1"}
    with ExitStack() as stack:
        try:
            for rank, role in enumerate(ROLES):
                work = directory / role
                control = work / "preproc_pool/demo/trunc40" / SNAPSHOT_TAG / "ready"
                control.parent.mkdir(parents=True)
                raw = (root / "p2" / role / "dabits.bin").read_bytes()
                n = 13 * PACKET
                tag = SNAPSHOT_TAG.encode("ascii")
                setup = work / "setup.dabits"
                setup.write_bytes(b"TR40DB01" + struct.pack("<BIH", rank, TILE, len(tag)) + tag
                                  + raw[:2*TILE] + raw[n:n+2*TILE*16])
                target = root / "kkot" / role
                target.mkdir(parents=True)
                argv = [HERE / "bin/limb_trunc40", str(rank), "31450", str(TILE), work / "absent",
                        work / "out", work / "stats", work / "audit", SNAPSHOT_TAG, control,
                        "demo", "--save", setup, target / "snapshot"]
                log = stack.enter_context((work / "snapshot.log").open("w+", encoding="utf-8"))
                processes.append((subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT), log))
            for process, log in processes:
                if process.wait(timeout=90):
                    log.seek(0)
                    raise RuntimeError("SCI/KKOT snapshot generation failed\n" + log.read()[-2000:])
                log.seek(0)
                if "SCI_KKOT_SNAPSHOT_SAVED=YES" not in log.read():
                    raise RuntimeError("Missing SCI/KKOT snapshot completion marker")
        finally:
            for process, _ in processes:
                if process.poll() is None:
                    process.kill()
                    process.wait()


def sample_values(path, index, size, header=0):
    with path.open("rb") as source:
        source.seek(header + index * size)
        data = source.read(size)
    if len(data) != size:
        raise ValueError(f"Truncated material record in {path}")
    return unpack(data)


def sample_indices(count):
    return (0, count // 2, count - 1)


def check_triples(cloud, edge, count, header):
    for i in sample_indices(count):
        a, b, c = [(x + y) & RING_MASK for x, y in
                   zip(sample_values(cloud, i, 48, header), sample_values(edge, i, 48, header))]
        if ((a * b) & RING_MASK) != c:
            raise ValueError(f"Invalid Beaver triple in {cloud}")


def check_generic(root):
    for name, (bits, triples, inputs) in BANKS.items():
        path = bank_dir(root, name)
        for filename, data_bytes in bank_files(bits, triples, inputs):
            file = path / filename
            expect_size(file, len(HEADER) + data_bytes)
            with file.open("rb") as source:
                if source.read(len(HEADER)) != HEADER:
                    raise ValueError(f"Invalid Semi2k header in {file}")
        for i in sample_indices(bits):
            bit = sum(sample_values(path / f"Bits-DR-P{rank}", i, 16, len(HEADER))[0]
                      for rank in range(2)) & RING_MASK
            if bit not in (0, 1):
                raise ValueError(f"Invalid random bit in {name}")
        if triples:
            check_triples(path / "Triples-DR-P0", path / "Triples-DR-P1", triples, len(HEADER))
        for owner in range(2):
            for i in sample_indices(inputs):
                own, clear = sample_values(path / f"Inputs-DR-P{owner}-{owner}", i, 32, len(HEADER))
                peer, = sample_values(path / f"Inputs-DR-P{1-owner}-{owner}", i, 16, len(HEADER))
                if ((own + peer) & RING_MASK) != clear:
                    raise ValueError(f"Invalid input mask in {name}")

    p2 = root / "p2"
    n = 13 * PACKET
    for rank, role in enumerate(ROLES, start=1):
        expect_size(p2 / role / "triples.bin", 30 * PACKET * 16)
        expect_size(p2 / role / "dabits.bin", n * 17)
        snapshot = root / "kkot" / role / f"snapshot{rank}.bin"
        expect_size(snapshot, SNAPSHOT_BYTES[rank - 1])
        magic = b"SCI_KKOT_BENCHMARK_V1"
        tag = f"trunc40-limb-v1_{SNAPSHOT_TAG}".encode("ascii")
        header = struct.pack("<I", len(magic)) + magic + struct.pack("<I", len(tag)) + tag
        header += struct.pack("<6i", rank, TILE, 1, 20, 1, 0)
        with snapshot.open("rb") as source:
            if source.read(len(header)) != header:
                raise ValueError(f"Invalid SCI/KKOT role or replay context in {snapshot}")
    check_triples(p2 / "cloud/triples.bin", p2 / "edge/triples.bin", 10 * PACKET, 0)
    for i in sample_indices(n):
        shares = [sample_values(p2 / role / "dabits.bin", i, 16, n)[0] for role in ROLES]
        bits = [sample_values(p2 / role / "dabits.bin", i, 1)[0] for role in ROLES]
        if any(bit not in (0, 1) for bit in bits) or (sum(shares) & RING_MASK) != (bits[0] ^ bits[1]):
            raise ValueError("Invalid P2 daBit")


def expected_files(root) -> Iterator[Path]:
    yield root / "resources.json"
    yield root / "apc/index.json"
    for role in ROLES:
        yield root / "w0" / f"{role}.json"
        yield root / "p2" / role / "dabits.bin"
        yield root / "p2" / role / "triples.bin"
    for rank, role in enumerate(ROLES, start=1):
        yield root / "kkot" / role / f"snapshot{rank}.bin"
    for name, counts in BANKS.items():
        for path, _ in bank_files(*counts):
            yield bank_dir(root, name) / path
    for layer in range(LAYERS):
        yield root / "apc/layers" / f"l{layer}.json"
        for role in ROLES:
            yield root / "w0" / role / f"l{layer}.json"
        for expert in range(EXPERTS):
            for role in ROLES:
                yield root / "apc" / role / (bundle_key(layer, expert) + ".json")
            for proj in PROJECTIONS:
                a, bs = factor_paths(layer, expert, proj)
                for path in (a, *bs):
                    yield root / "apc" / path


def inventory(root):
    remaining = set(expected_files(root))
    files = {}
    pending = [root]
    while pending:
        with os.scandir(pending.pop()) as children:
            for entry in children:
                path = Path(entry.path)
                local = entry.stat(follow_symlinks=False)
                if stat.S_ISLNK(local.st_mode) or (
                        getattr(local, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                    raise ValueError(f"Material paths must be local to this generation: {path}")
                if stat.S_ISDIR(local.st_mode):
                    pending.append(path)
                    continue
                if not stat.S_ISREG(local.st_mode):
                    raise ValueError(f"Unexpected material file type: {path}")
                if path == root / RECEIPT:
                    continue
                if path not in remaining:
                    raise ValueError(f"Unexpected material file: {path}")
                remaining.remove(path)
                if local.st_size < 1:
                    raise ValueError(f"Empty material file: {path}")
                files[path.relative_to(root).as_posix()] = {"bytes": local.st_size, "sha256": digest(path)}
    if remaining:
        raise ValueError(f"Material file set mismatch ({len(remaining)} missing)")
    return dict(sorted(files.items()))


def verify(root):
    path = root / RECEIPT
    if path.is_symlink():
        raise ValueError("Replay receipt must be local to this generation")
    receipt = json.loads(path.read_bytes())
    if (any(receipt.get(key) is not value for key, value in MARKERS.items())
            or receipt.get("adapter_sha256") != ADAPTER_HASH
            or receipt.get("layers") != LAYERS or receipt.get("experts_per_layer") != EXPERTS):
        raise ValueError("Unexpected replay receipt")
    if receipt["files"] != inventory(root):
        raise ValueError("Prepared material file size or SHA-256 mismatch")
    if receipt["stored_bytes"] != sum(item["bytes"] for item in receipt["files"].values()):
        raise ValueError("Prepared material total size mismatch")
    check_generic(root)
    return receipt


def generate(model, adapter, root, input_seconds, factor_pins):
    stages = {"model_check_and_lora_export": input_seconds}
    with TemporaryDirectory(prefix="moeclipse-dealer-", dir="/tmp") as tmp:
        work = Path(tmp)
        before = time.monotonic()
        build_dealers(work)
        stages["dealer_build"] = time.monotonic() - before

        before = time.monotonic()
        generic = work / "prepare_generic"
        for name, counts in BANKS.items():
            subprocess.run([generic, "semi2k", bank_dir(root, name), *map(str, counts)], check=True)
        subprocess.run([generic, "p2", root / "p2"], check=True)
        stages["semi2k_and_p2"] = time.monotonic() - before
        print(f"Semi2k and P2 pools ready in {stages['semi2k_and_p2']:.3f} s", flush=True)

        before = time.monotonic()
        subprocess.run(["unshare", "--user", "--map-root-user", "--net", "--", sys.executable,
                        "-B", __file__, "snapshot", root, work], check=True)
        stages["kkot"] = time.monotonic() - before
        print(f"SCI/KKOT snapshots ready in {stages['kkot']:.3f} s", flush=True)

        before = time.monotonic()
        linear_layers = prepare_linear(root, work, model, factor_pins)
        stages["linear"] = time.monotonic() - before

    json_file(root / "resources.json", {
        "model": model.as_posix(), "lora": adapter.as_posix(),
        "materials": {"w0_manifests": {r: f"w0/{r}.json" for r in ROLES},
                      "apc_index": "apc/index.json", "semi2k": "semi2k", "p2": "p2", "kkot": "kkot"},
        "path_mappings": [],
    })
    return {
        **MARKERS, "layers": LAYERS, "experts_per_layer": EXPERTS, "adapter_sha256": ADAPTER_HASH,
        "generation_id": os.urandom(16).hex(),
        "stage_seconds": stages, "linear_layer_seconds": linear_layers,
    }


def finish(root, receipt, factor_pins):
    before = time.monotonic()
    check_generic(root)
    files = inventory(root)
    for layer in range(LAYERS):
        for expert in range(EXPERTS):
            for projection in PROJECTIONS:
                a, bs = factor_paths(layer, expert, projection)
                for path, words in ((a, RANK * HIDDEN), *((b, RANK * TILE) for b in bs)):
                    key = path.as_posix()
                    if files[f"apc/{key}"] != {"bytes": words * 8, "sha256": factor_pins[key]}:
                        raise ValueError(f"LoRA factor changed during generation: {path}")
    stages = receipt["stage_seconds"]
    stages["integrity_check"] = time.monotonic() - before
    print(f"Verified {len(files):,} files in {stages['integrity_check']:.3f} s", flush=True)
    return {**receipt, "stored_bytes": sum(item["bytes"] for item in files.values()), "files": files}


if __name__ == "__main__":
    mode, *arguments = sys.argv[1:]
    if mode == "snapshot":
        save_snapshots(*map(Path, arguments))
    elif mode == "generate":
        model, adapter, root, pins, metadata, elapsed = arguments
        prepared = generate(*(Path(path).resolve(strict=True) for path in (model, adapter, root)),
                            float(elapsed), json.loads(Path(pins).read_bytes()))
        json_file(Path(metadata), prepared)
