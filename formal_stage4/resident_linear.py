"""Run the frozen BFV/JL workers across multiple role-local material tiles."""

import argparse
import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import resource
import secrets
import shutil
import subprocess
import sys
import time
import uuid

from .common import (COEFFICIENT_MODULI, FIXTURE, INPUT, OUTPUT, PRIMES, RANK, ROLES,
                     ROOT, SYSTEM, canonical, deny_paths, digest, isolate, load, sha, write_json)
from .linear import linear_scope, read_message, static_layers, stop_role
from .linear_role import Native, encode, enter_cuda_role, ints, masks, progress, ready
from privacy_exp.materials.admission import sign


class BinaryJL:
    """Use the benchmark's compact ciphertext framing within a single role."""

    def __new__(cls, command, own, env, enter):
        from gpu.framing import Role

        worker = Role.__new__(Role)
        worker.name, worker.binary_wire = command[0].name, True
        worker.log = (own / (worker.name + ".stderr")).open("xb")
        try:
            worker.process = subprocess.Popen(command, cwd=own, stdin=subprocess.PIPE,
                                              stdout=subprocess.PIPE, stderr=worker.log,
                                              env=env, preexec_fn=enter)
        except BaseException:
            worker.log.close()
            raise
        return worker


def emit(kind, **fields):
    print(canonical(dict(kind=kind, **fields)), flush=True)


def wait_file(path):
    end = time.monotonic() + 90
    while not path.is_file():
        if time.monotonic() >= end:
            raise TimeoutError(f"Resident lane timeout at {path.name}")
        time.sleep(0.0005)
    return path


def publish(path, data=b""):
    temporary = path.with_suffix(".pending")
    temporary.write_bytes(data)
    temporary.rename(path)


def role_tensor(sources, spec, count):
    source = sources[spec["path"]]
    source.seek(0)
    raw = source.read()
    if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
        raise RuntimeError("ROLE_TENSOR_HASH_MISMATCH")
    offset = 8 * spec.get("offset_words", 0)
    part = memoryview(raw)[offset:offset + count * 8]
    if len(part) != count * 8 or (not spec.get("slice") and len(raw) != len(part)):
        raise RuntimeError("ROLE_TENSOR_SIZE_MISMATCH")
    values = array.array("q")
    values.frombytes(part)
    return values


def run_bfv(worker, role, tile, own, wire, seen, sources):
    columns = tile["columns"]
    precompute_seconds = 0.
    if role == "cloud":
        import math

        weight = role_tensor(sources, tile["tensors"]["W"], INPUT * columns)
        if math.prod(PRIMES) <= 2 * ((1 << 128) - 1) * (
                max(sum(map(abs, weight[i:i+INPUT])) for i in range(0, len(weight), INPUT)) + 1):
            raise RuntimeError("BFV_CRT_RANGE")
        weight.extend([0] * (INPUT * (OUTPUT - columns)))
        with (own / "weight").open("wb") as output:
            weight.tofile(output)
        worker.send("PRECOMPUTE")
        progress(worker, "W0_CHANNEL_PROGRESS", range(1, len(PRIMES) + 1))
        precompute_seconds = float(worker.read("W0_PRECOMPUTED")[0])
    rows, wire_bytes, minimum = [], 0, None
    for packet, start in enumerate(range(0, tile["count"], 4)):
        live = min(4, tile["count"] - start)
        outgoing = wire / f"bfv-{tile['index']}-{packet}-in"
        incoming = wire / f"bfv-{tile['index']}-{packet}-out"
        if role == "edge":
            worker.send("CALL")
            wire_bytes += int(worker.read("INPUT_READY")[3])
            re = masks(worker, "AUDIT_RE", INPUT, 4, seen)
            publish(outgoing)
            wait_file(incoming).unlink()
            worker.send("DECRYPT")
            for i in range(len(PRIMES)):
                worker.read(f"CHANNEL_{i}", OUTPUT * 4)
            worker.read("CRT_Z", OUTPUT * 4)
            values = ints(worker, "EDGE_SHARE", OUTPUT * 4)
            noise = int(worker.read("EDGE_DONE")[4])
            if noise <= 0:
                raise RuntimeError("BFV_NOISE_EXHAUSTED")
            minimum = noise if minimum is None else min(minimum, noise)
            rows.extend(re[row] + encode(values[row*OUTPUT:row*OUTPUT + columns]) for row in range(live))
        else:
            wait_file(outgoing).unlink()
            worker.send("EVAL")
            progress(worker, "CHANNEL_PROGRESS", range(1, len(PRIMES) + 1))
            pc = masks(worker, "AUDIT_PC", OUTPUT, 4, seen)
            wire_bytes += int(worker.read("CLOUD_DONE")[4])
            rows.extend(row[:columns*16] for row in pc[:live])
            publish(incoming)
    return rows, wire_bytes, minimum, precompute_seconds


def run_jl(worker, role, tile, wire, seen, sources):
    from gpu.framing import jl_evaluated_output

    if role == "edge":
        left = role_tensor(sources, tile["tensors"]["A"], RANK * INPUT)
        right = role_tensor(sources, tile["tensors"]["B"], OUTPUT * RANK)
        worker.send("LOAD_PRIVATE " + " ".join(map(str, (*left, *right))))
        if ints(worker, "PRIVATE_LOADED", 2) != [RANK * INPUT, OUTPUT * RANK]:
            raise RuntimeError("JL_PRIVATE_TENSOR_DIMENSIONS")
    rows, transferred = [], 0
    for row in range(tile["count"]):
        outgoing = wire / f"jl-{tile['index']}-{row}-in"
        incoming = wire / f"jl-{tile['index']}-{row}-out"
        if role == "cloud":
            worker.send("ENCRYPT_BINARY")
            encrypted = worker.read_ciphertexts("INPUT_CIPHERTEXTS_BINARY", INPUT)
            rc, = masks(worker, "AUDIT_RC", INPUT, 1, seen)
            worker.read("ENCRYPT_SECONDS")
            publish(outgoing, encrypted)
            response = wait_file(incoming).read_bytes()
            incoming.unlink()
            if len(response) != OUTPUT * 384:
                raise RuntimeError("JL_OUTPUT_FRAME")
            worker.send_ciphertexts("DECRYPT_BINARY", response)
            rows.append((rc, encode(ints(worker, "CLOUD_SHARE", OUTPUT))))
            worker.read("DECRYPT_SECONDS")
            transferred += len(encrypted)
        else:
            request = wait_file(outgoing).read_bytes()
            outgoing.unlink()
            if len(request) != INPUT * 384:
                raise RuntimeError("JL_INPUT_FRAME")
            worker.send_ciphertexts("EVAL_BINARY", request)
            encrypted, te, _ = jl_evaluated_output(worker, True)
            mask = encode(te)
            fingerprint = hashlib.sha256(mask).digest()
            if fingerprint in seen:
                raise RuntimeError("JL_REPEATED_MASK")
            seen.add(fingerprint)
            rows.append(mask)
            publish(incoming, encrypted)
            transferred += len(encrypted)
    return rows, transferred


def run_role(config):
    from gpu.framing import jl_evaluated_output  # Load dependencies before filesystem restriction.

    own, wire = map(Path, (config["own"], config["wire"]))
    role = config["role"]
    secret = bytes.fromhex(config["key"])
    env = {"PATH": "/usr/bin:/bin", "LD_LIBRARY_PATH": f"{own}:/usr/lib/wsl/lib",
           "OMP_NUM_THREADS": "2" if role == "edge" else "1", "OMP_DYNAMIC": "FALSE",
           "OMP_WAIT_POLICY": "PASSIVE", "MOECLIPSE_BFV_BATCHED_ROTATIONS": "1"}
    if role == "cloud":
        env.update(MOECLIPSE_BFV_WEIGHT=str(own / "weight"), MOECLIPSE_GPU_GROUP_BATCH="64",
                   MOECLIPSE_GPU_DIRECT_DIAGONALS="1", MOECLIPSE_GPU_RESIDENT_DIAGONALS="1",
                   MOECLIPSE_BFV_DIAGONAL_BATCH="1024")
    else:
        env["MOECLIPSE_JL_GPU_EVAL"] = "1"
    peer = config["peer"]
    with ExitStack() as stack:
        if role == "cloud":
            wait_file(wire / "bfv-key-ready")
        bfv = stack.enter_context(Native(own / "bfv", [f"--{role}", str(wire), ",".join(map(str, PRIMES))],
                                         own, env, enter=lambda: enter_cuda_role(own, wire, peer)))
        info = ready(bfv, role)
        if role == "edge":
            if tuple(ints(bfv, "COEFF_MODULUS", 5)) != COEFFICIENT_MODULI:
                raise RuntimeError("BFV_COEFFICIENT_MODULI_MISMATCH")
            publish(wire / "bfv-key-ready")
        jl = stack.enter_context(BinaryJL([own / "jl", f"--{role}"], own, env,
                                         lambda: enter_cuda_role(own, wire, peer)))
        status = jl.read("READY")
        if status[0] != role.upper() or "BIN384" not in status:
            raise RuntimeError("JL_ROLE_OR_FRAME")
        if role == "cloud":
            key = status[2:4]
            if len(key) != 2 or int(key[0]).bit_length() != 3072 or not 0 < int(key[1]) < int(key[0]):
                raise RuntimeError("JL_PUBLIC_KEY_DIMENSION")
            publish(wire / "jl-key", " ".join(key).encode("ascii"))
        else:
            key = wait_file(wire / "jl-key").read_text(encoding="ascii").split()
            jl.send("SET_PUBLIC " + " ".join(key))
            jl.read("PUBLIC_READY", 0)
        public_hash = {path.name: sha(path) for path in wire.glob("channel_*.?k")}
        if len(public_hash) != 2 * len(PRIMES):
            raise RuntimeError("BFV_PUBLIC_KEY_COUNT")
        public_hash["jl"] = digest(key)
        # DrvFS paths cannot reliably be opened through the Landlock allowlist.
        # Retain exactly this role's read-only tensor descriptors before restricting it.
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        required = len(config["sources"]) + 128
        if soft < required:
            resource.setrlimit(resource.RLIMIT_NOFILE, (required, hard))
        sources = {path: stack.enter_context(os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb"))
                   for path in config["sources"]}
        isolate(SYSTEM, [own, wire])
        deny_paths(peer)
        seen_bfv, seen_jl = set(), set()
        accelerator = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        emit("READY", setup_bytes=sum(map(int, info[6:8])) if role == "edge" else 0,
             public_key_sha256=digest(public_hash), bfv_pid=bfv.p.pid, jl_pid=jl.process.pid)
        for tile in config["tiles"]:
            pending = None
            if tile["primitive"].startswith("APC:"):
                pending = accelerator.submit(run_jl, jl, role, tile, wire, seen_jl, sources)
            rows, bfv_bytes, noise, precompute_seconds = run_bfv(bfv, role, tile, own, wire, seen_bfv, sources)
            jl_bytes = 0
            if pending:
                extra, jl_bytes = pending.result()
                if role == "cloud":
                    rows = [rc + pc + tc for pc, (rc, tc) in zip(rows, extra, strict=True)]
                else:
                    rows = [rp + te for rp, te in zip(rows, extra, strict=True)]
            count = tile["count"]
            if len(rows) != count or any(len(row) != tile["record_bytes"] for row in rows):
                raise RuntimeError("ROLE_TUPLE_DIMENSIONS")
            target = own / (tile["id"] + ".raw")
            payload = b"".join(rows)
            with target.open("xb") as out:
                out.write(payload)
                out.flush()
                os.fsync(out.fileno())
            file_hash = hashlib.sha256(payload).hexdigest()
            body = dict(version=1, generation_id=tile["id"], fresh_session_id=tile["id"],
                        primitive=tile["primitive"], count=count, role=role, producer_id=config["producer_id"],
                        compatibility_sha256=tile["compatibility_sha256"], binary_sha256=config["binary_sha256"],
                        source_sha256=config["source_sha256"], origin=FIXTURE,
                        validation_scope="CORRELATION_AND_FRESHNESS_TEST_ONLY", state="SEALED_UNALLOCATED",
                        consumed_records=0, source=dict(path=tile["destination"], count=count,
                                                        record_bytes=tile["record_bytes"], header_bytes=0),
                        payload_sha256=file_hash, file_sha256=file_hash,
                        lineage=[dict(root_id=digest([config["producer_id"], public_hash]),
                                      start=tile["index"] * 5, end=tile["index"] * 5 + count)])
            emit("TILE", receipt={"body": body, "mac": sign(body, secret)}, bfv_bytes=bfv_bytes,
                 jl_bytes=jl_bytes, minimum_noise_bits=noise, precompute_seconds=precompute_seconds)
        jl.finish()
        emit("DONE")


def all_tiles(layers):
    catalog = static_layers()
    return [(layer, kind, name) for layer in layers for kind in ("W0", "APC")
            for name in catalog[str(layer)][kind]]


def produce_lane(work, stock, lane, assignments, pins, accept):
    started = time.monotonic()
    artifacts, binary_sha, baseline = pins("gpu-stage5")
    source_sha = digest([baseline, sha(Path(__file__))])
    root = work / f"lane-{lane}"
    wire = root / "wire"
    wire.mkdir(parents=True)
    scopes = [(uuid.uuid4().hex, count, *linear_scope(layer, kind, tile))
              for layer, kind, tile, count in assignments]
    if any(not 1 <= count <= 5 for _, count, *_ in scopes):
        raise ValueError("Invalid resident tile deficit")
    children, own_paths, producers = {}, {}, {}
    precompute_seconds = 0.
    with ExitStack() as stack:
        for role in ROLES:
            own = own_paths[role] = root / role
            own.mkdir()
            (own / "sentinel").touch()
        for role in ROLES:
            own = own_paths[role]
            files = {"bfv": f"bfv_{role}_stage4", "jl": f"jl_stage4_{role}", "libcudart.so.12": "libcudart.so.12"}
            if role == "cloud":
                files["libtroy.so"] = "troy/src/libtroy.so"
            for name, key in files.items():
                installed = own / name
                shutil.copyfile(artifacts[key]["path"], installed)
                installed.chmod(0o700)
                if sha(installed) != artifacts[key]["sha256"]:
                    raise RuntimeError("Resident worker differs from frozen manifest")
            owner = {"W"} if role == "cloud" else {"A", "B"}
            tiles = []
            for index, (ident, count, primitive, columns, req, tensors) in enumerate(scopes):
                tiles.append(dict(index=index, id=ident, primitive=primitive, columns=columns,
                                  count=count,
                                  tensors={key: value for key, value in tensors.items() if key in owner},
                                  compatibility_sha256=req["compatibility_sha256"], record_bytes=req["record_bytes"][role],
                                  destination=str(stock / f"{FIXTURE}_{ident}" / role / "material.raw")))
            who = f"resident-{uuid.uuid4().hex}"
            secret = secrets.token_bytes(32)
            producers[who] = (role, secret)
            config = own / "config.json"
            write_json(config, dict(role=role, own=str(own), wire=str(wire), tiles=tiles,
                                    sources=sorted({tensor["path"] for tile in tiles for tensor in tile["tensors"].values()}),
                                    peer=[str(other / "sentinel") for r, other in own_paths.items() if r != role],
                                    producer_id=who, key=secret.hex(), binary_sha256=binary_sha, source_sha256=source_sha))
            err = stack.enter_context((own / "role.stderr").open("xb"))
            child = subprocess.Popen([sys.executable, "-B", "-m", "formal_stage4.resident_linear", str(config)],
                                     cwd=ROOT, stdout=subprocess.PIPE, stdin=subprocess.PIPE,
                                     stderr=err, bufsize=0, start_new_session=True)
            children[role] = child
            stack.callback(stop_role, child)
        init = [read_message(children[r], "READY", ("setup_bytes", "public_key_sha256", "bfv_pid", "jl_pid"))
                for r in ROLES]
        if init[0]["public_key_sha256"] != init[1]["public_key_sha256"]:
            raise RuntimeError("Resident roles disagree on public keys")
        ready_seconds = time.monotonic() - started
        workers = {role: {key: row[key] for key in ("bfv_pid", "jl_pid")}
                   for role, row in zip(ROLES, init, strict=True)}
        print(f"GPU lane {lane + 1}/4 ready | {len(scopes)} tiles | BFV/JL worker PIDs {workers}", flush=True)
        counters = dict(bfv_setup_bytes=sum(message["setup_bytes"] for message in init), bfv_packet_bytes=0, jl_wire_bytes=0)
        for ident, count, primitive, *_ in scopes:
            fields = ("receipt", "bfv_bytes", "jl_bytes", "minimum_noise_bits", "precompute_seconds")
            pair = {role: read_message(children[role], "TILE", fields)
                    for role in ROLES}
            precompute_seconds += pair["cloud"]["precompute_seconds"]
            output = stock / f"{FIXTURE}_{ident}"
            for role in ROLES:
                out = output / role
                out.mkdir(parents=True)
                (own_paths[role] / f"{ident}.raw").rename(out / "material.raw")
                counters["bfv_packet_bytes"] += pair[role]["bfv_bytes"]
                counters["jl_wire_bytes"] += pair[role]["jl_bytes"]
            accept(dict(origin=FIXTURE, run=str(output), primitive=primitive, generation_id=ident,
                        receipts={role: pair[role]["receipt"] for role in ROLES}, fixture_producers=producers,
                        binary_sha256=binary_sha, source_sha256=source_sha, count=count))
        for child in children.values():
            read_message(child, "DONE")
            if child.wait(timeout=15):
                raise RuntimeError("Resident role exited unsuccessfully")
    counters["jl_setup_bytes"] = (wire / "jl-key").stat().st_size
    return dict(lane=lane + 1, tiles=len(scopes), worker_pids=workers, setups_per_worker=1,
                ready_seconds=ready_seconds, seconds=time.monotonic() - started, wire=counters,
                native_bfv_precompute_seconds=precompute_seconds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    try:
        run_role(load(parser.parse_args().config))
    except Exception as error:
        emit("FAILED", code=type(error).__name__)
        raise
