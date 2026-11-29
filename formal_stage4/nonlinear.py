"""Run the frozen KKOT/Semi2k producers in a disposable isolated pilot."""

import contextlib
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
import uuid

from .common import (FIXTURE, FORMAL, PRIVACY, ROLES, ROOT, SYSTEM, canonical, deny_paths, digest,
                     experiment_scratch, isolate, load, other, sha, write_json)
from .linear import read_message, requirements, stop_role


ROLE_SOURCE = PRIVACY / "production/non_apc_role.py"
CONFIG = PRIVACY / "config/non_apc_production.json"
ADMISSION = PRIVACY / "production/non_apc_admission.json"


def replace_exact(source, before, after):
    if source.count(before) != 1:
        raise RuntimeError("FROZEN_NON_APC_ADAPTER_CHANGED")
    return source.replace(before, after, 1)


def role_adapter(origin):
    approved = load(ADMISSION)
    batch = PRIVACY / "production/non_apc_batch.py"
    identity = hashlib.sha256((sha(ROLE_SOURCE) + sha(batch)).encode()).hexdigest()
    if not approved["PASS"] or identity != approved["source_sha256"]:
        raise RuntimeError("FROZEN_NON_APC_PRODUCER_NOT_APPROVED")
    # The native protocol, bytecode, RNG, parsing and wire commands stay in the
    # approved producer. Only admission origin and the role-local sink differ.
    src = ROLE_SOURCE.read_text()
    anchor = "    # Failing to deny the peer's real sentinel aborts before native generation."
    src = replace_exact(src, anchor, """    output = Path(config['payload'])
    sink = output.open('xb')
""" + anchor)
    src = replace_exact(src, "    output = own/'material.raw'\n", "")
    src = replace_exact(src, "    with output.open('xb') as sink:", "    with sink:")
    if origin == FIXTURE:
        if src.count("origin='FORMAL_FRESH'") != 2:
            raise RuntimeError("FROZEN_NON_APC_ORIGIN_CHANGED")
        src = src.replace("origin='FORMAL_FRESH'", "origin='FRESH_COMPONENT_TEST'")
        src = replace_exact(src, "validation_scope='CORRELATION_AND_FRESHNESS'",
                            "validation_scope='CORRELATION_AND_FRESHNESS_TEST_ONLY'")
    elif origin != FORMAL:
        raise RuntimeError("UNKNOWN_NON_APC_ORIGIN")
    return src


def basis_for(primitive):
    config = load(CONFIG)
    basis = config["primitives"][primitive]
    for field in ("binary", "programs"):
        if field in basis:
            basis[field] = str(PRIVACY / basis[field])
    approved = load(ADMISSION)["primitives"][primitive]
    if (basis["binary_sha256"] != approved or sha(basis["binary"]) != basis["native_sha256"]
            or basis["record_bytes"] != requirements()[primitive]["record_bytes"]):
        raise RuntimeError("NON_APC_NATIVE_PIN_OR_WIDTH")
    if not primitive.startswith("KKOT"):
        library = Path(basis["binary"]).parent / "libSPDZ.so"
        if sha(library) != basis["library_sha256"]:
            raise RuntimeError("NON_APC_LIBRARY_PIN")
        for name, pin in basis["bytecode_sha256"].items():
            if sha(Path(basis["programs"]) / "Bytecode" / name) != pin:
                raise RuntimeError("NON_APC_TAPE_PIN")
    return basis


def run_role(config_path):
    text = role_adapter(load(config_path)["origin"])
    sys.argv = [str(ROLE_SOURCE), config_path]
    sys.path.insert(0, str(ROLE_SOURCE.parent))
    exec(compile(text, str(ROLE_SOURCE), "exec"), {"__file__": str(ROLE_SOURCE), "__name__": "__main__"})


def send(child, **data):
    child.stdin.write((canonical(data) + "\n").encode())


def coordinate(config_path):
    config = load(config_path)
    with contextlib.ExitStack() as stack:
        children = {}
        for role in ROLES:
            path = Path(config["configs"][role])
            log = stack.enter_context((path.parent / "worker.stderr").open("xb"))
            child = subprocess.Popen([sys.executable, "-B", "-m", "formal_stage4.nonlinear",
                                      "role", str(path)], cwd=ROOT, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=log, start_new_session=True, bufsize=0)
            stack.callback(stop_role, child)
            children[role] = child
        isolate(SYSTEM, [])
        deny_paths(config["sentinels"])
        for role, child in children.items():
            if read_message(child, "READY", ("role",))["role"] != role:
                raise RuntimeError("NON_APC_ROLE_MISMATCH")
        deny_paths(config["payloads"])
        stored = 0
        for port in config["ports"]:
            count = min(config["chunk_records"], config["count"] - stored)
            for child in children.values():
                send(child, op="GENERATE", count=count, port=port)
            stored += count
            for role, child in children.items():
                observed = read_message(child, "CHUNK_STORED", ("count", "role"), timeout=180)
                if observed["count"] != stored or observed["role"] != role:
                    raise RuntimeError("NON_APC_ROLE_COUNT_MISMATCH")
        if stored != config["count"]:
            raise RuntimeError("NON_APC_CHUNK_COUNT_MISMATCH")
        for child in children.values():
            send(child, op="SEAL")
        receipts = {role: read_message(child, "SEALED", ("receipt",))["receipt"]
                    for role, child in children.items()}
        if any(child.wait(timeout=15) for child in children.values()):
            raise RuntimeError("NON_APC_ROLE_SEAL_FAILED")
        return receipts


def unused_ports(count, stop=7900):
    selected = []
    for port in range(6100, stop, 17):
        with contextlib.ExitStack() as stack:
            try:
                for offset in range(3):
                    sock = stack.enter_context(socket.socket())
                    sock.bind(("127.0.0.1", port + offset))
            except OSError:
                continue
            selected.append(port)
            if len(selected) == count:
                return selected
    raise RuntimeError("NON_APC_LOOPBACK_PORTS_UNAVAILABLE")


def identity(primitive, origin):
    return basis_for(primitive), digest([role_adapter(origin), sha(Path(__file__))])


def produce(root, primitive, count, *, review=None, fixture_chunk=None, private_paths=None,
            experiment=False, aggregate=False, stock=None):
    config = load(CONFIG)
    if aggregate and (not experiment or review or fixture_chunk is not None):
        raise ValueError("Aggregate quotas are reserved for the request-local reproduction")
    maximum = config["max_pool_records"] * (2 if aggregate else 1)
    if type(count) is not int or not 1 <= count <= maximum:
        raise ValueError("Invalid frozen native pool quota")
    chunk_records = config["native_chunk_records"]
    if fixture_chunk is not None:
        if review or not 1 <= fixture_chunk <= chunk_records:
            raise ValueError("A reduced native chunk is available for disposable component tests only")
        chunk_records = fixture_chunk
    chunk_count = (count + chunk_records - 1) // chunk_records
    origin = FORMAL if review else FIXTURE
    basis, source_sha = identity(primitive, origin)
    root = Path(root).resolve(strict=True)
    if stock is not None and (not experiment or review is not None or Path(stock).resolve(strict=True) != root):
        raise ValueError("Invalid local reproduction stock")
    if stock is None and (not root.is_relative_to(ROOT) or root == ROOT) and (review or not experiment_scratch(root)):
        raise ValueError("Output must be inside the Stage 4 workspace")
    if experiment and (review or (stock is None and not experiment_scratch(root))):
        raise RuntimeError("REPRODUCTION_SCRATCH_REQUIRED")
    if review:
        review.require_scope(root, primitive, source_sha, basis["binary_sha256"])
    session, generation = uuid.uuid4().hex, uuid.uuid4().hex
    output = root / f"{origin}_{session}"
    output.mkdir()
    if private_paths is not None:
        private_paths.append(output)
    with tempfile.TemporaryDirectory(prefix="stage4_non_apc_", dir="/dev/shm") as tmp:
        directory = Path(tmp) / f"FORMAL_NON_APC_{session}"
        directory.mkdir()
        keys, role_paths, producers, identities = {}, {}, {}, {}
        for role in ROLES:
            (output / role).mkdir()
            own = directory / role
            own.mkdir()
            (own / "sentinel").touch()
            if review:
                identities[role], keys[role] = review.role_identity(role)
            else:
                identities[role] = f"stage4_component_{role}_{session}"
                keys[role] = own / "receipt.key"
                secret = secrets.token_bytes(32)
                keys[role].write_bytes(secret)
                producers[identities[role]] = (role, secret)
        for role in ROLES:
            own = directory / role
            config = dict(basis, role=role, own=str(own), payload=str(output / role / "material.raw"),
                          session=session, generation=generation, count=count,
                          record_bytes=basis["record_bytes"][role], producer_id=identities[role], origin=origin,
                          key_path=str(keys[role]), primitive=primitive, source_sha256=source_sha,
                          peer_sentinel=str(directory / other(role) / "sentinel"))
            path = own / "config.json"
            write_json(path, config)
            role_paths[role] = str(path)
        task = directory / "dispatcher.json"
        write_json(task, dict(count=count, ports=unused_ports(chunk_count, 8700 if aggregate else 7900),
                              chunk_records=chunk_records, configs=role_paths,
                              sentinels=[str(directory / role / "sentinel") for role in ROLES] +
                                        [str(keys[role]) for role in ROLES],
                              payloads=[str(output / role / "material.raw") for role in ROLES]))
        command = [sys.executable, "-B", "-m", "formal_stage4.nonlinear", "coordinate", str(task)]
        if experiment:
            command = ["unshare", "-Urn", sys.executable, "-B", "-m", "formal_stage4.nonlinear",
                       "experiment-coordinate", str(task)]
        receipt_json = subprocess.check_output(
            command,
            timeout=120 + 180 * chunk_count, cwd=ROOT, text=True)
        result = json.loads(receipt_json)
        receipts = result["receipts"] if experiment else result
        write_json(output / "receipts.json", receipts)
        return {"receipts": receipts, "fixture_producers": producers, "binary_sha256": basis["binary_sha256"],
                "source_sha256": source_sha, "primitive": primitive, "generation_id": generation,
                "count": count, "run": str(output), "origin": origin, "native_chunks": chunk_count,
                "loopback_bytes": result.get("loopback_bytes", 0) if experiment else 0}


if __name__ == "__main__":
    if sys.argv[1] == "role":
        run_role(sys.argv[2])
    elif sys.argv[1] == "coordinate":
        print(json.dumps(coordinate(sys.argv[2])))
    elif sys.argv[1] == "experiment-coordinate":
        from fresh_request.protocol import network_bytes
        subprocess.run(["ip", "link", "set", "lo", "up"], check=True)
        start = network_bytes()
        receipts = json.loads(subprocess.check_output(
            [sys.executable, "-B", "-m", "formal_stage4.nonlinear", "coordinate", sys.argv[2]], cwd=ROOT))
        print(json.dumps({"receipts": receipts, "loopback_bytes": network_bytes() - start}))
    else:
        raise SystemExit(2)
