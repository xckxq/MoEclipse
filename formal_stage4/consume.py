"""Deliver claimed ranges in separate role processes and verify native ACKs."""

import contextlib
import json
import os
from pathlib import Path
import secrets
import select
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import uuid

from .common import (APC_CONSUMER, FIXTURE, INPUT, MASK, OUTPUT, RANK, ROLES, ROOT, SYSTEM,
                     W0_CONSUMER, deny_paths, isolate, load, other, path_identity, sha, write_json)
from .linear import linear_scope, stop_role
from privacy_exp.materials.user_masks import UserMaskBook
from privacy_exp.runtime.full16_binding import Full16Binding, NativeIdentity
from privacy_exp.runtime.input_sharing import LocalInputSharing
from privacy_exp.runtime.native_consumers import words, write_words
from privacy_exp.runtime.native_isolation import stage
from privacy_exp.runtime.semi2k import available_port


def pilot_user_inputs(work, request, rows):
    """Run the reviewed fresh_input executable with an isolated User mask grant."""
    count = rows * INPUT
    root = work / "input"
    user = root / "user"
    user.mkdir(parents=True)
    mask = user / "material.raw"
    subprocess.run([sys.executable, "-B", "-m", "formal_stage4.consume", "mask", str(mask), str(count)],
                   cwd=ROOT, check=True, timeout=20)
    clear = user / "clear.bin"
    write_words(clear, [(i % 17 - 8 + row) * (1 << 18) for row in range(rows) for i in range(INPUT)])
    with contextlib.closing(UserMaskBook(work / "user.sqlite", fixture_mode=True)) as book:
        # This explicit fixture API never credits the User mask to formal stock.
        pool = book.register_test(mask, uuid.uuid4().hex)
        inputs, result = dispatch_user_input(book, pool, request, count, clear, root)
    return inputs, clear, result


def dispatch_user_input(book, pool, request, count, clear, root):
    user = root / "user"
    if clear.resolve(strict=True).parent != user.resolve(strict=True) or clear.stat().st_size != count * 16:
        raise RuntimeError("USER_INPUT_SCOPE_OR_DIMENSION")
    for role in ROLES:
        (root / role).mkdir(exist_ok=False)
    inputs = {role: root / role / "input.bin" for role in ROLES}
    claim = book.claim(pool, request, count)
    grant = user / "mask.grant"
    book.export(claim["id"], grant)
    common = dict(request_id=request, layer=-1, operation_id="initial_input_sharing",
                  generation_id=claim["generation"], start=claim["start"], end=claim["end"],
                  consumed_records=count)
    split_config = dict(root=str(root), clear=str(clear), grant=str(grant), paths=list(map(str, inputs.values())),
                        expected=dict(common, material_id=pool, claim_id=claim["id"]))
    receipts = {"user": input_action("input-split", split_config)}
    delivery = uuid.uuid4().hex
    for role in ROLES:
        receipts[role] = input_action("input-accept",
            dict(role=role, path=str(inputs[role]), delivery=delivery, expected=common))
    book.commit(claim["id"], receipts)
    grant.unlink()
    return inputs, {"words": count, "native_user_and_role_acks": len(receipts), "claim_id": claim["id"]}


def input_action(command, config):
    return json.loads(subprocess.check_output(
        [sys.executable, "-B", "-m", "formal_stage4.consume", command, json.dumps(config)],
        cwd=ROOT, timeout=30, text=True))


def native_input_split(config):
    root = Path(config["root"])
    user = root / "user"
    return LocalInputSharing(None).native(
        "split", "user", user / "native", config["expected"], [config["clear"], config["grant"], *config["paths"]],
        isolation_root=user, output_roots=[root / role for role in ROLES])


def native_input_accept(config):
    role, source = config["role"], Path(config["path"])
    if role not in ROLES or source.parent.name != role:
        raise RuntimeError("ROLE_INPUT_ACCEPT_SCOPE")
    delivery = config["delivery"]
    expected = dict(config["expected"], material_id=f"{delivery}:{role}:{sha(source)}", claim_id=delivery)
    return LocalInputSharing(None).native("accept", role, source.parent / "native", expected,
                                         [source], isolation_root=source.parent)


def mask_role(path, count):
    with Path(path).open("xb") as out:
        isolate(SYSTEM, [])
        for offset in range(0, count, 4096):
            out.write(os.urandom(min(4096, count - offset) * 16))
        out.flush()
        os.fsync(out.fileno())


def copy_range(config):
    role, spec = config["role"], config["spec"]
    source_path, destination = Path(spec["path"]), Path(config["target"])
    start, end = config["start"], config["end"]
    if (source_path.parent.name != role or not 0 <= start < end <= spec["count"]
            or source_path.resolve(strict=True) != source_path):
        raise RuntimeError("INVALID_ROLE_RANGE")
    descriptor = os.open(source_path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "rb") as source, destination.open("xb") as output:
        isolate(SYSTEM, [])
        deny_paths((config["peer"],))
        if spec["identity"] != path_identity(os.fstat(source.fileno())):
            raise RuntimeError("ROLE_FILE_IDENTITY_CHANGED")
        width = spec["record_bytes"]
        source.seek(spec["header_bytes"] + start * width)
        remaining = (end - start) * width
        while remaining:
            size = min(remaining, 65536)
            block = source.read(size)
            if len(block) != size or spec["identity"] != path_identity(os.fstat(source.fileno())):
                raise RuntimeError("ROLE_RANGE_CHANGED_DURING_READ")
            output.write(block)
            remaining -= size
        output.flush()
        os.fsync(output.fileno())
    return end - start


def deliver(operation, role, target):
    reader = operation.readers[role]
    ledger = operation.ledger
    claim = ledger.begin_delivery(operation.claim_id, operation.allocation_id, role, reader.nonce)
    if claim["start"] < reader.last_end:
        raise RuntimeError("ROLE_RANGE_ROLLBACK")
    reader.last_end = claim["end"]
    config = dict(role=role, spec=reader.spec, peer=operation.readers[other(role)].spec["path"],
                  start=claim["start"], end=claim["end"], target=str(target))
    count = int(subprocess.check_output(
        [sys.executable, "-B", "-m", "formal_stage4.consume", "copy", json.dumps(config)],
        cwd=ROOT, text=True, timeout=45))
    if count != claim["end"] - claim["start"]:
        raise RuntimeError("ROLE_RANGE_DELIVERY_COUNT")
    ledger.delivered(operation.claim_id, role, count)


def consume_role(config):
    own = Path(config["own"])
    rank = ROLES.index(config["role"])
    binary = Path(config["binary"])
    if sha(binary) != config["binary_sha256"]:
        raise RuntimeError("CONSUMER_BINARY_PIN_MISMATCH")
    catalog = own / "source.tsv"
    catalog.write_text(config["catalog"], encoding="ascii")
    executable, args = stage(config["role"], binary, [config["port"], catalog, 1], own)
    actual = [sha(path) for path in sorted((own / "models").iterdir())]
    if actual != config["tensor_sha256"]:
        raise RuntimeError("CONSUMER_ROLE_TENSOR_PIN")
    with Path(config["input"]).open("rb") as source:
        isolate(SYSTEM, [own])
        deny_paths((config["peer_sentinel"], config["peer_source"], config["peer_input"]))
        with (own / "input.bin").open("xb") as target:
            shutil.copyfileobj(source, target)
    os.chdir(own)
    os.execve(executable, [str(executable), str(rank), *args],
              {"PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1"})


def line(process):
    deadline = time.monotonic() + 60
    data = bytearray()
    while not data.endswith(b"\n"):
        if not select.select([process.stdout], [], [], max(0, deadline - time.monotonic()))[0]:
            raise TimeoutError("NATIVE_CONSUMER_TIMEOUT")
        char = process.stdout.read(1)
        if not char or len(data) >= 16384:
            raise RuntimeError("NATIVE_CONSUMER_METADATA_PROTOCOL")
        data.extend(char)
    return data.decode("ascii").strip()


def native_linear(ledger, material_id, kind, tile, rows, inputs, request, *, fixture_clear=None,
                  layer=0, catalog=None, bindings=None, stage_name=None, directory=None, rowmap=None):
    primitive, columns, req, tensors = linear_scope(layer, kind, tile)
    binary = W0_CONSUMER if kind == "W0" else APC_CONSUMER
    pin = req["details"]["consumer_sha256"]
    if sha(binary) != pin:
        raise RuntimeError("CONSUMER_REQUIREMENTS_PIN")
    scratch = (tempfile.TemporaryDirectory(prefix="stage4_consume_", dir="/dev/shm")
               if directory is None else contextlib.nullcontext(directory))
    with scratch as tmp:
        directory = Path(tmp)
        directory.mkdir(exist_ok=True)
        port = available_port((0,), start=30031, stop=31980)
        with contextlib.ExitStack() as stack:
            if bindings is None:
                bindings = stack.enter_context(contextlib.closing(Full16Binding(ledger, request)))
            operation_name = stage_name or "native_" + kind
            allocation = (ledger.allocate(material_id, request, rows) if catalog is None else
                          catalog.allocate(layer, operation_name, kind, rows, qualifier=primitive.split(":", 2)[2]))
            operation = bindings.bind(layer, operation_name, allocation, rows)
            children, calls = {}, {}
            for role in ROLES:
                own = directory / role
                own.mkdir()
                (own / "sentinel").touch()
            for role in ROLES:
                own = directory / role
                deliver(operation, role, own / "material.raw")
                w = tensors["W"]["path"] if role == "cloud" else "-"
                if kind == "W0":
                    catalog = f"{tile} {columns} {w}\n"
                    half = int(tile.rsplit("_", 1)[1])
                    call = f"W0 {tile} {rows} {half} {own / 'input.bin'} {own / 'output.bin'} {own}"
                else:
                    a, b = (tensors[name]["path"] if role == "edge" else "-" for name in ("A", "B"))
                    catalog = f"{tile} {w} {a} {b}\n"
                    expert, projection, half = tile.split(":")
                    rowpath = own / "rows.bin"
                    mapping = rowmap if rowmap is not None else [(i, 0, int(expert)) for i in range(rows)]
                    if len(mapping) != rows:
                        raise RuntimeError("NATIVE_APC_ROW_MAP_SIZE")
                    rowpath.write_bytes(b"".join(struct.pack("<QQQ", *row) for row in mapping))
                    call = (f"APC {expert} {projection} {half} {rows} {INPUT} {OUTPUT} {own / 'input.bin'} "
                            f"{own / 'output.bin'} {rowpath} {own}")
                config = dict(own=str(own), role=role, binary=str(binary), binary_sha256=pin, port=port,
                              input=str(inputs[role]), catalog=catalog, peer_sentinel=str(directory / other(role) / "sentinel"),
                              tensor_sha256=[tensors[name]["sha256"] for name in
                                             (("W",) if role == "cloud" else ("A", "B")) if name in tensors],
                              peer_source=operation.readers[other(role)].spec["path"],
                              peer_input=str(inputs[other(role)]))
                write_json(own / "config.json", config)
                log = stack.enter_context((own / "stderr").open("xb"))
                child = subprocess.Popen([sys.executable, "-B", "-m", "formal_stage4.consume", "native",
                                          str(own / "config.json")],
                                         cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                         start_new_session=True, bufsize=0)
                stack.callback(stop_role, child)
                children[role] = child
                calls[role] = call
            for role, child in children.items():
                try:
                    startup = line(child)
                except RuntimeError as error:
                    # The operation has not started, so these are startup diagnostics.
                    tail = (directory / role / "stderr").read_text(errors="replace").splitlines()
                    detail = tail[-1][:200] if tail else "no stderr"
                    raise RuntimeError(f"{kind} {role} startup: {detail}") from error
                if startup.split()[:2] != ["READY", str(child.pid)]:
                    raise RuntimeError("NATIVE_CONSUMER_READY")
                identity = NativeIdentity(child.pid, pin, secrets.token_bytes(32))
                operation.context_file(role, directory / role / "material.ack", identity)
            for role, child in children.items():
                child.stdin.write((calls[role] + "\n").encode())
            for child in children.values():
                event = json.loads(line(child))
                operation.accept_native_ack(event["material_ack"])
                child.stdin.write(b"FINISH\n")
                if child.wait(timeout=15):
                    raise RuntimeError("NATIVE_CONSUMER_SHUTDOWN")
            if not operation.committed:
                raise RuntimeError("NATIVE_CONSUMER_PAIRED_ACK_REQUIRED")
            # Outputs remain role-local files. The fixture check opens outputs in a separate process.
            checks = {"paired_native_ack": True, "claim_id": operation.claim_id,
                      "consumer_sha256": pin, "record_count": rows}
            for role in ROLES:
                if (directory / role / "output.bin").stat().st_size != rows * columns * 16:
                    raise RuntimeError("NATIVE_CONSUMER_OUTPUT_WIDTH")
            if fixture_clear is not None:
                if operation.info["origin"] != FIXTURE or not ledger.fixture_mode:
                    raise RuntimeError("FORMAL_OUTPUT_TEST_OPENING_FORBIDDEN")
                config = dict(kind=kind, rows=rows, columns=columns, tensors=tensors, clear=str(fixture_clear),
                              outputs=[str(directory / role / "output.bin") for role in ROLES])
                checks["exact_coordinates"] = int(subprocess.check_output(
                    [sys.executable, "-B", "-m", "formal_stage4.consume", "check-output", json.dumps(config)],
                    cwd=ROOT, text=True, timeout=45))
            return checks


def check_output(config):
    from .linear_role import stage_tensor

    columns, rows = config["columns"], config["rows"]
    tensors = config["tensors"]
    w = stage_tensor(tensors["W"], columns * INPUT)
    a = stage_tensor(tensors["A"], RANK * INPUT) if config["kind"] == "APC" else None
    b = stage_tensor(tensors["B"], OUTPUT * RANK) if a is not None else None
    clear = words(config["clear"])
    observed = [(x + y) & MASK for x, y in zip(*(words(path) for path in config["outputs"]), strict=True)]
    expected = []

    def dot(matrix, vector, n):
        width = len(vector)
        return [sum(value * factor for value, factor in zip(vector, matrix[i*width:(i+1)*width])) & MASK
                for i in range(n)]

    if len(clear) != rows * INPUT:
        raise RuntimeError("PUBLIC_TEST_INPUT_WIDTH")
    for start in range(0, len(clear), INPUT):
        clear_row = clear[start:start+INPUT]
        output = dot(w, clear_row, columns)
        if a is not None:
            update = dot(b, dot(a, clear_row, RANK), OUTPUT)
            output = [((base << 20) + delta) & MASK for base, delta in zip(output, update, strict=True)]
        expected.extend(output)
    if expected != observed:
        raise RuntimeError("NATIVE_LINEAR_PUBLIC_TEST_MISMATCH")
    return len(expected)


if __name__ == "__main__":
    operation = sys.argv[1]
    if operation == "mask":
        mask_role(sys.argv[2], int(sys.argv[3]))
    elif operation == "copy":
        print(copy_range(json.loads(sys.argv[2])))
    elif operation == "native":
        consume_role(load(sys.argv[2]))
    elif operation == "check-output":
        print(check_output(json.loads(sys.argv[2])))
    elif operation == "input-accept":
        print(json.dumps(native_input_accept(json.loads(sys.argv[2]))))
    elif operation == "input-split":
        print(json.dumps(native_input_split(json.loads(sys.argv[2]))))
    else:
        raise SystemExit(2)
