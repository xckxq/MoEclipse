"""Bind a real fresh_p2_packet call to role-local, one-use grants."""

import contextlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile

from .common import FIXTURE, INPUT, PRIVACY, ROLES, ROOT, SYSTEM, deny_paths, isolate
from .consume import deliver
from privacy_exp.materials.codec import write_u8
from privacy_exp.runtime.full16_binding import Full16Binding, NativeIdentity
from privacy_exp.runtime.native_consumers import BlockSlices, NativeSession
from privacy_exp.runtime.semi2k import available_port


class PacketSession(NativeSession):
    def __init__(self, bindings, directory, trace, layer=0):
        self.bindings = bindings
        self.layer = layer
        port = available_port((0, 1, 2, 3, 50, 51, 52, 53, 100, 101, 102, 103))
        super().__init__(PRIVACY / "build/fresh_p2/fresh_p2_packet", lambda _role: [port], directory, trace)


def demand(operation, count):
    if operation not in ("PWL", "TRUNC") or type(count) is not int or not 32 <= count <= 8192 or count % 32:
        raise ValueError("Invalid native P2 packet shape")
    if operation == "PWL":
        return dict(KKOT8=328 * count, KKOT16=725 * count // 2, daBits=13 * count, PWL_triples=2 * count)
    return dict(KKOT8=29 * count, KKOT16=33 * count, daBits=2 * count)


def prepare_role(config):
    own = Path(config["own"])
    grant = own / "grant"
    source = Path(config["input"])
    if own.name != config["role"] or source.parent.name != config["role"]:
        raise RuntimeError("NATIVE_P2_INPUT_ROLE")
    with source.open("rb") as share:
        isolate(SYSTEM, [own])
        deny_paths((config["peer"], config["peer_input"]))
        with (own / "input.bin").open("xb") as packed:
            if config["flat"]:
                expected = config["rows"] * config["columns"] * config["operands"] * 16
                block = share.read(expected + 1)
                if len(block) != expected:
                    raise RuntimeError("NATIVE_P2_FLAT_ROLE_INPUT_SIZE")
                packed.write(block)
            else:
                for half in range(config["operands"]):
                    for row in range(config["rows"]):
                        share.seek((row * INPUT + half * config["columns"]) * 16)
                        block = share.read(config["columns"] * 16)
                        if len(block) != config["columns"] * 16:
                            raise RuntimeError("NATIVE_P2_SHORT_ROLE_INPUT")
                        packed.write(block)
    for kind, meta in config["materials"].items():
        incoming = grant / f"{kind}.records"
        if kind.startswith("KKOT"):
            arity = int(kind[4:])
            width = arity if config["role"] == "cloud" else 2
            count, remainder = divmod(meta["count"], 4)
            if remainder:
                raise RuntimeError("NATIVE_P2_FOUR_LANE_LAYOUT")
            with incoming.open("rb") as source:
                slices = BlockSlices(iter(lambda: source.read(65536), b""))
                for index in range(4):
                    lane = grant / f"lane{index}"
                    lane.mkdir(exist_ok=True)
                    write_u8(lane / f"N{arity}.bin", role=config["role"], arity=arity, count=count,
                             generation_id=meta["generation_id"], origin=meta["origin"],
                             blocks=slices.take(count * width))
                slices.finish()
        elif kind == "daBits":
            arithmetic = grant / "arith.part"
            with incoming.open("rb") as source, (grant / "dabits.raw").open("xb") as out, arithmetic.open("xb") as rest:
                for block in iter(lambda: source.read(17 * 2048), b""):
                    if len(block) % 17 or any(bit not in (0, 1) for bit in block[::17]):
                        raise RuntimeError("NATIVE_P2_DABIT_LAYOUT")
                    out.write(block[::17])
                    rest.write(b"".join(block[i+1:i+17] for i in range(0, len(block), 17)))
            with (grant / "dabits.raw").open("ab") as out, arithmetic.open("rb") as rest:
                for block in iter(lambda: rest.read(65536), b""):
                    out.write(block)
            arithmetic.unlink()
        else:
            incoming.rename(grant / "triples.raw")
            continue
        incoming.unlink()


def consume_packet(ledger, material_ids, inputs, request, *, operation, rows=5, columns=32, shift=20,
                   layer=0, stage=None, catalog=None, binding=None, directory=None):
    flat = catalog is not None
    if ((not flat and (rows != 5 or not 1 <= columns <= INPUT // 2)) or
            shift not in (20, 40) or (operation == "PWL" and shift != 20)):
        raise ValueError("Invalid five-row P2 component call")
    count = rows * columns
    needed = demand(operation, count)
    scratch = (tempfile.TemporaryDirectory(prefix="stage4_p2_", dir="/dev/shm")
               if directory is None else contextlib.nullcontext(directory))
    with scratch as tmp, contextlib.ExitStack() as stack:
        root = Path(tmp)
        root.mkdir(exist_ok=True)
        if binding is None:
            binding = stack.enter_context(contextlib.closing(Full16Binding(ledger, request)))
        binding.formal_role_isolation = True
        ops = {}
        for primitive, n in needed.items():
            if flat:
                allocation = catalog.allocate(layer, stage, primitive, n)
            else:
                material_id = material_ids[primitive]
                row = ledger.db.execute("SELECT primitive,generation_id FROM materials WHERE id=?", (material_id,)).fetchone()
                if row is None or row["primitive"] != primitive:
                    raise RuntimeError("NATIVE_P2_PRIMITIVE_SCOPE")
                ledger.admission.require(material_id, primitive, row["generation_id"])
                allocation = ledger.allocate(material_id, request, n)
            ops[primitive] = binding.bind(layer, f"{stage or 'p2_' + operation}_{primitive}", allocation, n,
                                         kkot=primitive.startswith("KKOT"))
        session = stack.enter_context(contextlib.closing(PacketSession(binding, root / "native", root / "trace.jsonl", layer)))
        calls = {}
        for rank, role in enumerate(ROLES):
            own = session.root / role
            grant = own / "grant"
            grant.mkdir()
            materials = {}
            for kind, op in ops.items():
                ack = "triples" if kind == "PWL_triples" else kind
                op.context_file(role, grant / f"{ack}.ack",
                                NativeIdentity(session.processes[rank].pid, session.digest, secrets.token_bytes(32)))
                deliver(op, role, grant / f"{kind}.records")
                materials[kind] = dict(count=needed[kind], generation_id=op.info["generation_id"], origin=op.info["origin"])
            config = dict(role=role, own=str(own), input=str(inputs[role]), materials=materials,
                          peer=str(session.root / ROLES[1-rank] / "isolation.sentinel"),
                          peer_input=str(inputs[ROLES[1-rank]]), flat=flat,
                          operands=2 if operation == "PWL" else 1, rows=rows, columns=columns)
            subprocess.run([sys.executable, "-B", "-m", "formal_stage4.p2", json.dumps(config)],
                           cwd=ROOT, check=True, timeout=45)
            calls[role] = f"{operation} {count} {shift} {own / 'input.bin'} {own / 'output.bin'} {grant}"
        claims = {op.claim_id: op for op in ops.values()}
        for event in session.send(calls):
            for receipt in event["material_acks"]:
                claims[receipt["claim_id"]].accept_native_ack(receipt)
        if not all(op.committed for op in ops.values()):
            raise RuntimeError("NATIVE_P2_PAIRED_ACK_REQUIRED")
        if any((session.root / role / "output.bin").stat().st_size != count * 16 for role in ROLES):
            raise RuntimeError("NATIVE_P2_OUTPUT_WIDTH")
        return dict(operation=operation, tokens=rows, output_coordinates=count, material_records=needed,
                    native_consumer_sha256=session.digest, paired_native_acks=True)


if __name__ == "__main__":
    prepare_role(json.loads(sys.argv[1]))
