"""Connect the five-token finite VM and fresh native kernels using role-local shares."""

import json
from contextlib import ExitStack
from pathlib import Path
import shutil
import struct
import subprocess
import sys

from .common import INPUT, OUTPUT, ROLES, ROOT, SYSTEM, deny_paths, isolate, other
from .consume import native_linear
from .front import F, TOKENS
from .linear import linear_scope
from .p2 import consume_packet


def assemble_role(config):
    """Open one role's inputs, then assemble shares with peer access denied."""
    with ExitStack() as stack:
        streams = []
        for path in config["sources"]:
            path = Path(path)
            owner = path.parent.parent if path.parent.name == "Player-Data" else path.parent
            if owner.name != config["role"] or path.resolve(strict=True) != path:
                raise RuntimeError("ROLE_SHARE_SOURCE_SCOPE")
            streams.append(stack.enter_context(path.open("rb")))
        target = Path(config["target"])
        if target.parent.name != config["role"]:
            raise RuntimeError("ROLE_SHARE_TARGET_SCOPE")
        sink = stack.enter_context(target.open("xb"))
        isolate(SYSTEM, [])
        deny_paths(config["peer_sources"])
        payloads = [stream.read() for stream in streams]
        width = INPUT * 8
        for i in config["decode"]:
            raw = payloads[i]
            if not raw or len(raw) % (2 * width * TOKENS):
                raise RuntimeError("FINITE_VM_SPLIT_LIMB_LAYOUT")
            interleaved = bytearray(len(raw))
            for start in range(0, len(raw), 2 * width):
                for j in range(0, width, 8):
                    target_offset = start + 2 * j
                    interleaved[target_offset:target_offset+8] = raw[start+j:start+j+8]
                    interleaved[target_offset+8:target_offset+16] = raw[start+width+j:start+width+j+8]
            payloads[i] = interleaved
        for index, start, count in config["slices"]:
            if index is None:
                sink.write(bytes(count * 16))
                continue
            view = payloads[index][start * 16:(start + count) * 16]
            if len(view) != count * 16:
                raise RuntimeError("ROLE_SHARE_SLICE_SHORT")
            sink.write(view)


def assemble(directory, sources, slices, *, decode=()):
    directory.mkdir(exist_ok=False)
    paths = {}
    for role in ROLES:
        own = directory / role
        own.mkdir()
        paths[role] = own / "share.bin"
        config = dict(role=role, target=str(paths[role]), decode=list(decode), slices=slices,
                      sources=[str(pair[role]) for pair in sources],
                      peer_sources=[str(pair[other(role)]) for pair in sources])
        subprocess.run([sys.executable, "-B", "-m", "formal_stage4.layer"],
                       cwd=ROOT, input=json.dumps(config), text=True, check=True, timeout=45)
    return paths


class FiveTokenLayer:
    def __init__(self, directory, layer, bindings, catalog, *, front):
        self.root, self.layer = directory, layer
        self.bindings, self.catalog = bindings, catalog
        self.root.mkdir()
        self.front = front

    def linear(self, kind, tile, name, shares, rows=TOKENS, rowmap=None):
        target = self.root / name
        native_linear(self.catalog.ledger, None, kind, tile, rows, shares, self.catalog.request_id,
                      layer=self.layer, catalog=self.catalog, bindings=self.bindings, stage_name=name,
                      directory=target, rowmap=rowmap)
        for role in ROLES:
            for name in ("material.raw", "input.bin", "config.json"):
                (target / role / name).unlink()
            (target / role / "material.ack").unlink(missing_ok=True)
            shutil.rmtree(target / role / "models")
        return {role: target / role / "output.bin" for role in ROLES}

    def w0(self, name, shares):
        if name == "router":
            return self.linear("W0", "router0_0", name, shares)
        halves = [self.linear("W0", f"{name}0_{h}", f"{name}-{h}", shares) for h in range(2)]
        slices = [(h, row * OUTPUT, OUTPUT) for row in range(TOKENS) for h in range(2)]
        return assemble(self.root / name, halves, slices)

    def transform(self, name, operation, operands, size):
        capacity = 8192
        outputs = []
        for index, start in enumerate(range(0, size, capacity)):
            count = min(capacity, size - start)
            label = f"{name}-packet-{index}"
            inputs = assemble(self.root / (label + "-input"), operands,
                              [(i, start, count) for i in range(len(operands))])
            directory = self.root / label
            consume_packet(self.catalog.ledger, None, inputs, self.catalog.request_id, operation=operation,
                           rows=1, columns=count, shift=20 if operation == "PWL" else 40, layer=self.layer,
                           stage=label, catalog=self.catalog, binding=self.bindings, directory=directory)
            outputs.append({role: directory / "native" / role / "output.bin" for role in ROLES})
            # All consumers have exited and the paired ACKs were checked.
            for role in ROLES:
                shutil.rmtree(directory / "native" / role / "grant")
        return assemble(self.root / name, outputs,
                        [(i, 0, min(capacity, size - i * capacity)) for i in range(len(outputs))])

    def apc(self, projection, shares, route, offsets):
        width = OUTPUT if projection == 2 else INPUT
        outputs, slices = [], []
        for expert, start, stop in offsets:
            name = f"apc-{projection}-{expert}"
            packed_slices = []
            for row in range(start, stop):
                packed_slices.append((0, row * width, width))
                if width < INPUT:
                    packed_slices.append((None, 0, INPUT - width))
            halves = 2 if projection == 2 else 1
            half_slices = []
            for half in range(halves):
                tile = f"{expert}:{projection}:{half}"
                primitive = linear_scope(self.layer, "APC", tile)[0]
                parts = self.catalog.parts(primitive, stop - start)
                offset, selected = 0, []
                for part, count in enumerate(parts):
                    operation = f"{name}-{half}-{part}"
                    limit = offset + count
                    stride = 2 if width < INPUT else 1
                    packed = assemble(self.root / (operation + "-input"), [shares],
                                      packed_slices[offset * stride:limit * stride])
                    index = len(outputs)
                    outputs.append(self.linear("APC", tile, operation, packed, count,
                                               route[start + offset:start + limit]))
                    selected.extend((index, i * OUTPUT, OUTPUT) for i in range(count))
                    offset = limit
                half_slices.append(selected)
            for row in zip(*half_slices, strict=True):
                slices.extend(row)
        name = f"projection-{projection}"
        raw = assemble(self.root / (name + "-raw"), outputs, slices)
        return self.transform(name, "TRUNC", [raw], len(route) * OUTPUT * (2 if projection == 2 else 1))

    def run(self, hidden, public, commits, provision_apc):
        total = TOKENS * INPUT
        norm = self.front.run("norm", hidden, public["input_gamma"])
        norm = assemble(self.root / "norm", [norm], [(0, 0, total)], decode=(0,))
        qkv = [self.w0(name, norm) for name in ("q", "k", "v")]
        qkv = assemble(self.root / "qkv", qkv, [(i, 0, total) for i in range(3)])
        attention = self.front.run("attention", qkv, public["q_gamma"] + public["k_gamma"] + public["rope"])
        context = assemble(self.root / "context", [attention], [(0, 0, total)], decode=(0,))
        projected = self.w0("o", context)
        post_input = assemble(self.root / "post-input", [hidden, projected], [(0, 0, total), (1, 0, total)])
        post = self.front.run("post", post_input, public["post_gamma"])
        moe = assemble(self.root / "moe", [post], [(0, total, total)], decode=(0,))
        logits = self.w0("router", moe)
        route_output = self.front.run("router", logits)
        raw = route_output["cloud"].read_bytes()
        edge_path = self.root / "front/router/edge/Player-Data/Binary-Output-P1-0"
        if len(raw) != TOKENS * 8 * 16 or (edge_path.exists() and edge_path.stat().st_size):
            raise RuntimeError("LIVE_ROUTER_OUTPUT_SCOPE")
        rows, weights = [], []
        for token in range(TOKENS):
            experts = set()
            for rank in range(8):
                expert, weight = struct.unpack_from("<qq", raw, 16 * (8 * token + rank))
                if expert % F or not 0 <= expert // F < 64 or expert in experts or weight < 0:
                    raise RuntimeError("LIVE_ROUTER_TOP8_LAYOUT")
                experts.add(expert)
                rows.append((token, rank, expert // F))
                weights.append(weight)
        route = sorted(rows, key=lambda row: row[2])
        offsets = []
        for expert in sorted({row[2] for row in route}):
            start = offsets[-1][2] if offsets else 0
            offsets.append((expert, start, start + sum(row[2] == expert for row in route)))
        provision_apc([(f"{expert}:{p}:{h}", stop - start) for expert, start, stop in offsets
                       for p, h in ((0, 0), (1, 0), (2, 0), (2, 1))])
        grouped = assemble(self.root / "grouped", [moe], [(0, row[0] * INPUT, INPUT) for row in route])
        gate, up = (self.apc(p, grouped, route, offsets) for p in range(2))
        activated = self.transform("swiglu", "PWL", [gate, up], len(route) * OUTPUT)
        down = self.apc(2, activated, route, offsets)
        index = {(token, rank): i for i, (token, rank, _) in enumerate(route)}
        slices = []
        for token in range(TOKENS):
            slices.append((0, token * INPUT, INPUT))
            slices.extend((1, index[token, rank] * INPUT, INPUT) for rank in range(8))
        combined = assemble(self.root / "combine-input", [post, down], slices, decode=(0,))
        self.front.run("combine", combined, weights)
        outputs = self.front.commit(commits)
        return assemble(self.root / "hidden", [outputs], [(0, 0, total)], decode=(0,))


if __name__ == "__main__":
    assemble_role(json.load(sys.stdin))
