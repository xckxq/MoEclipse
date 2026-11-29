"""Final RMSNorm and full-vocabulary secure argmax on additive shares."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


HERE = Path(__file__).resolve().parent
HIDDEN, VOCAB = 2048, 50304
RING = 1 << 128
STAGES = {"final_norm": "attention_p0", "full_vocab": "secure_readout"}


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def tape_hash(directory, program):
    programs = directory / "Programs"
    files = [programs / "Schedules" / (program + ".sch")]
    files.extend((programs / "Bytecode").glob("*.bc"))
    return hashlib.sha256("".join(
        f"{path.relative_to(directory).as_posix()}\t{digest(path)}\n"
        for path in sorted(files, key=lambda p: p.relative_to(directory).as_posix())
    ).encode()).hexdigest()


def compile_stages(builds):
    """Use the installed compiler and keep bytecode in the release directory."""
    builds.mkdir(parents=True, exist_ok=True)
    compiler = HERE / "vendor/MP-SPDZ/compile.py"
    receipt = {}
    for stage, program in STAGES.items():
        work = builds / stage
        work.mkdir()
        source = work / (program + ".mpc")
        source.write_bytes((HERE / (stage + ".mpc")).read_bytes())
        done = subprocess.run(
            [sys.executable, "-B", str(compiler), "-R", "128", "--preserve-mem-order", str(source)],
            cwd=work, capture_output=True, text=True,
        )
        if done.returncode:
            raise RuntimeError(f"{stage} compilation failed\n{done.stdout}{done.stderr}")
        _, found, section = done.stdout.partition("Program requires at most:")
        if not found:
            raise RuntimeError(f"{stage} compiler did not report finite material counts")
        counts = {}
        for key in ("triples", "bits"):
            match = re.search(r"^\s*(\d+)\s+(?:integer )?" + key, section, re.M | re.I)
            counts[key] = int(match[1]) if match else 0
        by_owner = {int(rank): int(n) for n, rank in re.findall(
            r"^\s*(\d+)\s+integer inputs from player ([01])", section, re.M)}
        owners = [by_owner.get(rank, 0) for rank in (0, 1)]
        # MP-SPDZ also accounts for owner-specific masks used by reveal_to.
        expected = [2 * HIDDEN, 2 * HIDDEN] if stage == "final_norm" else [VOCAB, VOCAB + 1]
        if owners != expected:
            raise RuntimeError(f"{stage} unexpected compiler input counts\n{section}")
        counts["input_owners"] = owners
        receipt[stage] = dict(cost=counts, tape=tape_hash(work, program),
                              source=digest(HERE / (stage + ".mpc")))
    with (builds / "costs.json").open("x") as target:
        json.dump(receipt, target)
    return receipt


def load_stages(builds):
    receipt = json.loads((builds / "costs.json").read_bytes())
    if set(receipt) != set(STAGES):
        raise RuntimeError("Full vocabulary requires both secure readout stages")
    for stage, program in STAGES.items():
        entry = receipt[stage]
        if (entry["source"] != digest(HERE / (stage + ".mpc"))
                or entry["tape"] != tape_hash(builds / stage, program)):
            raise RuntimeError(f"Changed readout tape for {stage}")
    return receipt


class PublicModel:
    """Memory-map the existing BF16 shards and quantize requested rows only."""

    def __init__(self, directory):
        self.directory = Path(directory).resolve(strict=True)
        self.index = json.loads((self.directory / "model.safetensors.index.json").read_bytes())["weight_map"]
        self.headers = {}

    def bf16_slice(self, name, shape):
        from math import prod

        filename = self.index[name]
        if filename not in self.headers:
            shard = (self.directory / filename).resolve(strict=True)
            with shard.open("rb") as stream:
                length = int.from_bytes(stream.read(8), "little")
                if not 0 < length < 100_000_000:
                    raise ValueError("Invalid safetensors header length")
                self.headers[filename] = shard, length, json.loads(stream.read(length))
        shard, length, header = self.headers[filename]
        spec = header[name]
        start, end = spec["data_offsets"]
        if spec["dtype"] != "BF16" or tuple(spec["shape"]) != shape or end - start != 2 * prod(shape):
            raise ValueError(f"Unexpected pinned tensor format for {name}")
        return shard, 8 + length + start

    def array(self, name, shape):
        import numpy as np

        shard, offset = self.bf16_slice(name, shape)
        return np.memmap(shard, mode="r", dtype="<u2", offset=offset, shape=shape)

    @staticmethod
    def quantize(bf16):
        import numpy as np

        q = np.rint((bf16.astype(np.uint32) << 16).view(np.float32).astype(np.float64) * (1 << 20))
        if not np.isfinite(q).all() or np.abs(q).max() >= 1 << 31:
            raise ValueError("Model weight outside the supported Q20 range")
        return q.astype(np.int64)

    def q20(self, name, shape):
        return self.quantize(self.array(name, shape)).flatten().tolist()


def project_share(model, vector):
    """Public linear map on one party's R128 share. The dot is unreduced Q40."""
    import numpy as np

    if len(vector) != HIDDEN:
        raise ValueError("Readout share width")
    # Signed int64 dot products are exact with 20-bit limbs, bounded Q20
    # weights, and 2048 terms. Recombine modulo the original 128-bit ring.
    bits = 20
    shifts = tuple(range(0, 128, bits))
    mask = (1 << bits) - 1
    limbs = np.asarray([[(value >> shift) & mask for shift in shifts] for value in vector], dtype=np.int64)
    weights = model.array("lm_head.weight", (VOCAB, HIDDEN))
    for start in range(0, VOCAB, 256):
        q = model.quantize(weights[start:start + 256])
        for row in (q @ limbs).tolist():
            yield sum(value << shift for value, shift in zip(row, shifts)) % RING


def words_from_normalization(path):
    raw = path.read_bytes()
    if len(raw) != HIDDEN * 16:
        raise RuntimeError("Wrong final-norm output share size")
    return [int.from_bytes(raw[i:i + 8] + raw[HIDDEN*8+i:HIDDEN*8+i+8], "little")
            for i in range(0, HIDDEN * 8, 8)]


def run(vm, directory, model, builds, costs, hidden, project):
    """The two projection subprocesses each receive one normalized share."""
    inputs = {role: values[-HIDDEN:] for role, values in hidden.items()}
    vm.run(directory=directory / "norm", layer=16, stage="final_norm",
           build=builds / "final_norm", program=STAGES["final_norm"],
           public=model.q20("model.norm.weight", (HIDDEN,)), inputs=inputs,
           cost=costs["final_norm"]["cost"])
    logits = project(directory / "norm", model.directory)
    vm.run(directory=directory / "argmax", layer=16, stage="full_vocab",
           build=builds / "full_vocab", program=STAGES["full_vocab"],
           public=(), inputs=logits, cost=costs["full_vocab"]["cost"])
    raw = (directory / "argmax/edge/Player-Data/Binary-Output-P1-0").read_bytes()
    token = int.from_bytes(raw, "little", signed=True)
    if len(raw) != 8 or not 0 <= token < VOCAB:
        raise RuntimeError("Secure full-vocabulary winner has invalid size or token ID")
    return token


def project_main(model_path, own_input, output):
    model = PublicModel(model_path)
    with Path(output).open("xb") as sink:
        for value in project_share(model, words_from_normalization(Path(own_input))):
            sink.write(value.to_bytes(16, "little"))


if __name__ == "__main__":
    if sys.argv[1] == "compile":
        compile_stages(Path(sys.argv[2]).resolve())
    elif sys.argv[1] == "project":
        project_main(*sys.argv[2:])
