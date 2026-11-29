"""Frozen ciphertext framing shared by BFV/Joye–Libert worker clients."""

import struct
import subprocess

from formal_stage4.common import OUTPUT, RANK


def words(values):
    return [int(item) for item in values]


class Role:
    def __init__(self, command, work, log, env=None, binary_wire=False, pass_fds=()):
        self.name = log.stem
        self.binary_wire = binary_wire
        self.log = log.open("x")
        self.process = subprocess.Popen(command, cwd=work, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=self.log,
                                        encoding=None if binary_wire else "ascii",
                                        bufsize=-1 if binary_wire else 1, env=env, pass_fds=pass_fds)

    def __enter__(self):
        return self

    def __exit__(self, *error):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()
        self.log.close()

    def send(self, command):
        line = command + "\n"
        self.process.stdin.write(line.encode("ascii") if self.binary_wire else line)
        self.process.stdin.flush()
        return len(line)

    def send_ciphertexts(self, label, payload):
        header = (label + "\n").encode("ascii")
        self.process.stdin.write(header)
        self.process.stdin.write(payload)
        self.process.stdin.flush()
        return len(header) + len(payload)

    def read(self, label, count=None):
        line = self.process.stdout.readline()
        row = (line.decode("ascii") if self.binary_wire else line).split()
        if not row or row[0] != label or (count is not None and len(row) != count + 1):
            raise RuntimeError(f"{self.name} did not emit {label}. See the role log.")
        return row[1:]

    def read_ciphertexts(self, label, count):
        return self.read_binary(label, count, 384)

    def read_binary(self, label, count, width):
        if self.read(label, 1) != [str(count)]:
            raise RuntimeError(f"Unexpected binary packet count for {label}")
        size = count * width
        payload = self.process.stdout.read(size)
        if len(payload) != size:
            raise RuntimeError(f"Truncated binary packet for {label}")
        return payload

    def read_bfv_words(self, label, count, width, *, signed=False):
        if not self.binary_wire:
            return words(self.read(label, count))
        packet = self.read_binary(f"{label}_BINARY", count, width)
        if width == 8 and not signed:
            return list(struct.unpack(f"<{count}Q", packet))
        return [int.from_bytes(packet[i:i + width], "little", signed=signed)
                for i in range(0, len(packet), width)]

    def finish(self):
        self.send("EXIT")
        if self.process.wait(timeout=15):
            raise RuntimeError(f"{self.name} failed at shutdown")


def jl_evaluated_output(edge, compact):
    for label, indexes in (("A_PROGRESS", range(1, RANK + 1)),
                           ("B_PROGRESS", range(128, OUTPUT + 1, 128))):
        for i in indexes:
            if int(edge.read(label)[0]) != i:
                raise RuntimeError("Unexpected JL evaluation order")
    if compact:
        encrypted_output = edge.read_ciphertexts("MASKED_OUTPUT_BINARY", OUTPUT)
    else:
        encrypted_output = edge.read("MASKED_OUTPUT", OUTPUT)
    te = words(edge.read("AUDIT_TE", OUTPUT))
    stats = edge.read("EDGE_STATS")
    if words(stats[:5]) != [16384, 8192, 1024, 1024, 1024]:
        raise RuntimeError("JL fresh masking count mismatch")
    return encrypted_output, te, tuple(map(float, stats[5:8]))


