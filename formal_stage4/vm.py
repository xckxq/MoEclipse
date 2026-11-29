"""Reuse the finite VM and native accounting with separate role FIFO feeders."""

import inspect
import itertools
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import textwrap
import time
from .common import INPUT, ROLES, ROOT, SYSTEM, deny_paths, isolate
from .consume import deliver
from .nonlinear import replace_exact
from privacy_exp.runtime import semi2k


def stage_input(source, destination, peer, stage):
    config = {"source": str(source), "destination": str(destination), "peer": str(peer), "stage": stage}
    subprocess.run([sys.executable, "-B", "-m", "formal_stage4.vm", "input", json.dumps(config)],
                   cwd=ROOT, check=True, timeout=30)


def input_role(config):
    from .front import HOST_INPUT_WORDS, TOKENS

    source, destination = Path(config["source"]), Path(config["destination"])
    role = source.parent.name
    if role not in ROLES or destination.parent.parent.name != role or source.resolve(strict=True) != source:
        raise RuntimeError("VM_ROLE_INPUT_SCOPE")
    descriptor = os.open(source, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "rb") as shares, destination.open("x", encoding="ascii") as prepared:
        isolate(SYSTEM, [])
        deny_paths((config["peer"],))
        stage = config["stage"]
        words = TOKENS * INPUT if stage == "readout" else HOST_INPUT_WORDS[stage]
        if os.fstat(shares.fileno()).st_size != words * 16:
            raise RuntimeError("VM_FIVE_ROW_INPUT_LAYOUT")
        if stage == "readout":
            # The frozen readout consumes the final active row only.
            shares.seek((TOKENS - 1) * INPUT * 16)
            words = INPUT
        data = shares.read(words * 16)
        if len(data) != words * 16:
            raise RuntimeError("VM_SHORT_ROLE_INPUT")
        for i in range(0, len(data), 16):
            prepared.write(str(int.from_bytes(data[i:i+16], "little", signed=True)) + "\n")


def feeder(config):
    path = Path(config["source"])
    fd = config["fd"]
    with path.open("rb") as source:
        isolate(SYSTEM, [])
        deny_paths((config["peer"],))
        deadline = time.monotonic() + 115
        for block in itertools.chain((semi2k.HEADER,), iter(lambda: source.read(65536), b"")):
            pending = memoryview(block)
            while pending:
                wait = max(0, deadline - time.monotonic())
                if not select.select([], [fd], [], wait)[1]:
                    raise TimeoutError("ROLE_FIFO_DEADLINE")
                try:
                    pending = pending[os.write(fd, pending):]
                except BlockingIOError:
                    continue


def advance(stream):
    process = stream.get("feeder")
    if process is None:
        config = {"source": str(stream["source"]), "peer": str(stream["peer"]), "fd": stream["fd"]}
        stream["feeder"] = subprocess.Popen([sys.executable, "-B", "-m", "formal_stage4.vm",
                                             "feed", json.dumps(config)], cwd=ROOT,
                                            pass_fds=(stream["fd"],), stdout=subprocess.DEVNULL)
        return
    if process.poll() is None:
        return
    if process.returncode:
        raise RuntimeError("ROLE_FIFO_FEED_FAILED")
    stream["sent"] = stream["source"].stat().st_size + len(semi2k.HEADER)
    stream["done"] = True


def stop_feeders(streams):
    for stream in streams:
        process = stream.get("feeder")
        if process and process.poll() is None:
            process.kill()
            process.wait(timeout=5)


def isolated_vm_run():
    # Keep all native checks, ACK validation and padding reconciliation in the
    # existing FiniteVM implementation. Replace its in-process private IO only.
    source = textwrap.dedent(inspect.getsource(semi2k.FiniteVM.run))
    source = replace_exact(source,
        "    cloud_words(self.bindings,layer,'VM_'+stage+'_input'+suffix,'own_input_share',inputs['cloud'])\n", "")
    source = replace_exact(source,
        "            (pd/f'Input-P{rank}-0').write_text('\\n'.join(str(x-Q if x>=Q//2 else x) for x in inputs[role])+'\\n')",
        "            stage_input(inputs[role], pd/f'Input-P{rank}-0', inputs['edge' if role=='cloud' else 'cloud'], stage)")
    source = replace_exact(source, """        for stream in streams:
            op=operations[stream['key']];reader=op.readers[stream['role']]
            stream.update(reader=reader,claim=op.claim_id,
                blocks=iter(itertools.chain((HEADER,),reader.blocks(op.claim_id))))""", """        for stream in streams:
            op=operations[stream['key']]
            role=stream['role'];peer='edge' if role=='cloud' else 'cloud'
            target=root/role/(stream['key']+'.records')
            deliver(op,role,target)
            stream.update(source=target,peer=root/peer/'isolation.sentinel')""")
    start = source.index("                if not stream['pending']:\n")
    end = source.index("            # Bounded readiness wait", start)
    source = source[:start] + "                advance(stream)\n" + source[end:]
    source = replace_exact(source, "    finally:\n        for stream in streams:",
                           "    finally:\n        stop_feeders(streams)\n        for stream in streams:")
    namespace = dict(vars(semi2k), stage_input=stage_input, deliver=deliver,
                     advance=advance, stop_feeders=stop_feeders)
    exec(compile(source, "<role-owned finite VM IO>", "exec"), namespace)
    return namespace["run"]


class RoleOwnedVM(semi2k.FiniteVM):
    def run(self, **kwargs):
        if not getattr(self.bindings, "formal_role_isolation", False):
            raise RuntimeError("FINITE_VM_ROLE_ISOLATION_REQUIRED")
        return isolated_vm_run()(self, **kwargs)


if __name__ == "__main__":
    if sys.argv[1] == "input":
        input_role(json.loads(sys.argv[2]))
    elif sys.argv[1] == "feed":
        feeder(json.loads(sys.argv[2]))
    else:
        raise SystemExit(2)
