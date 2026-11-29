"""Five-token shape and native Semi2k budgets for the existing front tape."""

from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import time

from .common import INPUT, ROLES, ROOT, load, other, write_json
from privacy_exp.runtime.front import LABELS
from privacy_exp.runtime.native_isolation import preexec
from privacy_exp.runtime.semi2k import available_port


TOKENS = 5
VM = ROOT / "bin/semi2k-party.x"
KEYS = ("triples", "bits", "input0", "input1")
D = INPUT
F = 1 << 20
RING = 1 << 128
HOST_INPUT_WORDS = {"norm": TOKENS * D, "attention": TOKENS * D * 3, "post": TOKENS * D * 2,
                    "router": TOKENS * 64, "combine": TOKENS * D * 9}
PUBLIC_WORDS = {"norm": D, "attention": 2 * D + TOKENS * 256, "post": D,
                "router": 0, "combine": TOKENS * 8}


def header(stage, public):
    return [LABELS.index(stage), TOKENS, 0, 0, 0, 1, TOKENS, 0, *public]


def physical(logical):
    return {key: (logical[key] + 100) // 101 * 101 for key in KEYS}


def fixture_shape(stage):
    gamma = [F] * D
    if stage == "norm":
        return [F] * (TOKENS * D), gamma
    if stage == "attention":
        rope = ([F] * 128 + [0] * 128) * TOKENS
        return [F * F] * (3 * TOKENS * D), gamma + gamma + rope
    if stage == "post":
        return [F] * (TOKENS * D) + [F * F] * (TOKENS * D), gamma
    if stage == "router":
        return [i * F * F // 256 for i in range(64)] * TOKENS, []
    if stage == "combine":
        return [F] * (TOKENS * D * 9), [F // 8] * (TOKENS * 8)
    raise ValueError("unknown front stage")


def parse_cost(log):
    marker = "Actual preprocessing cost of program:"
    if log.count(marker) != 1:
        raise RuntimeError("missing unique native preprocessing report")
    section = log.split(marker)[1].lstrip("\n")
    counts = dict.fromkeys(KEYS, 0)
    seen = set()
    for line in section.splitlines():
        match = re.fullmatch(r"\s*(\d+)\s+(Triples|Bits|Input tuples)(?:\s*\((\d+)\s+(\d+)\))?\s*", line)
        if match is None:
            if re.match(r"^\s*[1-9]\d*\s+", line):
                raise RuntimeError("unbudgeted native material: " + line)
            continue
        count, kind, first, second = match.groups()
        if kind in seen:
            raise RuntimeError("ambiguous native material count")
        seen.add(kind)
        if kind == "Input tuples":
            if first is None or int(count) != int(first) + int(second):
                raise RuntimeError("native input owner counts")
            counts.update(input0=int(first), input1=int(second))
        else:
            counts[kind.lower()] = int(count)
    return counts


def signed(word):
    return word if word < RING // 2 else word - RING


def calibrate(root, software, stage, program):
    clear, public = fixture_shape(stage)
    mask = secrets.token_bytes(16 * len(clear))
    for rank, role in enumerate(ROLES):
        own = root / role
        player = own / "Player-Data"
        player.mkdir(parents=True)
        (own / "sentinel").touch()
        for folder in ("Bytecode", "Schedules"):
            (own / "Programs").mkdir(exist_ok=True)
            (own / "Programs" / folder).symlink_to(software / "Programs" / folder)
        (own / "Programs/Public-Input").mkdir()
        (own / "Programs/Public-Input" / program).write_text("\n".join(map(str, header(stage, public))) + "\n")
        with (player / f"Input-P{rank}-0").open("x") as output:
            for i, value in enumerate(clear):
                m = int.from_bytes(mask[16*i:16*(i+1)], "little")
                output.write(f"{signed(m if rank == 0 else (value - m) % RING)}\n")
    port = available_port()
    env = {"PATH": "/usr/bin:/bin", "LD_LIBRARY_PATH": str(software), "OMP_NUM_THREADS": "1"}
    started = time.monotonic()
    with ExitStack() as stack:
        processes = []
        for rank, role in enumerate(ROLES):
            own = root / role
            log = stack.enter_context((own / "vm.log").open("x"))
            command = [str(software / VM.name), "-p", str(rank), "-N", "2", "-R", "128",
                       "-pn", str(port), "-h", "127.0.0.1", "-v", "--direct", program]
            process = stack.enter_context(subprocess.Popen(
                command, cwd=own, env=env, stdout=log, stderr=subprocess.STDOUT,
                preexec_fn=preexec(own, root / other(role) / "sentinel",
                                   extra_readonly=[software], require_catalog=False)))
            stack.callback(process.kill)
            processes.append(process)
        deadline = time.monotonic() + 300
        while any(p.poll() is None for p in processes) and time.monotonic() < deadline:
            if any(p.poll() not in (None, 0) for p in processes):
                break
            time.sleep(0.05)
        logs = [(root / role / "vm.log").read_text(errors="replace") for role in ROLES]
        if any(p.poll() != 0 for p in processes):
            raise RuntimeError(f"{stage} calibration exits {[p.poll() for p in processes]}: "
                               + repr([log[-1600:] for log in logs]))
    if f"BOUNDED_{stage.upper()}_DONE L={TOKENS}" not in logs[0]:
        raise RuntimeError("missing native completion marker")
    c, e = map(parse_cost, logs)
    if c != e or len(clear) != HOST_INPUT_WORDS[stage]:
        raise RuntimeError(f"paired native preprocessing counts differ: {c}, {e}")
    for rank, role in enumerate(ROLES):
        output = root / role / "Player-Data" / f"Binary-Output-P{rank}-0"
        actual = output.stat().st_size if output.exists() else 0
        expected = ((TOKENS * 8 * 16 if rank == 0 else 0) if stage == "router"
                    else TOKENS * D * 16 * (2 if stage == "post" else 1))
        if actual != expected:
            raise RuntimeError(f"{stage} {role} native output shape {actual} != {expected}")
    return {"logical": c, "physical": physical(c), "host_input_words_per_role": len(clear),
            "seconds": round(time.monotonic() - started, 3)}


class FiveTokenFront:
    """Verify finite consumption before committing release layer outputs."""

    def commit(self, directory):
        """Commit one complete layer after checking the existing native claims."""
        from .p2 import demand

        directory = Path(directory)
        if [report["stage"] for report in self.receipts] != list(LABELS):
            raise RuntimeError("the five front stages must finish before layer commit")
        if self.layer:
            previous = load(directory / f"layer-{self.layer - 1}.json")
            if (previous["request_id"] != self.bindings.request_id or previous["layer"] != self.layer - 1
                    or previous["tokens"] != TOKENS or previous["fixture"] != self.catalog.fixture_mode):
                raise RuntimeError("previous layer belongs to another request")
        issued = [claim for claim in self.catalog.issued if claim["layer"] == self.layer]
        operations = {op.allocation_id: op for (layer, _), op in self.bindings.operations.items()
                      if layer == self.layer}
        if (len(issued) != len(operations)
                or {claim["allocation_id"] for claim in issued} != set(operations)
                or any(not op.committed for op in operations.values())):
            raise RuntimeError("each issued allocation needs both native ACKs")
        expected = Counter(W0=9 * TOKENS, APC=4 * 8 * TOKENS)
        for operation, packets in (("PWL", TOKENS), ("TRUNC", 4 * TOKENS)):
            expected.update({key: packets * count for key, count in demand(operation, 8192).items()})
        for stage, report in zip(LABELS, self.receipts, strict=True):
            self._check_stage(stage, report, issued, operations)
            expected.update({"Semi2k_" + kind: count
                             for kind, count in self.budget["stages"][stage]["physical"].items() if count})
        counts = Counter()
        for claim in issued:
            counts[claim["kind"]] += claim["count"]
        if counts != expected:
            raise RuntimeError("material claims differ from the five-token layer quota")
        weights = [row for row in issued if row["kind"] == "W0"]
        slots = {f"{name}0_{half}" for name in ("q", "k", "v", "o", "router")
                 for half in range(1 if name == "router" else 2)}
        if len(weights) != len(slots) or {row["qualifier"] for row in weights} != slots or any(
                row["count"] != TOKENS for row in weights):
            raise RuntimeError("missing scoped W0 projection")
        apc = Counter()
        for claim in issued:
            if claim["kind"] == "APC":
                match = re.fullmatch(r"E([0-9]|[1-5][0-9]|6[0-3])_P([012])_H([01])", claim["qualifier"])
                if match is None or (match[2] != "2" and match[3] != "0"):
                    raise RuntimeError("unexpected APC tile")
                apc[(match[2], match[3])] += claim["count"]
        if apc != Counter({tile: 8 * TOKENS for tile in (("0", "0"), ("1", "0"), ("2", "0"), ("2", "1"))}):
            raise RuntimeError("missing scoped APC gate/up/down projection")
        self.catalog.assert_consumed()
        outputs = {role: self.directory / "combine" / role / "Player-Data" / f"Binary-Output-P{rank}-0"
                   for rank, role in enumerate(ROLES)}
        if any(path.is_symlink() or path.stat().st_size != TOKENS * D * 16 for path in outputs.values()):
            raise RuntimeError("missing native combine output for either role")
        commit = {"request_id": self.bindings.request_id, "layer": self.layer, "tokens": TOKENS,
                  "fixture": self.catalog.fixture_mode,
                  "material_counts": dict(counts), "paired_operations": len(operations)}
        write_json(directory / f"layer-{self.layer}.json", commit)
        return outputs

    def _check_stage(self, stage, report, issued, operations):
        row = self.budget["stages"][stage]
        events = report.get("events", [])
        if (report.get("layer") != self.layer or not report.get("PASS") or not report.get("finite_only")
                or report.get("program_sha256") != self.budget["program_sha256"]
                or report.get("VM_sha256") != self.budget["vm_sha256"] or len(events) != 2):
            raise RuntimeError("missing actual finite native stage: " + stage)
        stage_claims = [claim for claim in issued if claim["stage"] == stage and claim["kind"].startswith("Semi2k_")]
        wanted = {"Semi2k_" + key: count for key, count in row["physical"].items() if count}
        if len(stage_claims) != len(wanted) or {claim["kind"]: claim["count"] for claim in stage_claims} != wanted:
            raise RuntimeError("finite stage allocation differs: " + stage)
        for rank, role in enumerate(ROLES):
            event = events[rank]
            expected = [operations[claim["allocation_id"]].receipts[role] for claim in stage_claims]
            if (event.get("role") != rank or event.get("actual_logical_records") != row["logical"]
                    or event.get("shared_library_sha256") != self.budget["library_sha256"]
                    or sorted(event.get("material_acks", []), key=lambda ack: ack["claim_id"])
                    != sorted(expected, key=lambda ack: ack["claim_id"])):
                raise RuntimeError("front stage does not match paired actual native ACKs: " + stage)
