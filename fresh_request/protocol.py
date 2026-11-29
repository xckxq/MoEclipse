"""Bind the prepared pools to the pinned public demo programs."""

import json
import shutil
import subprocess

from engine.fresh_front import FreshFront
from formal_stage4 import front, nonlinear
from formal_stage4.common import PRIVACY, ROOT, load, sha, write_json
from formal_stage4.p2 import demand
from privacy_exp.runtime.semi2k import program_digest


RELEASE = ROOT
TAPES = RELEASE / "programs/stages"


def network_bytes():
    devices = json.loads(subprocess.check_output(["ip", "-s", "-j", "link", "show"]))
    if len(devices) != 1 or devices[0]["ifname"] != "lo" or "UP" not in devices[0]["flags"]:
        raise RuntimeError("ISOLATED_LOOPBACK_REQUIRED")
    return devices[0]["stats64"]["tx"]["bytes"]


class ReleaseLayerFront(front.FiveTokenFront):
    def __init__(self, directory, bindings, catalog, budgets, native_vm, *, layer=0):
        self.directory, self.layer = directory, layer
        self.bindings, self.catalog = bindings, catalog
        self.budget = {"stages": budgets, "vm_sha256": sha(RELEASE / "bin/semi2k-party.x"),
                       "library_sha256": sha(RELEASE / "bin/libSPDZ.so")}
        self.adapter = FreshFront(directory, layer, TAPES, budgets, native_vm)
        self.receipts = self.adapter.receipts

    def run(self, stage, inputs, public=()):
        return self.adapter.run(stage, inputs, public)

    def _check_stage(self, stage, report, issued, operations):
        self.budget["program_sha256"] = self.budget["stages"][stage]["program_sha256"]
        super()._check_stage(stage, report, issued, operations)


def calibrate(work):
    budgets = {}
    for stage in front.LABELS:
        local = work / f"calibrate-{stage}"
        software = local / "software"
        software.mkdir(parents=True)
        for name in ("semi2k-party.x", "libSPDZ.so"):
            shutil.copyfile(RELEASE / "bin" / name, software / name)
            (software / name).chmod(0o700)
        shutil.copytree(TAPES / stage / "Programs", software / "Programs")
        program = f"attention_{stage}"
        row = front.calibrate(local / "check", software, stage, program)
        row["program_sha256"] = program_digest(TAPES / stage, program)
        budgets[stage] = row
        print(f"Release {stage} tape calibrated | {row['seconds']:.3f} s", flush=True)
        shutil.rmtree(local)
    return budgets


def quota(budgets):
    records = {(stage, "Semi2k_" + kind): count for stage, row in budgets.items()
               for kind, count in row["physical"].items() if count}
    for name, operation, packets in (("projection-0", "TRUNC", 5), ("projection-1", "TRUNC", 5),
                                     ("swiglu", "PWL", 5), ("projection-2", "TRUNC", 10)):
        for index in range(packets):
            records.update({(f"{name}-packet-{index}", kind): count for kind, count in demand(operation, 8192).items()})
    return records


def wrapper_source(*, readout):
    source = (PRIVACY / "build/fresh_vm_accounting/fresh_vm_accounting.cpp").read_text()
    allowed = "&&".join(f'program!="attention_{stage}"' for stage in front.LABELS)
    if readout:
        allowed += '&&program!="attention_p0"&&program!="secure_readout"'
    return nonlinear.replace_exact(source, 'program!="attention_p0"&&program!="secure_readout"', allowed)


def release_vm(runtime, *, readout=False):
    """Add the release tape names to the existing wrapper's pinned tape scope."""
    report = load(PRIVACY / "reports/fresh_vm_accounting_build.json")
    if not report["PASS"] or any(sha(PRIVACY / path) != digest for path, digest in report["files"].items()):
        raise RuntimeError("Pinned finite accounting wrapper differs from its validated build")
    (runtime / "external").mkdir(parents=True)
    (runtime / "external/MP-SPDZ").symlink_to(RELEASE / "bin", target_is_directory=True)
    local = runtime / "build/fresh_vm_accounting/fresh_vm_accounting.cpp"
    local.parent.mkdir(parents=True)
    local.write_text(wrapper_source(readout=readout))
    binary = local.with_name("fresh_vm")
    subprocess.run(["g++", "-O1", "-std=c++17", "-Wno-deprecated-declarations", "-I", str(PRIVACY / "native"),
                    str(local), "-lcrypto", "-o", str(binary)], check=True, timeout=90)
    for name in report["files"]:
        destination = runtime / name
        if destination not in (local, binary):
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.symlink_to(PRIVACY / name)
        report["files"][name] = sha(destination)
    reports = runtime / "reports"
    reports.mkdir()
    write_json(reports / "fresh_vm_accounting_build.json", report)


