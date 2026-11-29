"""Use measured raw Semi2k tape costs in the one-use readout path."""

from pathlib import Path

import readout
from formal_stage4.common import load, sha


def finite_readout_costs(compiled):
    # SemiInput shares ordinary inputs directly. The finite input files supply
    # only private-output masks, which the compiler counts along with inputs.
    receipt = load(Path(__file__).with_name("readout_budget.json"))
    if (set(compiled) != set(readout.STAGES) or set(receipt["stages"]) != set(readout.STAGES)
            or receipt["vm_sha256"] != sha(readout.HERE / "bin/semi2k-party.x")
            or receipt["library_sha256"] != sha(readout.HERE / "bin/libSPDZ.so")):
        raise RuntimeError("Measured readout costs do not match the pinned Semi2k runtime")
    costs = {}
    for stage, entry in compiled.items():
        measured = receipt["stages"][stage]
        if measured["tape"] != entry["tape"]:
            raise RuntimeError(f"Measured cost does not match the {stage} tape")
        logical = measured["logical"]
        costs[stage] = {**entry, "cost": {"triples": logical["triples"], "bits": logical["bits"],
                                         "input_owners": [logical["input0"], logical["input1"]]}}
    return costs
