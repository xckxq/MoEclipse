"""Bind the release front tapes to a role-owned finite Semi2k consumer."""

from pathlib import Path

from .secure_front import LABELS
from .shares import ROLES


class FreshFront:
    def __init__(self, directory, layer, tapes, budgets, vm):
        if not 0 <= layer < 16 or set(budgets) != set(LABELS):
            raise ValueError("Invalid five-token finite front configuration")
        self.directory = Path(directory)
        self.layer = layer
        self.tapes = Path(tapes)
        self.budgets = budgets
        self.vm = vm
        self.receipts = []

    def run(self, stage, inputs, public=()):
        index = len(self.receipts)
        if index == len(LABELS) or LABELS[index] != stage or set(inputs) != set(ROLES):
            raise ValueError("Unexpected finite front stage or role inputs")
        budget = self.budgets[stage]
        logical = budget["logical"]
        root = self.directory / stage
        result = self.vm.run(
            directory=root, layer=self.layer, stage=stage, build=self.tapes / stage,
            program=f"attention_{stage}", public=[index, 5, 0, 0, 0, 1, 5, 0, *public], inputs=inputs,
            cost={"triples": logical["triples"], "bits": logical["bits"],
                  "input_owners": [logical["input0"], logical["input1"]]},
        )
        if (not result.get("PASS") or not result.get("finite_only")
                or result.get("historical_material_consumed") is not False
                or result.get("program_sha256") != budget["program_sha256"]):
            raise RuntimeError(f"Missing finite-only native receipt for {stage}")
        self.receipts.append(result)
        return {role: root / role / "Player-Data" / f"Binary-Output-P{rank}-0"
                for rank, role in enumerate(ROLES) if stage != "router" or rank == 0}
