"""Validate a five-token request using only sealed material and role-local consumers."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .protocol import RELEASE, ReleaseLayerFront, network_bytes
import readout
from replay import PROMPT, PROMPT_IDS
from formal_stage4 import front, vm
from formal_stage4.common import INPUT, ROLES, SYSTEM, deny_paths, isolate, load, other, write_json
from formal_stage4.consume import dispatch_user_input
from formal_stage4.layer import FiveTokenLayer
from privacy_exp.runtime.full16_binding import Full16Binding
from terminal import show_summary
from .stock import MASK_WORDS


REFERENCE = Path(__file__).resolve().with_name("quick-fp32.json")


def launch_role(command, config):
    subprocess.run([sys.executable, "-B", "-m", "fresh_request.online_fresh_request", command, json.dumps(config)],
                   cwd=RELEASE, check=True, timeout=90)


def stage_role_input(source, destination, peer, stage):
    if stage in front.LABELS:
        return vm.stage_input(source, destination, peer, stage)
    launch_role("readout-input", dict(source=str(source), destination=str(destination), peer=str(peer), stage=stage))


def readout_input(config):
    source, output = Path(config["source"]), Path(config["destination"])
    if source.parent.name not in ROLES or output.parent.parent.name != source.parent.name:
        raise RuntimeError("Readout input role differs")
    with os.fdopen(os.open(source, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream, output.open("x") as disk:
        isolate(SYSTEM, [])
        deny_paths([config["peer"]])
        norm = config["stage"] == "final_norm"
        expected = 5 * INPUT if norm else readout.VOCAB
        if os.fstat(stream.fileno()).st_size != expected * 16:
            raise RuntimeError("Readout role share length differs")
        if norm:
            stream.seek(4 * INPUT * 16)
        words = stream.read()
        for i in range(0, len(words), 16):
            disk.write(f"{int.from_bytes(words[i:i+16], 'little', signed=True)}\n")


def project_role(config):
    import numpy as np  # Load the numerical runtime before filesystem isolation.

    role = config["role"]
    source, target = Path(config["source"]), Path(config["target"])
    if role not in ROLES or source.parent.parent.name != role or target.parent.name != role:
        raise RuntimeError("Readout projection role differs")
    weights = np.memmap(config["head"], mode="r", dtype="<i8", shape=(readout.VOCAB, INPUT))

    class Head:
        @staticmethod
        def quantize(values):
            return values

        def array(self, name, shape):
            if name != "lm_head.weight" or shape != weights.shape:
                raise RuntimeError("Unexpected readout tensor")
            return weights

    with os.fdopen(os.open(source, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream, target.open("xb") as sink:
        isolate(SYSTEM, [])
        deny_paths([config["peer"]])
        raw = stream.read()
        if len(raw) != INPUT * 16:
            raise RuntimeError("Wrong final norm share size")
        rows = [int.from_bytes(raw[i:i+8] + raw[INPUT*8+i:INPUT*8+i+8], "little")
                for i in range(0, INPUT * 8, 8)]
        sink.write(b"".join(value.to_bytes(16, "little") for value in readout.project_share(Head(), rows)))


def project(directory, head):
    sources = {role: directory / role / "Player-Data" / f"Binary-Output-P{rank}-0"
               for rank, role in enumerate(ROLES)}
    outputs = {role: directory / role / "logits.r128" for role in ROLES}
    with ThreadPoolExecutor(max_workers=2) as executor:
        jobs = [executor.submit(launch_role, "project", dict(role=role, head=str(head), source=str(sources[role]),
                                target=str(outputs[role]), peer=str(sources[other(role)]))) for role in ROLES]
        for job in jobs:
            job.result()
    return outputs


def run(work, catalog, preparation, budgets, costs, out, *, cache, book, mask_id):
    if preparation["PASS"] is not True or preparation["online_started"] is not False:
        raise RuntimeError("Complete sealed material preparation is required")
    embedding = cache / "public/embedding.r128"
    constants = load(cache / "public/constants.json")
    runtime = cache / "vm"
    finite = vm.isolated_vm_run()
    finite.__globals__.update(ROOT=runtime, HERE=runtime, stage_input=stage_role_input)

    class NativeVM(vm.RoleOwnedVM):
        def run(self, **kwargs):
            try:
                return finite(self, **kwargs)
            except RuntimeError:
                print(f"Finite Semi2k failed at layer {kwargs['layer']} / {kwargs['stage']}", flush=True)
                for role in ROLES:
                    log = kwargs["directory"] / role / "wrapper.stderr"
                    if log.is_file():
                        print(role, log.read_text(errors="replace")[-350:], flush=True)
                raise

    def check_routed(tiles):
        if any(not 1 <= count <= 5 for _, count in tiles):
            raise RuntimeError("Unexpected APC routed count")

    tokens = len(PROMPT_IDS)
    print(f"Input  {PROMPT} | {tokens} tokens", flush=True)
    started, sent = time.monotonic(), network_bytes()
    stage = work / "input"
    user = stage / "user"
    user.mkdir(parents=True)
    private_input = user / "embedding.r128"
    shutil.copyfile(embedding, private_input)
    hidden, receipt = dispatch_user_input(book, mask_id, catalog.request_id, MASK_WORDS, private_input, stage)
    if receipt["native_user_and_role_acks"] != 3:
        raise RuntimeError("User input was not acknowledged")

    with closing(Full16Binding(catalog.ledger, catalog.request_id)) as bindings:
        bindings.formal_role_isolation = True
        finite_vm = NativeVM(bindings, catalog.semi2k, timeout=180)
        previous = stage
        for layer, public in enumerate(constants["layers"]):
            root = work / f"online-{layer}"
            layer_front = ReleaseLayerFront(root / "front", bindings, catalog, budgets, finite_vm, layer=layer)
            runner = FiveTokenLayer(root, layer, bindings, catalog, front=layer_front)
            hidden = runner.run(hidden, public, work, check_routed)
            shutil.rmtree(previous)
            previous = root
            print(f"Layer {layer + 1:02}/16 complete | {time.monotonic() - started:.1f} s elapsed", flush=True)
        print(f"Full-vocabulary secure readout ({readout.VOCAB:,} rows)", flush=True)
        final = work / "readout"
        final.mkdir()
        normalized = final / "norm"
        finite_vm.run(directory=normalized, layer=16, stage="final_norm", build=RELEASE / "programs/final_norm",
                      program=readout.STAGES["final_norm"], public=constants["gamma"],
                      inputs=hidden, cost=costs["final_norm"]["cost"])
        logits = project(normalized, cache / "head.q20")
        argmax = final / "argmax"
        finite_vm.run(directory=argmax, layer=16, stage="full_vocab", build=RELEASE / "programs/full_vocab",
                      program=readout.STAGES["full_vocab"], public=(), inputs=logits, cost=costs["full_vocab"]["cost"])
        raw = (argmax / "edge/Player-Data/Binary-Output-P1-0").read_bytes()
        token = int.from_bytes(raw, "little", signed=True)
        if len(raw) != 8 or not 0 <= token < readout.VOCAB:
            raise RuntimeError("Secure winner is outside the vocabulary")
        seconds, online_bytes = time.monotonic() - started, network_bytes() - sent
        answer = load(REFERENCE)
        passed = (token == answer["predicted_id"] and tuple(answer["token_ids"]) == PROMPT_IDS
                  and answer["token"].strip() == answer["gold"] == "Paris")
        message = answer["token"].strip() if passed else f"token {token}"
        catalog.assert_consumed()
        if catalog.slices:
            raise RuntimeError("Fresh preprocessing plan has unconsumed fixed slices")
        total_bytes = preparation["linear_wire_bytes"] + preparation["nonlinear_loopback_bytes"] + online_bytes
        consumed_bytes = MASK_WORDS * 16
        for item in catalog.issued:
            key = catalog.pool_key(item["layer"], item["kind"], item["qualifier"])
            consumed_bytes += item["count"] * sum(catalog.ledger.verifier.requirements[key]["record_bytes"].values())
        report = dict(PASS=passed, input=PROMPT, input_token_ids=PROMPT_IDS, reply=message, token_id=token,
                      independent_fp32_token_id=answer["predicted_id"], gold=answer["gold"],
                      tokens=tokens, layers=16, vocab=readout.VOCAB,
                      request_id=catalog.request_id, online_generated_materials=0,
                      preparation_seconds=preparation["preparation_seconds"], online_seconds=seconds,
                      online_seconds_per_token=seconds / tokens, online_loopback_bytes=online_bytes,
                      online_mb_per_token=online_bytes / (tokens * 1_000_000),
                      consumed_material_payload_bytes=consumed_bytes,
                      offline_linear_wire_bytes=preparation["linear_wire_bytes"],
                      offline_nonlinear_loopback_bytes=preparation["nonlinear_loopback_bytes"],
                      total_communication_bytes=total_bytes, total_mb_per_token=total_bytes / (tokens * 1_000_000),
                      paired_consumptions=len(catalog.issued))
        write_json(out / "online.json", report)
        print(f"Model reply  {message} (token ID {token})", flush=True)
        show_summary(report["preparation_seconds"], seconds, online_bytes, tokens, communication="Online communication")
        if not passed:
            raise RuntimeError("Secure answer differs from independent FP32 reference")
        return report


if __name__ == "__main__":
    commands = {"readout-input": readout_input, "project": project_role}
    commands[sys.argv[1]](json.loads(sys.argv[2]))
