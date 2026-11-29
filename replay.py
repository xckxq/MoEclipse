"""Online-only replay of the original two-role MoEclipse request."""

from collections import Counter
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import uuid

import readout
from engine.material_fifo import MaterialReader
from runtime import available_port, local_public_inputs, loopback_bytes, model_identity

HERE = readout.HERE
BIN = HERE / "bin"
PROGRAMS = HERE / "programs"
VM = BIN / "semi2k-party.x"
LOG_PRECISION = BIN / "log_precision.so"
LINEAR_WORKERS = ("apc_batch", "front_w0_batch")
ROLES = ("cloud", "edge")
LENGTH, LAYERS, HIDDEN = 5, 16, 2048
PROMPT = "The capital of France is"
# Encoded without special tokens using the tokenizer pinned by model_identity.
PROMPT_IDS = (510, 5347, 273, 6181, 310)


def load(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def existing_view(material, source):
    material.mkdir(parents=True)
    for file in source.iterdir():
        if file.is_file():
            (material / file.name).symlink_to(file)


def replay_env():
    env = dict(os.environ)
    for key in ("LD_PRELOAD", "PRIME_TCP_COUNTER_DIR", "PRIME_TCP_PHASE_FILE"):
        env.pop(key, None)
    env.update(BENCHMARK_REPLAY_ONLY="YES", PRIME_EXECUTION_MODE="benchmark-replay",
               OMP_NUM_THREADS="1", LD_LIBRARY_PATH=str(VM.parent), LC_ALL="C")
    return env


def stage_runtime(work):
    # The verified fast demo stages executable code on Linux once per request.
    local = work / "vm"
    local.mkdir()
    for source in (VM, VM.parent / "libSPDZ.so", LOG_PRECISION):
        shutil.copy2(source, local / source.name)
    shutil.copytree(PROGRAMS / "stages", local / "stages")
    workers = local / "bin"
    workers.mkdir()
    for source in (BIN / worker for worker in (*LINEAR_WORKERS, "nonlinear_session")):
        shutil.copy2(source, workers / source.name)
    (workers / VM.name).symlink_to(local / VM.name)
    (workers / LOG_PRECISION.name).symlink_to(local / LOG_PRECISION.name)
    return local


def role_popen(reader, local, popen, command, *args, **kwargs):
    argv = list(map(str, command))
    offset = argv.index("--") + 1 if argv[0] == "/usr/bin/time" else 0
    native = argv[offset:]
    env = {**replay_env(), **(kwargs.pop("env", None) or {})}
    env.update(BENCHMARK_REPLAY_ONLY="YES", PRIME_EXECUTION_MODE="benchmark-replay",
               LD_LIBRARY_PATH=str(VM.parent))
    binary = Path(native[0]).name
    if binary == VM.name:
        rank = int(native[native.index("-p") + 1])
        if rank not in (0, 1) or "-F" not in argv:
            raise RuntimeError("Unexpected replay VM arguments")
        material = Path(kwargs["cwd"]) / "Player-Data/2-DR-128"
        reader.install(material, rank, opening_timeout=900)
        argv[argv.index("-F")] = "-f"
        argv[offset] = str(local / VM.name)
        env.update(LD_LIBRARY_PATH=str(local), LD_PRELOAD=str(local / LOG_PRECISION.name))
    return popen(argv, *args, **kwargs, env=env)


def timed(path, command):
    return ["/usr/bin/time", "-v", "-o", str(path), "--", *map(str, command)]


def process_usage(path):
    text = path.read_text()
    cpu = sum(float(value) for value in re.findall(r"(?:User|System) time \(seconds\): ([\d.]+)", text))
    peak = int(re.search(r"Maximum resident set size \(kbytes\): (\d+)", text)[1]) * 1024
    return cpu, peak


def record_usage(usage, role, path):
    cpu, peak = process_usage(path)
    usage[role]["cpu_s"] += cpu
    usage[role]["peak_rss_bytes"] = max(usage[role]["peak_rss_bytes"], peak)


def layer_timing(output, commit):
    apc = Counter()
    worker_io = {role: Counter() for role in ROLES}
    with (output / "native_trace.jsonl").open() as trace:
        for line in trace:
            row = json.loads(line)
            if row["event"] != "APC_BATCH_DONE":
                continue
            if row["role"] == 0:
                apc["calls"] += 1
                apc["kernel_seconds"] += row["kernel_seconds"]
                apc["exchange_seconds"] += row["exchange_seconds"]
            for name in ("material_load_seconds", "weight_load_seconds", "load_wait_seconds"):
                if name in row:
                    worker_io[ROLES[row["role"]]][name] += row[name]
    return dict(engine_seconds=commit["total_wall_seconds"],
                engine_online_seconds=commit["online_prompt_wall_seconds"],
                front_ms={r["stage"]: [round(1000 * value) for value in (
                    r["stage_total_wall_seconds"], max(r["native_setup_seconds_by_role"]),
                    max(r["native_program_seconds_by_role"]))] for r in commit["front_receipts"]},
                phases=commit["phases"], cloud_apc=dict(apc), application_bytes=commit["total_sent_bytes"],
                apc_worker_io={role: dict(stats) for role, stats in worker_io.items()},
                apc_catalog_seconds=commit["apc_catalog_seconds"],
                apc_ready_seconds=max(float(row.split()[2]) for row in commit["native_role_ready"][-1]))


class ReplayVM:
    def __init__(self, reader, local, usage):
        self.reader, self.local, self.usage = reader, local, usage
        self.loopback_bytes = loopback_bytes
        self.timing = {}

    def run(self, *, directory, layer, stage, build, program, public, inputs, cost):
        canonical = self.reader.allowed / "decoder_front_norm_raw/Player-Data/2-DR-128"
        if layer != LAYERS:
            raise RuntimeError("Readout must follow all sixteen layers")
        began, sent = time.monotonic(), self.loopback_bytes()
        port = available_port(start=33820, stop=34400)
        jobs = []
        for rank, role in enumerate(ROLES):
            own = directory / role
            data = own / "Player-Data"
            data.mkdir(parents=True)
            existing_view(data / "2-DR-128", canonical)
            programs = own / "Programs"
            (programs / "Public-Input").mkdir(parents=True)
            for name in ("Bytecode", "Schedules"):
                (programs / name).symlink_to(build / "Programs" / name, target_is_directory=True)
            (programs / "Public-Input" / program).write_text("\n".join(map(str, public)) + "\n")
            signed = (value if value < 1 << 127 else value - (1 << 128) for value in inputs[role])
            (data / f"Input-P{rank}-0").write_text("\n".join(map(str, signed)) + "\n")
            command = [VM, "-p", rank, "-N", 2, "-R", 128, "-pn", port, "-h", "127.0.0.1",
                       "-v", "--direct", "-F", program]
            jobs.append((role, own, command))
        self.execute(jobs, vm=True)
        elapsed, wire = time.monotonic() - began, self.loopback_bytes() - sent
        if stage == "full_vocab":
            cloud = directory / "cloud/Player-Data/Binary-Output-P0-0"
            if (cloud.exists() and cloud.stat().st_size) or "SECURE_READOUT_DONE" not in (
                    directory / "cloud/process.log").read_text():
                raise RuntimeError("Full-vocabulary readout completion or disclosure mismatch")
        application = 0
        for role in ROLES:
            log = (directory / role / "process.log").read_text()
            application += round(float(re.search(r"Data sent = ([\d.eE+-]+) MB", log)[1]) * 1_000_000)
        self.timing[stage] = dict(seconds=elapsed, loopback_tx_bytes=wire, application_bytes=application)

    def execute(self, jobs, *, vm=False):
        processes = []
        try:
            with ExitStack() as stack:
                for role, own, command in jobs:
                    meter = own / ("vm.resource" if vm else "projection.resource")
                    log = stack.enter_context((own / ("process.log" if vm else "projection.log")).open("x"))
                    kwargs = dict(cwd=own, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    argv = timed(meter, command)
                    child = (role_popen(self.reader, self.local, subprocess.Popen, argv, **kwargs) if vm else
                             subprocess.Popen(argv, **kwargs, env=replay_env()))
                    processes.append((role, child, meter, Path(log.name)))
                for role, child, meter, log in processes:
                    if child.wait(timeout=900):
                        raise RuntimeError(f"{role} readout failed: {log.read_text(errors='replace')[-2500:]}")
                    record_usage(self.usage, role, meter)
        finally:
            for _, child, _, _ in processes:
                if child.poll() is None:
                    os.killpg(child.pid, 15)
                    child.wait(timeout=10)
            if vm:
                self.reader.close_producers()

    def project(self, directory, model):
        began = time.monotonic()
        jobs = []
        for rank, role in enumerate(ROLES):
            own = directory / role
            jobs.append((role, own, [
                sys.executable, "-B", readout.__file__, "project", model,
                own / f"Player-Data/Binary-Output-P{rank}-0", own / "logits.r128",
            ]))
        self.execute(jobs)
        logits = {role: ring_words(directory / role / "logits.r128", readout.VOCAB) for role in ROLES}
        self.timing["lm_head"] = dict(seconds=time.monotonic() - began, loopback_tx_bytes=0,
                                      application_bytes=0)
        return logits


def ring_words(path, count):
    raw = path.read_bytes()
    if len(raw) != count * 16:
        raise RuntimeError(f"Unexpected R128 length from {path.name}")
    return [int.from_bytes(raw[i:i + 16], "little") for i in range(0, len(raw), 16)]


def device(embedding, destination):
    count = LENGTH * HIDDEN
    hidden = ring_words(embedding, count)
    cloud = os.urandom(count * 16)
    edge = b"".join(((word - int.from_bytes(cloud[i*16:i*16+16], "little")) % readout.RING).to_bytes(
        16, "little") for i, word in enumerate(hidden))
    for role, share in zip(ROLES, (cloud, edge), strict=True):
        own = destination / role
        own.mkdir(parents=True)
        with (own / "hidden.bin").open("xb") as output:
            output.write(share)


@contextmanager
def workspace():
    # Short Linux paths keep the native text command ABI independent of the
    # release location. DrvFS cannot host the material FIFOs.
    with TemporaryDirectory(prefix="moeclipse-", dir="/tmp") as directory:
        work = Path(directory)
        subprocess.run(["mount", "-t", "tmpfs", "-o", "size=512m,mode=0700", "tmpfs", work], check=True)
        try:
            yield work
        finally:
            subprocess.run(["umount", work], check=True)


def run(resources, network, show_result, *, run_root=None, show_metrics=None):
    from fast_replay import ReplayCatalogs, run_layer

    preparation_started = time.monotonic()
    resources.check_paths()
    model_identity(resources.model, resources.adapter)
    model = readout.PublicModel(resources.model)
    if any(not (BIN / worker).is_file() for worker in (*LINEAR_WORKERS, "nonlinear_session",
                                                        VM.name, "libSPDZ.so", LOG_PRECISION.name)):
        raise RuntimeError("Missing release workers built from the verified five-token runtime")
    builds = PROGRAMS
    costs = readout.load_stages(builds)
    loopback_bytes()
    base = run_root if run_root is not None else HERE / "runs"
    if base.is_symlink():
        raise RuntimeError("The run directory must be inside release")
    out = base / ("replay-" + uuid.uuid4().hex[:12])
    out.mkdir(parents=True)
    usage = {role: dict(cpu_s=0.0, peak_rss_bytes=0) for role in (*ROLES, "device")}
    with workspace() as work:
        reader = MaterialReader(work, resources.semi2k)
        staging_started = time.monotonic()
        local = stage_runtime(work)
        staging_seconds = time.monotonic() - staging_started
        catalogs = ReplayCatalogs(resources, local, model)
        embedding, layers = local_public_inputs(model, work / "public", tokens=PROMPT_IDS)
        preparation = time.monotonic() - preparation_started
        print("MoEclipse benchmark replay | OLMoE-1B-7B | 16 layers | 64 experts | Top-8 | rank 8"
              " | ring 2^128 | f=20 | APC and RSPE", flush=True)
        print("BENCHMARK_REPLAY_ONLY=YES | PRODUCTION_REUSE_SAFE=NO | " + network["name"], flush=True)
        print(f"Input  {PROMPT} | {LENGTH} tokens", flush=True)
        first = work / "device-shares"
        began, sent = time.monotonic(), loopback_bytes()
        meter = out / "device.resource"
        subprocess.run(timed(meter, [sys.executable, "-B", __file__, "device", embedding, first]), check=True)
        record_usage(usage, "device", meter)
        prior = {role: first / role / "hidden.bin" for role in ROLES}
        device_bytes = sum(path.stat().st_size for path in prior.values())
        warm_started = time.monotonic()
        routes, routing_sha256, timings = [], [], []
        for index, public in enumerate(layers):
            layer_started, layer_sent = time.monotonic(), loopback_bytes()
            inputs, output = work / "inputs", work / f"layer-{index:02}"
            inputs.mkdir()
            save(inputs / "request.json", dict(length=LENGTH, layer=index, prefix_length=0))
            save(inputs / "public.json", public)
            for role in ROLES:
                (inputs / role).mkdir()
                (inputs / role / "hidden.bin").symlink_to(prior[role])
            print(f"Layer {index+1:02}/{LAYERS} running", flush=True)
            def launch(command, **kwargs):
                return role_popen(reader, local, subprocess.Popen, command, **kwargs)

            try:
                commit = run_layer(local, resources, catalogs, inputs, output, launch, usage, record_usage)
            finally:
                reader.close_producers()
            if not (commit["committed"] and commit["full_secure_layer_executed"] and commit["layer"] == index
                    and commit["BENCHMARK_REPLAY_ONLY"]):
                raise RuntimeError("Layer execution did not commit")
            timing = layer_timing(output, commit)
            plan = load(output / "plan.json")
            histogram = Counter(row["expert_id"] for row in plan["rows"])
            if sum(histogram.values()) != LENGTH * 8:
                raise RuntimeError("Live router did not produce the complete Top-8 map")
            routes.append(dict(sorted(histogram.items())))
            routing_sha256.append(hashlib.sha256(json.dumps(plan["original_top8"]).encode()).hexdigest())
            shares = work / "next-shares"
            shares.mkdir()
            for role in ROLES:
                (shares / role).mkdir()
                shutil.move(output / role / "hidden_output.bin", shares / role / "hidden.bin")
            shutil.rmtree(inputs)
            shutil.rmtree(first)
            shares.rename(first)
            shutil.rmtree(output)
            timing.update(seconds=time.monotonic() - layer_started,
                          loopback_tx_bytes=loopback_bytes() - layer_sent)
            timings.append(timing)
            print(f"Layer {index+1:02}/{LAYERS} complete ({timing['seconds']:.3f} s) | "
                  + " ".join(f"{expert}x{n}" for expert, n in sorted(histogram.items())), flush=True)
            save(out / "progress.json", dict(completed_layers=len(routes), routes=routes))
        vm = ReplayVM(reader, local, usage)
        print("Full-vocabulary secure readout (50304 tokens)", flush=True)
        token = readout.run(vm, work / "readout", model, builds, costs,
                            {role: ring_words(path, LENGTH * HIDDEN) for role, path in prior.items()},
                            vm.project)
        end, protocol_bytes = time.monotonic(), loopback_bytes() - sent
        seconds = end - began
        application = sum(row["application_bytes"] for row in [*timings, *vm.timing.values()])
        result = dict(benchmark_replay=True, production_reuse_safe=False, network=network,
                      generated_materials=0, tokens=LENGTH, layers=LAYERS,
                      prompt=PROMPT, input_token_ids=PROMPT_IDS,
                      layer_engine="offline_audited", peak_rss_scope="peak individual role process RSS",
                      routes=routes, routing_sha256=routing_sha256, token_id=token,
                      vocabulary=readout.VOCAB, online_seconds=seconds,
                      warm_online_seconds=end - warm_started, pre_online_seconds=preparation,
                      linux_cold_to_secure_answer_seconds=end - preparation_started,
                      vm_code_staging_seconds=staging_seconds,
                      device_share_seconds=warm_started - began, layer_timings=timings,
                      front_ms_columns=["wall", "vm_setup", "vm_program"], readout_timings=vm.timing,
                      cloud_edge_loopback_tx_bytes=protocol_bytes, device_input_share_bytes=device_bytes,
                      cloud_edge_protocol_application_bytes=application,
                      application_bytes_scope="Native protocol sends; excludes TCP headers and VM setup handshakes",
                      result_bytes=8, resources=usage)
        save(out / "result.json", result)
        show_result(token)
        if show_metrics is None:
            print(f"Online latency {seconds:.3f} s", flush=True)
            print(f"Communication {protocol_bytes:,} Cloud/Edge loopback bytes (including headers) | "
                  f"{device_bytes:,} Device local share bytes | 8 result bytes", flush=True)
        else:
            show_metrics(result)
        for role, value in usage.items():
            print(f"{role.title()} CPU {value['cpu_s']:.2f} s | peak RSS "
                  f"{value['peak_rss_bytes'] / (1 << 20):.1f} MiB", flush=True)
        print(f"Result {out / 'result.json'}", flush=True)
    (out / "device.resource").unlink()
    (out / "progress.json").unlink()


if __name__ == "__main__":
    if sys.argv[1] == "device":
        device(*map(Path, sys.argv[2:]))
