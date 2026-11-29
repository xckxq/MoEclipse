"""Prepare the missing one-use material for one complete five-token request."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import uuid

from formal_stage4 import front, linear, nonlinear, resident_linear
from formal_stage4.common import ROLES, ROOT, load, write_json
from privacy_exp.runtime.formal_catalog import VerifiedMaterialCatalog

from .protocol import quota
from .stock import MASK_WORDS, admit, inventory, select_mask


class BatchCatalog(VerifiedMaterialCatalog):
    def __init__(self, ledger, request, stocks, slices):
        super().__init__(ledger, request, {}, fixture_mode=True)
        self.stocks = stocks
        self.slices = slices.copy()

    def parts(self, primitive, count):
        parts = []
        for description in self.stocks[primitive]:
            if count == 0:
                break
            part = min(count, description["available"])
            if part:
                parts.append(part)
                count -= part
        if count:
            raise RuntimeError(f"Missing compatible material for {primitive}")
        return parts

    def allocate(self, layer, stage, kind, count, *, qualifier=""):
        key = self.pool_key(layer, kind, qualifier)
        if qualifier:
            description = next(item for item in self.stocks[key] if item["available"] >= count)
        else:
            description, expected = self.slices.pop((layer, stage, kind))
            if count != expected:
                raise RuntimeError("Fresh request finite quota differs")
        self.pools[key] = description
        result = super().allocate(layer, stage, kind, count, qualifier=qualifier)
        if qualifier:
            description["available"] -= count
        return result


def required_scopes(budgets, costs):
    needed = {(layer, stage, kind): count for layer in range(16)
              for (stage, kind), count in quota(budgets).items()}
    for stage, entry in costs.items():
        cost = entry["cost"]
        logical = dict(triples=cost["triples"], bits=cost["bits"],
                       input0=cost["input_owners"][0], input1=cost["input_owners"][1])
        for name, count in front.physical(logical).items():
            if count:
                needed[16, stage, "Semi2k_" + name] = count
    return needed


def linear_deficits(stocks):
    deficits = []
    for layer, kind, tile in resident_linear.all_tiles(range(16)):
        key = linear.linear_scope(layer, kind, tile)[0]
        if kind == "APC":
            available = sum(item["available"] for item in stocks[key])
        else:
            available = max((item["available"] for item in stocks[key]), default=0)
        if available < 5:
            # A W0 projection always consumes one contiguous five-record grant.
            deficits.append((layer, kind, tile, 5 if kind == "W0" else 5 - available))
    return deficits


def existing_plan(stocks, needed, saved):
    if saved is None:
        return None
    pools = {item["material_id"]: (kind, item) for kind, items in stocks.items() for item in items}
    reserved = defaultdict(int)
    slices = {}
    for layer, stage, kind, count, mid in saved:
        scope = (layer, stage, kind)
        if scope in slices or needed.get(scope) != count or mid not in pools or pools[mid][0] != kind:
            return None
        reserved[mid] += count
        item = pools[mid][1]
        if reserved[mid] > item["available"]:
            return None
        slices[scope] = (item, count)
    return slices if slices.keys() == needed.keys() else None


def choose_batches(stocks, needed):
    limits = {item["material_id"]: item["available"] for items in stocks.values() for item in items}
    slices, missing = {}, defaultdict(list)
    for scope, count in sorted(needed.items(), key=lambda item: -item[1]):
        kind = scope[2]
        choices = [item for item in stocks[kind] if limits[item["material_id"]] >= count]
        if choices:
            item = min(choices, key=lambda row: limits[row["material_id"]])
            slices[scope] = (item, count)
            limits[item["material_id"]] -= count
        else:
            missing[kind].append((scope, count))
    maximum = load(nonlinear.CONFIG)["max_pool_records"]
    batches = []
    for kind, operations in missing.items():
        scopes, count = [], 0
        for scope, size in operations:
            if scopes and count + size > maximum:
                batches.append((kind, count, scopes))
                scopes, count = [], 0
            scopes.append((scope, size))
            count += size
        batches.append((kind, count, scopes))
    return slices, sorted(batches, key=lambda item: -item[1])


def prepare(stock, ledger, book, budgets, costs, out):
    began = time.monotonic()
    stocks = inventory(ledger)
    needed = required_scopes(budgets, costs)
    old = load(stock / "ready.json") if (stock / "ready.json").is_file() else None
    slices = existing_plan(stocks, needed, old["scopes"] if old else None)
    batches = []
    if slices is None:
        slices, batches = choose_batches(stocks, needed)
    tiles = linear_deficits(stocks)
    produced_bytes = dict(linear=0, nonlinear=0, user_masks=0)
    mask_seconds = 0.
    if select_mask(book) is None:
        mask_started = time.monotonic()
        mask = stock / "user" / f"{uuid.uuid4().hex}.raw"
        mask.parent.mkdir(exist_ok=True)
        subprocess.run([sys.executable, "-B", "-m", "formal_stage4.consume", "mask",
                        str(mask), str(MASK_WORDS)], cwd=ROOT, check=True, timeout=20)
        book.register_test(mask, mask.stem)
        produced_bytes["user_masks"] = mask.stat().st_size
        mask_seconds = time.monotonic() - mask_started
    received = Queue()
    nonlinear_stats = defaultdict(lambda: dict(records=0, bytes=0, worker_seconds=0., wire_bytes=0))
    linear_stats = defaultdict(lambda: dict(records=0, bytes=0))
    first = time.monotonic()

    def cpu_batch(kind, count, scopes):
        start = time.monotonic()
        result = nonlinear.produce(stock, kind, count, experiment=True, aggregate=True, stock=stock)
        received.put((result, scopes, time.monotonic() - start))

    with ExitStack() as stack:
        work = Path(stack.enter_context(TemporaryDirectory(prefix=".gpu-", dir=stock)))
        gpu, cpu = ThreadPoolExecutor(max_workers=4), ThreadPoolExecutor(max_workers=10)
        stack.callback(gpu.shutdown, cancel_futures=True)
        stack.callback(cpu.shutdown, cancel_futures=True)
        linear_jobs = [gpu.submit(resident_linear.produce_lane, work, stock, lane, tiles[lane::4], linear.pins,
                                  lambda result: received.put((result, None, None)))
                       for lane in range(min(4, len(tiles)))]
        jobs = [*linear_jobs, *(cpu.submit(cpu_batch, *batch) for batch in batches)]
        completed = set()
        for index in range(len(tiles) + len(batches)):
            while True:
                for job in jobs:
                    if job.done() and job not in completed:
                        job.result()
                        completed.add(job)
                try:
                    item, scopes, seconds = received.get(timeout=0.5)
                    break
                except Empty:
                    pass
            size = sum((Path(item["run"]) / role / "material.raw").stat().st_size for role in ROLES)
            description = admit(ledger, item)
            if scopes is None:
                produced_bytes["linear"] += size
                row = linear_stats[item["primitive"].split(":", 1)[0]]
            else:
                produced_bytes["nonlinear"] += size
                row = nonlinear_stats[item["primitive"]]
                row["worker_seconds"] += seconds
                row["wire_bytes"] += item["loopback_bytes"]
                slices.update({scope: (description, count) for scope, count in scopes})
            row["records"] += item["count"]
            row["bytes"] += size
            if (index + 1) % 265 == 0:
                print(f"Material batches and tiles admitted {index + 1}/{len(tiles) + len(batches)}", flush=True)
        for job in jobs:
            job.result()
        lanes = [job.result() for job in linear_jobs]
    phase = "initial" if old is None else ("replenishment" if any(produced_bytes.values()) else "reused")
    report = dict(PASS=True, online_started=False, phase=phase,
                  preparation_seconds=time.monotonic() - began, user_mask_seconds=mask_seconds,
                  production_and_admission_seconds=time.monotonic() - first,
                  payload_and_headers_bytes=sum(produced_bytes.values()), bytes_by_family=produced_bytes,
                  linear_tiles=len(tiles), linear_records=sum(tile[3] for tile in tiles), nonlinear_batches=len(batches),
                  gpu_lanes=lanes, linear_by_primitive=linear_stats, nonlinear_by_primitive=nonlinear_stats,
                  linear_wire_bytes=sum(sum(lane["wire"].values()) for lane in lanes),
                  nonlinear_loopback_bytes=sum(row["wire_bytes"] for row in nonlinear_stats.values()))
    saved = dict(report=report, scopes=[[*scope, count, item["material_id"]]
                                      for scope, (item, count) in slices.items()])
    pending = stock / f".ready-{uuid.uuid4().hex}.json"
    write_json(pending, saved)
    pending.replace(stock / "ready.json")
    write_json(out / "preparation.json", report)
    print(f"Fresh preparation {report['preparation_seconds']:.2f} s | "
          f"{report['payload_and_headers_bytes']:,} new bytes", flush=True)
