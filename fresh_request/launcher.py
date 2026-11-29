"""Separate static initialization, fresh preparation and secure inference."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import uuid

from formal_stage4.common import ROOT, load, write_json

from .online_fresh_request import run
from .prepare_fresh_request import BatchCatalog, existing_plan, linear_deficits, prepare, required_scopes
from .protocol import network_bytes
from .readout_budget import finite_readout_costs
from .static_cache import init, read_cache
from .stock import inventory, locked, opened, reclaim_consumed, select_mask


def create_output(path):
    path = path.resolve()
    path.mkdir(parents=True)
    return path


def launch(args):
    if sys.platform != "linux":
        raise RuntimeError("Run Full Reproduction in the validated WSL 2 Ubuntu environment")
    if not args.isolated:
        command = ["unshare", "--user", "--map-root-user", "--mount", "--net", "--",
                   sys.executable, "-B", str(ROOT / "demo.py"), *args.command, "--isolated"]
        os.execvp(command[0], command)
    subprocess.run(["ip", "link", "set", "lo", "up"], check=True)
    network_bytes()
    os.umask(0o077)
    print("MoEclipse Full Reproduction | OLMoE-1B-7B | 16 layers | 64 experts | Top-8 | rank 8", flush=True)
    create = args.phase == "init"
    public_only = (args.reuse_tensors is not None if create else
                   load(args.cache.resolve() / "static.json")["external_tensors"] is not None)
    with locked(args.cache, create=create, private=not public_only) as cache:
        if create:
            with TemporaryDirectory(prefix="moeclipse-init-", dir="/dev/shm") as work:
                init(cache, args.model.resolve(strict=True), args.adapter.resolve(strict=True),
                     args.factor_dir, args.reuse_tensors, Path(work))
            return 0
        static = read_cache(cache)
        static["costs"] = finite_readout_costs(static["costs"])
        output = create_output(args.output)
        try:
            collecting = args.phase == "prepare"
            resolved_stock = args.stock.resolve()
            if resolved_stock == cache or resolved_stock.is_relative_to(cache) or \
                    resolved_stock.is_relative_to("/dev/shm") or resolved_stock.is_relative_to("/mnt"):
                raise RuntimeError("Use a separate persistent stock directory on the WSL Linux filesystem")
            with locked(resolved_stock, create=collecting) as stock, \
                    opened(stock, static["compatibility"], create=collecting) as (ledger, book):
                if collecting:
                    prepare(stock, ledger, book, static["budgets"], static["costs"], output)
                else:
                    online(cache, static, stock, ledger, book, output)
        except Exception as error:
            write_json(output / "failure.json", {"stage": args.phase, "type": type(error).__name__,
                                                "detail": str(error)})
            raise
    return 0


def online(cache, static, stock, ledger, book, output):
    ready = load(stock / "ready.json")
    stocks = inventory(ledger)
    needed = required_scopes(static["budgets"], static["costs"])
    slices = existing_plan(stocks, needed, ready["scopes"])
    mask = select_mask(book)
    if slices is None or mask is None or linear_deficits(stocks):
        raise RuntimeError("Fresh stock is incomplete. Run full-reproduction prepare first.")
    with TemporaryDirectory(prefix="moeclipse-online-", dir="/dev/shm") as temp:
        catalog = BatchCatalog(ledger, uuid.uuid4().hex, stocks, slices)
        result = run(Path(temp), catalog, ready["report"], static["budgets"], static["costs"],
                     output, cache=cache, book=book, mask_id=mask["id"])
        write_json(output / "result.json", result)
    reclaim_consumed(stock, ledger, book)
