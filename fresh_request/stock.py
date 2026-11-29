"""Keep one authoritative local ledger for admitted material and producer pins."""

from collections import defaultdict
from contextlib import contextmanager, closing
import fcntl
import json
import os
from pathlib import Path
import stat

from formal_stage4.admission import ScopedVerifier, fixture_registry
from formal_stage4.common import FIXTURE, INPUT, ROLES, load, path_identity, write_json
from formal_stage4.front import TOKENS
from formal_stage4.linear import requirements
from privacy_exp.materials.admission import Producer, VerifiedFreshLedger
from privacy_exp.materials.user_masks import UserMaskBook


MASK_WORDS = TOKENS * INPUT


@contextmanager
def locked(directory, *, create=False, private=True):
    directory = directory.resolve()
    if create:
        directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    if private and (directory.stat().st_uid != os.getuid() or stat.S_IMODE(directory.stat().st_mode) != 0o700):
        raise RuntimeError("Use an owner-only directory on the WSL Linux filesystem")
    with (directory / ".lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield directory


@contextmanager
def opened(directory, compatibility, *, create=False):
    manifest = directory / "stock.json"
    identity = {"version": 1, "compatibility": compatibility}
    if not manifest.exists() and create:
        if any(item.name != ".lock" for item in directory.iterdir()):
            raise RuntimeError("Use an empty stock directory or an intact material ledger")
        # Initialize both books before publishing the stock identity.
        initialize = True
    elif load(manifest) == identity:
        initialize = False
    else:
        raise RuntimeError("Stock is incompatible with the static cache")
    ledger_path, user_path = directory / "request.sqlite", directory / "user.sqlite"
    if not initialize and not all(path.is_file() for path in (ledger_path, user_path)):
        raise RuntimeError("Stock ledger is missing")
    verifier = ScopedVerifier({}, requirements(), directory, fixture_mode=True)
    with closing(VerifiedFreshLedger(ledger_path, verifier)) as ledger, \
            closing(UserMaskBook(user_path, fixture_mode=True)) as book:
        if initialize:
            ledger.db.execute("CREATE TABLE producers (id TEXT PRIMARY KEY, role TEXT, key BLOB, binary TEXT, source TEXT)")
            write_json(manifest, identity)
        verifier.producers.update({row["id"]: Producer(row["role"], row["key"], row["binary"], row["source"])
                                   for row in ledger.db.execute("SELECT * FROM producers")})
        yield ledger, book


def admit(ledger, produced):
    if produced["origin"] != FIXTURE:
        raise RuntimeError("Reproduction material origin required")
    producers = fixture_registry(produced)
    for key, producer in producers.items():
        previous = ledger.verifier.producers.get(key)
        if previous is not None and previous != producer:
            raise RuntimeError("Producer identity changed within the stock")
    with ledger.transaction():
        ledger.db.executemany(
            "INSERT OR IGNORE INTO producers VALUES (?,?,?,?,?)",
            [(key, value.role, value.key, value.binary_sha256, value.source_sha256)
             for key, value in producers.items()])
    ledger.verifier.producers.update(producers)
    mid = ledger.admit_receipts(produced["receipts"])
    return pool(mid, produced["generation_id"], produced["count"])


def pool(mid, generation, available):
    return {"material_id": mid, "generation_id": generation, "available": available}


def inventory(ledger):
    eligible = defaultdict(list)
    for row in ledger.db.execute(
            "SELECT * FROM materials WHERE allocated < count AND origin=? ORDER BY rowid", (FIXTURE,)):
        ledger.admission.require(row["id"], row["primitive"], row["generation_id"])
        for spec in json.loads(row["sources"]).values():
            path = Path(spec["path"])
            if path.resolve(strict=True) != path or path_identity(path.stat()) != spec["identity"]:
                raise RuntimeError("Admitted material file identity changed")
        eligible[row["primitive"]].append(pool(row["id"], row["generation_id"], row["count"] - row["allocated"]))
    return eligible


def select_mask(book):
    row = book.db.execute(
        "SELECT id, path FROM pools WHERE origin='SYNTHETIC_TEST' AND count-cursor >= ? ORDER BY rowid LIMIT 1",
        (MASK_WORDS,)).fetchone()
    if row is not None and not Path(row["path"]).is_file():
        raise RuntimeError("Admitted user mask file is missing")
    return row


def reclaim_consumed(directory, ledger, book):
    # Keep the identities and allocation history as tombstones. A file that
    # still has an available row stays intact for a later request.
    pools = ledger.db.execute("""
        SELECT m.sources FROM materials m
        JOIN allocations a ON a.material_id=m.id
        JOIN claims c ON c.allocation_id=a.id AND c.state='ACKED'
        WHERE m.allocated=m.count AND m.origin=?
        GROUP BY m.id HAVING SUM(c.end-c.start)=m.count
    """, (FIXTURE,)).fetchall()
    for row in pools:
        for role, spec in json.loads(row["sources"]).items():
            path = Path(spec["path"])
            if role not in ROLES or path.parent.name != role or not path.is_relative_to(directory):
                raise RuntimeError("Consumed file lies outside its stock role")
            if path.is_file() and path.resolve(strict=True) == path and path_identity(path.stat()) == spec["identity"]:
                path.unlink()
    for row in book.db.execute("""
        SELECT p.path FROM pools p JOIN claims c ON c.pool=p.id AND c.state='ACKED'
        WHERE p.cursor=p.count AND p.origin='SYNTHETIC_TEST'
        GROUP BY p.id HAVING SUM(c.end-c.start)=p.count
    """):
        path = Path(row["path"])
        if path.parent == directory / "user" and path.is_file() and path.resolve(strict=True) == path:
            path.unlink()
