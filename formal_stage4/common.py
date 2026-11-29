import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

from privacy_exp.production.apc_role import canonical, isolate


PRIVACY = ROOT / "privacy_exp"
ROLES = ("cloud", "edge")
PRIMES = (4398046150657, 4398045708289, 4398045511681, 4398045380609)
COEFFICIENT_MODULI = (8796092858369, 8796092792833, 17592186028033, 17592185438209, 17592184717313)
BFV_PACKING = 4
INPUT, OUTPUT, RANK = 2048, 1024, 8
MASK = (1 << 128) - 1
W0_CONSUMER = PRIVACY / "build/fresh_linear/fresh_w0"
APC_CONSUMER = PRIVACY / "build/fresh_linear/fresh_apc"
FIXTURE = "FRESH_COMPONENT_TEST"
FORMAL = "FORMAL_FRESH"
SYSTEM = ("/usr", "/lib", "/lib64", "/etc/ld.so.cache", "/dev/urandom", "/dev/null")


def sha(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as target:
        target.write(canonical(value) + "\n")
        target.flush()
        os.fsync(target.fileno())


def other(role):
    return ROLES[1 - ROLES.index(role)]


def deny_paths(paths):
    for path in paths:
        try:
            fd = os.open(path, os.O_RDONLY)
        except PermissionError:
            continue
        os.close(fd)
        raise RuntimeError("ROLE_PATH_ACCESS_NOT_DENIED")


def path_identity(stat):
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]


def experiment_scratch(path):
    return path.parent == Path("/dev/shm") and path.name.startswith("moeclipse-reproduction-")
