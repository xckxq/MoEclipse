"""Reuse the frozen receipt policy and ledger with isolated source inspection."""

import hashlib
import hmac
import json
import os
from pathlib import Path
import subprocess
import sys

from .common import FIXTURE, FORMAL, ROLES, ROOT, SYSTEM, deny_paths, isolate, load, path_identity, sha
from privacy_exp.materials.admission import Producer, ReceiptVerifier, VerifiedFreshLedger
from privacy_exp.materials.codec import inspect_u8


def inspect_source(spec, role, peers):
    path = Path(spec["path"])
    if path.parent.name != role or path.is_symlink() or path.resolve(strict=True) != path:
        raise RuntimeError("OWN_ROLE_SOURCE_REQUIRED")
    width, header, count = (spec[name] for name in ("record_bytes", "header_bytes", "count"))
    if any(type(n) is not int for n in (width, header, count)) or width < 1 or count < 1 or not 0 <= header <= 65536:
        raise RuntimeError("ROLE_SOURCE_DIMENSIONS")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as source:
        identity = path_identity(os.fstat(source.fileno()))
        if identity[2] != header + count * width:
            raise RuntimeError("ROLE_SOURCE_LENGTH")
        # KKOT's frozen decoder authenticates the unsigned 8-bit layout.
        meta = inspect_u8(path)["metadata"] if header else None
        isolate(SYSTEM, [])
        deny_paths(peers)
        full = hashlib.sha256()
        payload = hashlib.sha256()
        head = source.read(header)
        if len(head) != header:
            raise RuntimeError("ROLE_SOURCE_HEADER")
        full.update(head)
        for block in iter(lambda: source.read(65536), b""):
            full.update(block)
            payload.update(block)
        if identity != path_identity(os.fstat(source.fileno())):
            raise RuntimeError("ROLE_SOURCE_CHANGED")
    return {"source": dict(spec, identity=identity, payload_sha256=payload.hexdigest()),
            "file_sha256": full.hexdigest(), "metadata": meta, "read_bytes": identity[2]}


class ScopedVerifier(ReceiptVerifier):
    def __init__(self, producers, requirements, root, *, fixture_mode, review=None):
        if not fixture_mode and (not isinstance(review, ReviewedProducer) or review.root != Path(root).resolve()):
            raise RuntimeError("FORMAL_VERIFIER_REQUIRES_REVIEWED_ROOT")
        super().__init__(producers, requirements, fixture_mode=fixture_mode,
                         formal_generation_authorized=not fixture_mode)
        self.root = Path(root).resolve(strict=True)

    def validate(self, receipts, *, verify_files=True):
        checked = super().validate(receipts, verify_files=False)
        if not verify_files:
            return checked
        self.last_source_read_bytes = 0
        paths = {role: Path(receipt["body"]["source"]["path"]) for role, receipt in receipts.items()}
        origin = FIXTURE if self.fixture_mode else FORMAL
        for role, receipt in receipts.items():
            body = receipt["body"]
            path = paths[role]
            scope = self.root / f"{origin}_{body['fresh_session_id']}" / role
            if body["origin"] != origin or path.parent != scope or path.resolve(strict=True) != path:
                raise RuntimeError("ROLE_SOURCE_OUTSIDE_REVIEWED_SCOPE")
            spec = body["source"]
            inspected = subprocess.check_output(
                [sys.executable, "-B", "-m", "formal_stage4.admission", "inspect",
                 json.dumps({"spec": spec, "role": role,
                             "peers": [str(p) for r, p in paths.items() if r != role]})],
                cwd=ROOT, timeout=45, text=True)
            actual = json.loads(inspected)
            if (actual["source"]["payload_sha256"] != body["payload_sha256"]
                    or actual["file_sha256"] != body["file_sha256"]):
                raise RuntimeError("ADMISSION_FILE_HASH_MISMATCH")
            if body["primitive"] in ("KKOT8", "KKOT16"):
                metadata = actual["metadata"]
                if (metadata["role"] != role or metadata["origin"] != origin
                        or metadata["arity"] != int(body["primitive"][4:])
                        or metadata["generation_id"] != body["generation_id"]):
                    raise RuntimeError("ADMISSION_KKOT_HEADER_MISMATCH")
            elif spec["header_bytes"] != 0:
                raise RuntimeError("UNEXPECTED_ROLE_SOURCE_HEADER")
            checked[role] = actual["source"]
            self.last_source_read_bytes += actual["read_bytes"]
        return checked


class ReviewedProducer:
    """Load a separate trust decision pinned by its reviewer's supplied SHA-256."""

    def __init__(self, document, review_sha256):
        if len(review_sha256) != 64 or not hmac.compare_digest(sha(document), review_sha256):
            raise RuntimeError("INDEPENDENT_PRODUCER_REVIEW_SHA256_REQUIRED")
        self.policy = load(document)
        if self.policy["formal_reviewed"] is not True or self.policy["validation_scope"] != "CORRELATION_AND_FRESHNESS":
            raise RuntimeError("FORMAL_PRODUCER_REVIEW_REQUIRED")
        self.root = Path(self.policy["source_root"]).resolve(strict=True)
        permitted = ROOT / "formal_materials"
        if not self.root.is_relative_to(permitted) or self.root == permitted:
            raise RuntimeError("FORMAL_STORAGE_SCOPE")
        identities = set(self.policy["identities"])
        self.roles = ("user",) if identities == {"user"} else ROLES
        if identities != set(self.roles):
            raise RuntimeError("REVIEWED_ROLE_IDENTITIES_REQUIRED")
        primitives = set(self.policy["allowed_primitives"])
        if ("InputSharing_random_words" in primitives) != (self.roles == ("user",)) or (
                self.roles == ("user",) and primitives != {"InputSharing_random_words"}):
            raise RuntimeError("USER_AND_PAIRED_PRODUCER_SCOPES_MUST_BE_SEPARATE")
        role_ids = [self.role_identity(role) for role in self.roles]
        if len({item[0] for item in role_ids}) != len(role_ids) or len({item[1] for item in role_ids}) != len(role_ids):
            raise RuntimeError("DISTINCT_ROLE_SIGNING_IDENTITIES_REQUIRED")

    def role_identity(self, role):
        spec = self.policy["identities"][role]
        path = Path(spec["key_path"])
        if (path.parent.name != role or path.resolve(strict=True) != path
                or path.is_relative_to(self.root) or not spec["producer_id"]):
            raise RuntimeError("PRIVATE_REVIEWED_SIGNING_KEY_SCOPE")
        return spec["producer_id"], path

    def require_scope(self, path, primitive, source_sha256, binary_sha256):
        if (path != self.root or primitive not in self.policy["allowed_primitives"]
                or source_sha256 != self.policy["source_sha256"]
                or binary_sha256 != self.policy["binary_sha256"]):
            raise RuntimeError("EXACT_REVIEWED_PRODUCER_SCOPE_REQUIRED")

    def verifier(self, requirements):
        producers = {}
        for role in self.roles:
            identity, key = self.role_identity(role)
            secret = key.read_bytes()
            if len(secret) < 32 or any(hmac.compare_digest(secret, item.key) for item in producers.values()):
                raise RuntimeError("DISTINCT_STRONG_ROLE_SIGNING_KEYS_REQUIRED")
            producers[identity] = Producer(role, secret, self.policy["binary_sha256"],
                                           self.policy["source_sha256"], formal_reviewed=True, test_only=False)
        allowed = {primitive: requirements[primitive] for primitive in self.policy["allowed_primitives"]}
        return ScopedVerifier(producers, allowed, self.root, fixture_mode=False, review=self)


def fixture_registry(result):
    return {identity: Producer(role, key, result["binary_sha256"], result["source_sha256"])
            for identity, (role, key) in result.pop("fixture_producers").items()}


def admit_formal(review, requirements, receipts):
    for receipt in receipts.values():
        body = receipt["body"]
        review.require_scope(review.root, body["primitive"], body["source_sha256"], body["binary_sha256"])
    ledger = VerifiedFreshLedger(review.root / "inventory.sqlite", review.verifier(requirements))
    try:
        return ledger.admit_receipts(receipts)
    finally:
        ledger.close()


if __name__ == "__main__":
    if sys.argv[1] != "inspect":
        raise SystemExit(2)
    print(json.dumps(inspect_source(**json.loads(sys.argv[2]))))
