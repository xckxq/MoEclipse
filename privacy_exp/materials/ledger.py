"""Public paired metadata only. Burn-before-read survives process crashes.

One coordinator transaction reserves BOTH roles. An incomplete claim is burned,
never returned to inventory. Full request replay requires new intervals. SQLite
must live on a local filesystem; restoring an old DB is outside this threat model.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time
import uuid

ROLES = ('cloud', 'edge')


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def process_identity(pid=None):
    pid = os.getpid() if pid is None else pid
    if os.name == 'nt':
        from ctypes import wintypes as w
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = (w.DWORD, w.BOOL, w.DWORD)
        kernel.OpenProcess.restype = w.HANDLE
        kernel.GetProcessTimes.argtypes = (w.HANDLE, ctypes.c_void_p, ctypes.c_void_p,
                                          ctypes.c_void_p, ctypes.c_void_p)
        kernel.GetExitCodeProcess.argtypes = (w.HANDLE, ctypes.POINTER(w.DWORD))
        kernel.CloseHandle.argtypes = (w.HANDLE,)
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            error = ctypes.get_last_error()
            if error in (87, 1168):
                return None
            raise RuntimeError('cannot prove old reader exited: Windows error ' + str(error))
        try:
            code = w.DWORD()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                raise RuntimeError('cannot query process liveness')
            if code.value != 259:
                return None
            times = [ctypes.c_uint64() for _ in range(4)]
            if not kernel.GetProcessTimes(handle, *(ctypes.byref(v) for v in times)):
                raise RuntimeError('cannot query process identity')
            return str(pid) + ':' + str(times[0].value)
        finally:
            kernel.CloseHandle(handle)
    try:
        raw = Path('/proc/' + str(pid) + '/stat').read_text()
        fields = raw.rsplit(') ', 1)[1].split()
        if fields[0] == 'Z':
            return None
        return str(pid) + ':' + fields[19]
    except FileNotFoundError:
        return None


def file_identity(path):
    stat = Path(path).stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]


def payload_identity(spec):
    path = Path(spec['path']).resolve(strict=True)
    width, offset, count = spec['record_bytes'], spec['header_bytes'], spec['count']
    if any(type(n) is not int for n in (width, offset, count)) or width < 1 or offset < 0 or count < 1:
        raise ValueError('invalid material dimensions')
    before = file_identity(path)
    if before[2] != offset + count * width:
        raise ValueError('material file size mismatch')
    sha = hashlib.sha256()
    with path.open('rb') as source:
        source.seek(offset)  # Initial authorized range only; never wraps.
        while block := source.read(1 << 20):
            sha.update(block)
    if before != file_identity(path):
        raise ValueError('material changed during registration')
    return dict(spec, path=str(path), identity=before, payload_sha256=sha.hexdigest())


class Ledger:
    def __init__(self, path, *, fixture_mode=False):
        self.path = Path(path)
        self.fixture_mode = fixture_mode
        self.db = sqlite3.connect(self.path, timeout=20, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA foreign_keys=ON')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('PRAGMA journal_mode=DELETE')
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS materials(
          id TEXT PRIMARY KEY, generation_id TEXT NOT NULL, primitive TEXT NOT NULL,
          content_identity TEXT UNIQUE NOT NULL, count INTEGER NOT NULL,
          allocated INTEGER NOT NULL DEFAULT 0, sources TEXT NOT NULL, origin TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS allocations(
          id TEXT PRIMARY KEY, material_id TEXT NOT NULL REFERENCES materials(id),
          request_id TEXT NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL,
          cursor INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS claims(
          id TEXT PRIMARY KEY, allocation_id TEXT NOT NULL REFERENCES allocations(id),
          start INTEGER NOT NULL, end INTEGER NOT NULL, state TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS deliveries(
          claim_id TEXT NOT NULL REFERENCES claims(id), role TEXT NOT NULL,
          attempted INTEGER NOT NULL, delivered INTEGER NOT NULL DEFAULT 0,
          acknowledged INTEGER NOT NULL DEFAULT 0, proof TEXT,
          PRIMARY KEY(claim_id,role));
        CREATE TABLE IF NOT EXISTS readers(
          allocation_id TEXT NOT NULL, role TEXT NOT NULL, nonce TEXT NOT NULL,
          pid INTEGER NOT NULL, identity TEXT NOT NULL, PRIMARY KEY(allocation_id,role));
        CREATE TABLE IF NOT EXISTS events(
          seq INTEGER PRIMARY KEY, body TEXT NOT NULL, previous TEXT NOT NULL, hash TEXT NOT NULL);
        ''')

    def close(self):
        self.db.close()

    @contextmanager
    def transaction(self):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            yield
            self.db.execute('COMMIT')
        except BaseException:
            # SQLite can automatically roll back a failed I/O transaction.
            # Preserve its original error instead of masking it with a second
            # "no transaction is active" error; never retry the burned grant.
            if self.db.in_transaction:
                self.db.execute('ROLLBACK')
            raise

    def event(self, kind, **fields):
        last = self.db.execute('SELECT hash FROM events ORDER BY seq DESC LIMIT 1').fetchone()
        previous = last[0] if last else '0' * 64
        body = canonical(dict(kind=kind, unix_ns=time.time_ns(), **fields))
        digest = hashlib.sha256((previous + body).encode()).hexdigest()
        self.db.execute('INSERT INTO events(body,previous,hash) VALUES(?,?,?)', (body, previous, digest))

    def register_pair(self, *, generation_id, primitive, sources, origin):
        # Fresh formal generation needs an audited generator admission path.
        # This release deliberately cannot relabel a historical pool as fresh.
        if origin != 'SYNTHETIC_TEST' or not self.fixture_mode:
            raise RuntimeError('FORMAL_ADMISSION_DISABLED: verified fresh generator receipt required')
        if set(sources) != set(ROLES) or not generation_id or not primitive:
            raise ValueError('incomplete material identity')
        checked = {role: payload_identity(sources[role]) for role in ROLES}
        count = checked['cloud']['count']
        if count != checked['edge']['count']:
            raise ValueError('paired record counts differ')
        # Exclude filenames, headers, generation labels and request IDs: copies
        # cannot acquire a new identity by renaming or changing those fields.
        identity = hashlib.sha256(canonical([
            [checked[r]['payload_sha256'], checked[r]['record_bytes'], count] for r in ROLES
        ]).encode()).hexdigest()
        mid = 'pair_' + identity
        with self.transaction():
            self.db.execute('INSERT INTO materials(id,generation_id,primitive,content_identity,count,sources,origin) VALUES(?,?,?,?,?,?,?)',
                            (mid, generation_id, primitive, identity, count, canonical(checked), origin))
            self.event('REGISTER', material_id=mid, generation_id=generation_id, primitive=primitive,
                       count=count, content_identity=identity, origin=origin)
        return mid

    def allocate(self, material_id, request_id, count):
        if type(count) is not int or count < 1 or not request_id:
            raise ValueError('invalid allocation')
        with self.transaction():
            row = self.db.execute('SELECT * FROM materials WHERE id=?', (material_id,)).fetchone()
            if row is None:
                raise KeyError(material_id)
            start, end = row['allocated'], row['allocated'] + count
            if end > row['count']:
                raise EOFError('MATERIAL_EXHAUSTED: allocation refused')
            aid = uuid.uuid4().hex
            self.db.execute('UPDATE materials SET allocated=? WHERE id=?', (end, material_id))
            self.db.execute('INSERT INTO allocations VALUES(?,?,?,?,?,?)',
                            (aid, material_id, request_id, start, end, start))
            self.event('ALLOCATE', allocation_id=aid, material_id=material_id,
                       generation_id=row['generation_id'], request_id=request_id, start=start, end=end)
        return aid

    def info(self, allocation_id):
        row = self.db.execute('''SELECT a.*,m.sources,m.generation_id,m.primitive,m.origin
            FROM allocations a JOIN materials m ON m.id=a.material_id WHERE a.id=?''', (allocation_id,)).fetchone()
        if row is None:
            raise KeyError(allocation_id)
        return dict(row)

    def claim(self, allocation_id, count):
        if type(count) is not int or count < 1:
            raise ValueError('invalid claim count')
        with self.transaction():
            row = self.info(allocation_id)
            if self.db.execute("SELECT 1 FROM claims WHERE allocation_id=? AND state='CLAIMED'", (allocation_id,)).fetchone():
                raise RuntimeError('unacknowledged paired claim; recover explicitly after old readers exit')
            start, end = row['cursor'], row['cursor'] + count
            if end > row['end']:
                raise EOFError('MATERIAL_EXHAUSTED: no wraparound')
            cid = uuid.uuid4().hex
            self.db.execute('UPDATE allocations SET cursor=? WHERE id=?', (end, allocation_id))
            self.db.execute('INSERT INTO claims VALUES(?,?,?,?,?)', (cid, allocation_id, start, end, 'CLAIMED'))
            self.event('BURN_BEFORE_READ', claim_id=cid, allocation_id=allocation_id,
                       request_id=row['request_id'], generation_id=row['generation_id'],
                       material_id=row['material_id'], start=start, end=end, records=end-start)
        return cid

    def attach(self, allocation_id, role):
        if role not in ROLES:
            raise ValueError(role)
        self.info(allocation_id)
        with self.transaction():
            old = self.db.execute('SELECT * FROM readers WHERE allocation_id=? AND role=?', (allocation_id, role)).fetchone()
            if old is not None:
                if process_identity(old['pid']) == old['identity']:
                    raise RuntimeError('reader still alive; cannot steal/restart its material interval')
                # Explicit recovery must burn any in-flight pair before reuse.
                raise RuntimeError('dead reader found: explicit recovery required')
            nonce = uuid.uuid4().hex
            self.db.execute('INSERT INTO readers VALUES(?,?,?,?,?)',
                            (allocation_id, role, nonce, os.getpid(), process_identity()))
        return nonce

    def check_reader(self, allocation_id, role, nonce):
        row = self.db.execute('SELECT * FROM readers WHERE allocation_id=? AND role=?', (allocation_id, role)).fetchone()
        if row is None or row['nonce'] != nonce or row['identity'] != process_identity():
            raise RuntimeError('stale or foreign reader')

    def detach(self, allocation_id, role, nonce):
        with self.transaction():
            self.check_reader(allocation_id, role, nonce)
            self.db.execute('DELETE FROM readers WHERE allocation_id=? AND role=?', (allocation_id, role))

    def claim_info(self, claim_id):
        row = self.db.execute('SELECT * FROM claims WHERE id=?', (claim_id,)).fetchone()
        if row is None:
            raise KeyError(claim_id)
        return dict(row)

    def begin_delivery(self, claim_id, allocation_id, role, nonce):
        with self.transaction():
            self.check_reader(allocation_id, role, nonce)
            claim = self.claim_info(claim_id)
            if claim['allocation_id'] != allocation_id or claim['state'] != 'CLAIMED':
                raise RuntimeError('claim ownership/state mismatch')
            self.db.execute('INSERT INTO deliveries(claim_id,role,attempted) VALUES(?,?,1)', (claim_id, role))
            self.event('DELIVERY_ATTEMPT', claim_id=claim_id, role=role)
        return claim

    def delivered(self, claim_id, role, amount):
        with self.transaction():
            claim = self.claim_info(claim_id)
            row = self.db.execute('SELECT * FROM deliveries WHERE claim_id=? AND role=?', (claim_id, role)).fetchone()
            if claim['state'] != 'CLAIMED' or row is None or amount < row['delivered'] or amount > claim['end']-claim['start']:
                raise RuntimeError('invalid delivery progress')
            self.db.execute('UPDATE deliveries SET delivered=? WHERE claim_id=? AND role=?', (amount, claim_id, role))

    def acknowledge(self, claim_id, role, nonce, proof):
        with self.transaction():
            claim = self.claim_info(claim_id)
            self.check_reader(claim['allocation_id'], role, nonce)
            row = self.db.execute('SELECT * FROM deliveries WHERE claim_id=? AND role=?', (claim_id, role)).fetchone()
            if (claim['state'] != 'CLAIMED' or row is None or row['acknowledged']
                    or row['delivered'] != claim['end']-claim['start'] or not proof):
                raise RuntimeError('cannot ACK incomplete/replayed consumption')
            self.db.execute('UPDATE deliveries SET acknowledged=1,proof=? WHERE claim_id=? AND role=?', (proof, claim_id, role))
            self.event('ROLE_ACK', claim_id=claim_id, role=role, records=row['delivered'], proof=proof)
            all_rows = self.db.execute('SELECT * FROM deliveries WHERE claim_id=?', (claim_id,)).fetchall()
            if len(all_rows) == 2 and all(r['acknowledged'] for r in all_rows):
                if all_rows[0]['proof'] != all_rows[1]['proof']:
                    raise RuntimeError('paired protocol checkpoint mismatch')
                self.db.execute("UPDATE claims SET state='ACKED' WHERE id=?", (claim_id,))
                self.event('PAIR_ACK', claim_id=claim_id, start=claim['start'], end=claim['end'])

    def recover(self, allocation_id):
        with self.transaction():
            owners = self.db.execute('SELECT * FROM readers WHERE allocation_id=?', (allocation_id,)).fetchall()
            for owner in owners:
                if process_identity(owner['pid']) == owner['identity']:
                    raise RuntimeError('recovery refused: old reader is still alive')
            self.db.execute('DELETE FROM readers WHERE allocation_id=?', (allocation_id,))
            rows = self.db.execute("SELECT * FROM claims WHERE allocation_id=? AND state='CLAIMED'", (allocation_id,)).fetchall()
            for row in rows:
                self.db.execute("UPDATE claims SET state='QUARANTINED' WHERE id=?", (row['id'],))
                self.event('CRASH_QUARANTINE', claim_id=row['id'], start=row['start'], end=row['end'],
                           disposition='both roles permanently burned; actual consumption may differ')
        return [dict(row) for row in rows]

    def report(self):
        previous = '0' * 64
        for row in self.db.execute('SELECT * FROM events ORDER BY seq'):
            if row['previous'] != previous or hashlib.sha256((previous+row['body']).encode()).hexdigest() != row['hash']:
                raise RuntimeError('ledger hash-chain corruption')
            previous = row['hash']
        claims = []
        for row in self.db.execute('SELECT * FROM claims ORDER BY rowid'):
            item = dict(row)
            allocation = self.info(row['allocation_id'])
            item.update({k: allocation[k] for k in ('request_id','material_id','generation_id','primitive')})
            item['roles'] = [dict(r) for r in self.db.execute('SELECT * FROM deliveries WHERE claim_id=? ORDER BY role', (row['id'],))]
            for role in item['roles']:
                spec = json.loads(allocation['sources'])[role['role']]
                role['start_byte'] = spec['header_bytes'] + row['start'] * spec['record_bytes']
                role['end_byte'] = spec['header_bytes'] + row['end'] * spec['record_bytes']
                role['delivered_bytes'] = role['delivered'] * spec['record_bytes']
            claims.append(item)
        return dict(claims=claims, hash_chain_valid=True,
                    allocated=[dict(r) for r in self.db.execute('SELECT * FROM allocations')],
                    formal_admission_enabled=False)
