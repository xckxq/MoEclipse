"""User-only masks: durable burn-before-export, never exposed to Edge.

Formal admission deliberately remains disabled until a verified producer is
available. This separate ledger must not be exported as a Cloud protocol view.
"""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import uuid


def process_birth(pid):
    if os.name=='posix':
        text=Path('/proc',str(pid),'stat').read_text()
        return int(text[text.rfind(')')+2:].split()[19])
    import psutil # the already validated Windows interpreter only
    return psutil.Process(pid).create_time()


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def identity(path):
    st=Path(path).stat()
    return [st.st_size,st.st_mtime_ns,st.st_dev,st.st_ino]


class UserMaskBook:
    def __init__(self,path,*,fixture_mode=False):
        self.fixture_mode=fixture_mode
        self.db=sqlite3.connect(path,timeout=10,isolation_level=None)
        self.db.row_factory=sqlite3.Row
        self.db.execute('PRAGMA journal_mode=WAL');self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript('''
          CREATE TABLE IF NOT EXISTS pools(id TEXT PRIMARY KEY,path TEXT,identity TEXT,
            generation TEXT,count INTEGER,cursor INTEGER DEFAULT 0,origin TEXT);
          CREATE TABLE IF NOT EXISTS claims(id TEXT PRIMARY KEY,pool TEXT,request TEXT,
            start INTEGER,end INTEGER,state TEXT,pid INTEGER,birth REAL,receipt TEXT);
          CREATE UNIQUE INDEX IF NOT EXISTS one_delivery ON claims(request);
        ''')

    def register_test(self,path,generation):
        if not self.fixture_mode:raise RuntimeError('FORMAL_USER_MASK_ADMISSION_NOT_IMPLEMENTED')
        path=Path(path).resolve();before=identity(path);mid=digest(path)
        if before!=identity(path) or before[0]%16 or not before[0]:raise ValueError('immutable exact R128 masks required')
        # Content identity, rather than filename/generation, prevents duplicate admission.
        self.db.execute('INSERT INTO pools(id,path,identity,generation,count,origin) VALUES(?,?,?,?,?,?)',
            (mid,str(path),json.dumps(before),generation,before[0]//16,'SYNTHETIC_TEST'))
        return mid

    def claim(self,pool,request,count):
        if type(count) is not int or count<=0:raise ValueError('positive word count required')
        self.db.execute('BEGIN IMMEDIATE')
        try:
            row=self.db.execute('SELECT * FROM pools WHERE id=?',(pool,)).fetchone()
            if not row or not self.fixture_mode or row['origin']!='SYNTHETIC_TEST':
                raise RuntimeError('unadmitted User mask pool')
            if row['cursor']+count>row['count']:raise RuntimeError('USER_MASK_EXHAUSTED')
            cid=uuid.uuid4().hex;start=row['cursor'];end=start+count
            self.db.execute('UPDATE pools SET cursor=? WHERE id=?',(end,pool))
            self.db.execute('INSERT INTO claims VALUES(?,?,?,?,?,?,?,?,NULL)',
                (cid,pool,request,start,end,'CLAIMED',os.getpid(),process_birth(os.getpid())))
            self.db.execute('COMMIT');return self.info(cid)
        except BaseException:
            self.db.execute('ROLLBACK');raise

    def info(self,claim):
        row=self.db.execute('SELECT claims.*,pools.generation,pools.path,pools.identity FROM claims '
            'JOIN pools ON pools.id=claims.pool WHERE claims.id=?',(claim,)).fetchone()
        if not row:raise ValueError('unknown User claim')
        return dict(row)

    def export(self,claim,destination):
        row=self.info(claim)
        if row['pid']!=os.getpid() or row['birth']!=process_birth(os.getpid()):
            raise RuntimeError('User claim owner changed')
        changed=self.db.execute("UPDATE claims SET state='EXPORTING' WHERE id=? AND state='CLAIMED'",(claim,)).rowcount
        if changed!=1:raise RuntimeError('USER_MASK_REPLAY_FORBIDDEN')
        before=json.loads(row['identity'])
        if identity(row['path'])!=before:raise RuntimeError('User source identity changed')
        with open(row['path'],'rb') as source,open(destination,'xb') as out:
            source.seek(row['start']*16) # single forward range, never a wrap or replay
            left=(row['end']-row['start'])*16
            while left:
                block=source.read(min(left,65536))
                if not block:raise RuntimeError('User source underflow')
                out.write(block);left-=len(block)
            out.flush();os.fsync(out.fileno())
        if identity(row['path'])!=before:raise RuntimeError('User source changed while exporting')
        self.db.execute("UPDATE claims SET state='EXPORTED' WHERE id=?",(claim,))

    def commit(self,claim,receipts):
        # Caller is the authenticated native dispatcher. Keep ALL receipts User-private.
        if set(receipts)!={'user','cloud','edge'}:raise RuntimeError('all three authenticated receipts required')
        row=self.info(claim)
        if row['state']!='EXPORTED':raise RuntimeError('User claim not exported exactly once')
        self.db.execute("UPDATE claims SET state='ACKED',receipt=? WHERE id=? AND state='EXPORTED'",
            (json.dumps(receipts,sort_keys=True),claim))

    def recover(self):
        count=0
        for row in self.db.execute("SELECT id,pid,birth FROM claims WHERE state IN ('CLAIMED','EXPORTING','EXPORTED')").fetchall():
            try:alive=process_birth(row['pid'])==row['birth']
            except (FileNotFoundError,ProcessLookupError):alive=False
            if alive:continue
            self.db.execute("UPDATE claims SET state='QUARANTINED' WHERE id=?",(row['id'],));count+=1
        return count

    def close(self):self.db.close()
