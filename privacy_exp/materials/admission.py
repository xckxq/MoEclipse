"""New signed-producer admission layered over the UNCHANGED reader ledger.

Signatures prove provenance under trusted, reviewed producer keys, not the
cryptographic correctness of arbitrary bytes. Production additionally needs an
approved producer/validation scope and explicit generation authorization.
No production policy or key is created by this module or its tests.
"""
from dataclasses import dataclass
import hashlib
import hmac
import json
from pathlib import Path
import uuid

from privacy_exp.materials.ledger import Ledger,canonical,file_identity

HERE=Path(__file__).resolve().parents[1]
COMMON=('version','generation_id','fresh_session_id','primitive','count','compatibility_sha256',
        'origin','validation_scope')
BODY_FIELDS=set(COMMON)|{'role','producer_id','binary_sha256','source_sha256','source',
    'payload_sha256','file_sha256','lineage','state','consumed_records'}


def sign(body,key):return hmac.new(key,canonical(body).encode(),hashlib.sha256).hexdigest()
def sha_file(path):
    with Path(path).open('rb') as source:return hashlib.file_digest(source,'sha256').hexdigest()


def inspect_new_source(spec):
    """One 64KiB pass computes both full-file and payload hashes, not two."""
    path=Path(spec['path']).resolve(strict=True)
    width,header,count=(spec[k] for k in ('record_bytes','header_bytes','count'))
    if any(type(v) is not int for v in (width,header,count)) or width<1 or count<1 or not 0<=header<=65536:
        raise ValueError('invalid new-material dimensions')
    before=file_identity(path)
    if before[2]!=header+width*count:raise ValueError('new material size differs from record layout')
    full=hashlib.sha256();payload=hashlib.sha256();read_bytes=0
    with path.open('rb') as source:
        while block:=source.read(65536):
            full.update(block);begin=max(0,header-read_bytes)
            if begin<len(block):payload.update(memoryview(block)[begin:])
            read_bytes+=len(block)
    if before!=file_identity(path):raise RuntimeError('new material changed during one-pass admission')
    return dict(spec,path=str(path),identity=before,payload_sha256=payload.hexdigest()),full.hexdigest(),read_bytes


@dataclass(frozen=True)
class Producer:
    role: str
    key: bytes
    binary_sha256: str
    source_sha256: str
    formal_reviewed: bool=False
    test_only: bool=True


class ReceiptVerifier:
    def __init__(self,producers,requirements,*,fixture_mode=False,formal_generation_authorized=False):
        self.producers=producers;self.requirements=requirements;self.fixture_mode=fixture_mode
        self.formal_generation_authorized=formal_generation_authorized

    def validate(self,receipts,*,verify_files=True):
        self.last_source_read_bytes=0
        if len(canonical(receipts).encode())>16384:raise ValueError('producer receipt envelope exceeds 16KiB')
        if set(receipts) not in ({'cloud','edge'},{'user'}):raise ValueError('paired C/E or User-only receipts required')
        checked={};first=None
        for role,receipt in receipts.items():
            if len(canonical(receipt).encode())>8192:raise ValueError('per-role producer receipt exceeds 8KiB')
            if set(receipt)!={'body','mac'}:raise ValueError('receipt envelope fields')
            body=receipt['body']
            if set(body)!=BODY_FIELDS or body['role']!=role:raise ValueError('receipt body/role fields')
            producer=self.producers.get(body['producer_id'])
            if not producer or producer.role!=role or len(producer.key)<32:raise RuntimeError('untrusted producer/role')
            if not hmac.compare_digest(sign(body,producer.key),receipt['mac']):raise RuntimeError('producer receipt authentication failed')
            if body['binary_sha256']!=producer.binary_sha256 or body['source_sha256']!=producer.source_sha256:
                raise RuntimeError('unreviewed producer source/binary')
            origin=body['origin']
            if origin=='SYNTHETIC_TEST':
                if not self.fixture_mode or not producer.test_only or body['validation_scope']!='SYNTHETIC_FORMAT_ONLY':
                    raise RuntimeError('synthetic promotion forbidden')
            elif origin=='FRESH_COMPONENT_TEST':
                if (not self.fixture_mode or not producer.test_only or
                    body['validation_scope']!='CORRELATION_AND_FRESHNESS_TEST_ONLY'):
                    raise RuntimeError('fresh test correlations cannot become formal stock')
            elif origin=='FORMAL_FRESH':
                if (not self.formal_generation_authorized or self.fixture_mode or producer.test_only
                    or not producer.formal_reviewed or body['validation_scope']!='CORRELATION_AND_FRESHNESS'):
                    raise RuntimeError('FORMAL_GENERATION_NOT_AUTHORIZED_OR_PRODUCER_NOT_VALIDATED')
            else:raise RuntimeError('historical/unknown/replay origin forbidden')
            if body['version']!=1 or body['state']!='SEALED_UNALLOCATED' or body['consumed_records']!=0:
                raise RuntimeError('producer material is not sealed and unconsumed')
            for field in ('generation_id','fresh_session_id'):
                if len(body[field])!=32 or uuid.UUID(hex=body[field]).hex!=body[field]:raise ValueError('opaque fresh identity required')
            req=self.requirements.get(body['primitive'])
            if not req or set(req['record_bytes'])!=set(receipts):raise ValueError('unknown primitive or party layout')
            if body['compatibility_sha256']!=req['compatibility_sha256']:raise RuntimeError('incompatible model/kernel/static scope')
            if type(body['count']) is not int or body['count']<=0:raise ValueError('positive count required')
            if first is None:first=body
            elif any(body[k]!=first[k] for k in COMMON):raise RuntimeError('paired receipt generation/count/config mismatch')
            spec=body['source']
            if set(spec)!={'path','count','header_bytes','record_bytes'}:raise ValueError('unrecognized source fields')
            if spec['count']!=body['count'] or spec['record_bytes']!=req['record_bytes'][role]:raise RuntimeError('native tuple width/count mismatch')
            if verify_files:
                path=Path(spec['path']).resolve(strict=True)
                if not path.is_relative_to(HERE) or Path(spec['path']).is_symlink():raise RuntimeError('source outside independent privacy workspace')
                # Admission hashes NEW sources once. Allocation rechecks signed
                # policy only; the frozen reader checks file identity per block.
                observed,file_hash,read_bytes=inspect_new_source(spec)
                self.last_source_read_bytes+=read_bytes
                if observed['payload_sha256']!=body['payload_sha256'] or file_hash!=body['file_sha256']:
                    raise RuntimeError('producer receipt/content identity mismatch')
            else:observed=dict(spec,payload_sha256=body['payload_sha256'])
            if verify_files and body['primitive'] in ('KKOT8','KKOT16'):
                from privacy_exp.materials.codec import inspect_u8
                meta=inspect_u8(path)['metadata']
                if (meta['arity']!=int(body['primitive'][4:]) or meta['role']!=role
                    or meta['generation_id']!=body['generation_id'] or meta['origin']!=origin):
                    raise RuntimeError('uint8 header and signed receipt differ')
            if not body['lineage']:raise RuntimeError('missing source entropy/correlation lineage')
            for interval in body['lineage']:
                if set(interval)!={'root_id','start','end'} or len(interval['root_id'])!=64:
                    raise ValueError('lineage identity/range missing')
                try:int(interval['root_id'],16)
                except ValueError:raise ValueError('lineage root must be SHA256 hexadecimal')
                if type(interval['start']) is not int or type(interval['end']) is not int or not 0<=interval['start']<interval['end']:
                    raise ValueError('invalid lineage interval')
            checked[role]=observed
        return checked


class AdmissionRegistry:
    """Metadata evidence and non-overlap checks in the SAME durable transaction."""
    def __init__(self,db,verifier):
        self.db,self.verifier=db,verifier
        self.db.executescript('''CREATE TABLE IF NOT EXISTS admission(
          material_id TEXT PRIMARY KEY,receipt_hash TEXT UNIQUE,origin TEXT,primitive TEXT,generation TEXT,body TEXT);
          CREATE TABLE IF NOT EXISTS admitted_payloads(payload_sha256 TEXT PRIMARY KEY,material_id TEXT,role TEXT);
          CREATE TABLE IF NOT EXISTS admitted_lineage(root_id TEXT,start INTEGER,end INTEGER,material_id TEXT);
        ''')

    def insert_verified(self,material_id,receipts,checked):
        # The caller owns the transaction; this also covers the normal ledger insert.
        for role,source in checked.items():
            if self.db.execute('SELECT 1 FROM admitted_payloads WHERE payload_sha256=?',(source['payload_sha256'],)).fetchone():
                raise RuntimeError('content copied/renamed/relabelled or one role payload reused')
            for interval in receipts[role]['body']['lineage']:
                if self.db.execute('SELECT 1 FROM admitted_lineage WHERE root_id=? AND start<? AND end>?',
                    (interval['root_id'],interval['end'],interval['start'])).fetchone():raise RuntimeError('overlapping source lineage across pools/primitives')
                self.db.execute('INSERT INTO admitted_lineage VALUES(?,?,?,?)',
                    (interval['root_id'],interval['start'],interval['end'],material_id))
            self.db.execute('INSERT INTO admitted_payloads VALUES(?,?,?)',(source['payload_sha256'],material_id,role))
        first=next(iter(receipts.values()))['body'];encoded=canonical(receipts)
        self.db.execute('INSERT INTO admission VALUES(?,?,?,?,?,?)',(material_id,hashlib.sha256(encoded.encode()).hexdigest(),
            first['origin'],first['primitive'],first['generation_id'],encoded))

    def require(self,material_id,primitive,generation):
        row=self.db.execute('SELECT origin,primitive,generation,body FROM admission WHERE material_id=?',(material_id,)).fetchone()
        if not row or row['primitive']!=primitive or row['generation']!=generation:raise RuntimeError('no matching verified production admission')
        self.verifier.validate(json.loads(row['body']),verify_files=False)
        if row['origin']=='FORMAL_FRESH' and not self.verifier.formal_generation_authorized:
            raise RuntimeError('formal admission currently locked')
        return row


class VerifiedFreshLedger(Ledger):
    """Approved readers use the original schema; bare register_pair stays disabled."""
    def __init__(self,path,verifier):
        super().__init__(path,fixture_mode=verifier.fixture_mode)
        self.verifier=verifier;self.admission=AdmissionRegistry(self.db,verifier)

    def admit_receipts(self,receipts):
        if set(receipts)!={'cloud','edge'}:raise ValueError('User masks use the User-only book')
        checked=self.verifier.validate(receipts);first=receipts['cloud']['body'];count=first['count']
        identity=hashlib.sha256(canonical([[checked[r]['payload_sha256'],checked[r]['record_bytes'],count]
            for r in ('cloud','edge')]).encode()).hexdigest();mid='pair_'+identity
        with self.transaction():
            self.admission.insert_verified(mid,receipts,checked)
            self.db.execute('INSERT INTO materials(id,generation_id,primitive,content_identity,count,sources,origin) VALUES(?,?,?,?,?,?,?)',
                (mid,first['generation_id'],first['primitive'],identity,count,canonical(checked),first['origin']))
            self.event('VERIFIED_PRODUCER_ADMISSION',material_id=mid,generation_id=first['generation_id'],
                primitive=first['primitive'],count=count,origin=first['origin'])
        return mid
