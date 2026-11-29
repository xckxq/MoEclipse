"""Connect existing readers to scoped native receipts without trusting host ACKs.

This is the binding coordinator, not a substitute for native kernel integration.
Every native backend must emit the signed, measured receipt after its operation.
Existing benchmark binaries do not implement this ABI and cannot be admitted.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets

from privacy_exp.materials.codec import inspect_u8, write_u8
from privacy_exp.materials.reader import KKOTReader, RangeReader

ACK_KIND='PRIME_KERNEL_MATERIAL_ACK_V1'
FIELDS=('request_id','layer','operation_id','role','material_id','generation_id',
        'claim_id','start','end','consumed_records','consumer_word_bits','pid','kernel_sha256')


def ack_bytes(receipt):
    return ('\t'.join(str(receipt[k]) for k in FIELDS)+'\n').encode()


@dataclass
class NativeIdentity:
    pid: int
    kernel_sha256: str
    key: bytes


class ScopedBinding:
    def __init__(self,ledger,allocation_id,*,request_id,layer,operation_id,kkot=False):
        if type(layer) is not int or not -1<=layer<=16 or not operation_id:
            raise ValueError('invalid layer/operation scope')
        info=ledger.info(allocation_id)
        if info['request_id']!=request_id:
            raise ValueError('request/material scope mismatch')
        self.ledger,self.allocation_id=ledger,allocation_id
        self.info,self.request_id,self.layer,self.operation_id=info,request_id,layer,operation_id
        self.readers={role:(KKOTReader if kkot else RangeReader)(ledger,allocation_id,role)
                      for role in ('cloud','edge')}
        self.kkot=kkot
        self.claim_id=None
        self.identities={}
        self.receipts={}

    def begin(self,count):
        if self.claim_id is not None:raise RuntimeError('one operation per ScopedBinding')
        self.claim_id=self.ledger.claim(self.allocation_id,count)
        self.claim=self.ledger.claim_info(self.claim_id)
        return self.claim_id

    def expected(self,role,identity):
        if role not in self.readers or self.claim_id is None:
            raise ValueError('unbound role/claim')
        if identity.pid<=0 or len(identity.key)!=32 or len(identity.kernel_sha256)!=64:
            raise ValueError('invalid launched-kernel identity')
        self.identities[role]=identity
        return dict(request_id=self.request_id,layer=self.layer,operation_id=self.operation_id,role=role,
            material_id=self.info['material_id'],generation_id=self.info['generation_id'],claim_id=self.claim_id,
            start=self.claim['start'],end=self.claim['end'],consumed_records=self.claim['end']-self.claim['start'],
            consumer_word_bits=8 if self.kkot else 128,pid=identity.pid,kernel_sha256=identity.kernel_sha256)

    def context_file(self,role,path,identity):
        # Dedicated private file for the already launched local role. Never
        # put keys in argv, public logs, or the attacker-view metadata ledger.
        expected=self.expected(role,identity)
        lines=[ACK_KIND,identity.key.hex()]+[str(expected[k]) for k in FIELDS]
        descriptor=os.open(Path(path),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(descriptor,'w',encoding='ascii') as out:out.write('\n'.join(lines)+'\n')

    def export_uint8(self,role,path):
        if not self.kkot or self.claim_id is None:raise RuntimeError('not a KKOT claim')
        meta=inspect_u8(Path(self.readers[role].spec['path']))['metadata']
        count=self.claim['end']-self.claim['start']
        return write_u8(Path(path),role=role,arity=meta['arity'],count=count,
            generation_id=self.info['generation_id'],origin=self.info['origin'],
            blocks=self.readers[role].blocks(self.claim_id))

    def export_raw(self,role,sink):
        if self.claim_id is None:raise RuntimeError('missing claim')
        from privacy_exp.materials.reader import Semi2kStream
        for block in self.readers[role].blocks(self.claim_id):Semi2kStream.write_all(sink,block)

    def accept_native_ack(self,receipt):
        if receipt.get('kind')!=ACK_KIND or receipt.get('role') not in self.identities:
            raise RuntimeError('missing actual kernel ACK ABI/identity')
        role=receipt['role'];identity=self.identities[role]
        if role in self.receipts:raise RuntimeError('replayed kernel ACK')
        expected=self.expected(role,identity)
        if any(receipt.get(k)!=v for k,v in expected.items()):
            raise RuntimeError('kernel ACK scope/count/identity mismatch')
        digest=hmac.new(identity.key,ack_bytes(receipt),hashlib.sha256).hexdigest()
        if not hmac.compare_digest(digest,receipt.get('mac','')):
            raise RuntimeError('kernel ACK authentication failed')
        # Only an authenticated actual-native completion can reach Reader.ack.
        common={k:expected[k] for k in FIELDS if k not in ('role','pid','kernel_sha256')}
        checkpoint=hashlib.sha256(json.dumps(common,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        self.readers[role].ack(self.claim_id,checkpoint)
        self.receipts[role]=receipt

    @property
    def committed(self):
        return (set(self.receipts)=={'cloud','edge'} and self.claim_id is not None
                and self.ledger.claim_info(self.claim_id)['state']=='ACKED')

    def close(self):
        for reader in self.readers.values():reader.close()


class Full16Binding:
    """Request-scoped call-site adapter with no legacy replay fallback.

    -1 is initial sharing, 0..15 the 16 actual layers, 16 final readout.
    A layer cannot commit on a Python-generated summary or a FIFO byte counter.
    """
    def __init__(self,ledger,request_id):
        self.ledger,self.request_id=ledger,request_id
        self.operations={}

    def bind(self,layer,operation_id,allocation_id,count,*,kkot=False):
        key=(layer,operation_id)
        if key in self.operations:raise RuntimeError('operation already bound')
        binding=ScopedBinding(self.ledger,allocation_id,request_id=self.request_id,
            layer=layer,operation_id=operation_id,kkot=kkot)
        binding.begin(count);self.operations[key]=binding
        return binding

    def require_layer(self,layer,expected_operations):
        if not 0<=layer<16:raise ValueError('not a full16 layer')
        missing=[op for op in expected_operations if (layer,op) not in self.operations
                 or not self.operations[layer,op].committed]
        if missing:raise RuntimeError('layer '+str(layer)+' lacks paired native ACKs: '+','.join(missing))

    def close(self):
        for operation in self.operations.values():operation.close()
