"""Bounded forward-only readers. No FIFO repeat and no native counter reset."""
from __future__ import annotations

import io
import json
from pathlib import Path

from .ledger import file_identity


class RangeReader:
    def __init__(self, ledger, allocation_id, role, *, max_block_bytes=65536):
        if not 1 <= max_block_bytes <= 4 * 1024 * 1024:
            raise ValueError('invalid bounded read size')
        self.ledger, self.allocation_id, self.role = ledger, allocation_id, role
        self.spec = json.loads(ledger.info(allocation_id)['sources'])[role]
        self.width, self.max_block_bytes = self.spec['record_bytes'], max_block_bytes
        if self.width > max_block_bytes:
            raise ValueError('one record exceeds block cap')
        self.nonce = ledger.attach(allocation_id, role)
        self.closed = False
        prior = ledger.db.execute("SELECT MAX(end) FROM claims WHERE allocation_id=? AND state IN ('ACKED','QUARANTINED')", (allocation_id,)).fetchone()[0]
        self.last_end = prior if prior is not None else ledger.info(allocation_id)['start']

    @property
    def counter(self):
        return self.last_end

    def seek(self, *_):
        raise io.UnsupportedOperation('one-time material cannot seek or rewind')

    def blocks(self, claim_id):
        claim = self.ledger.begin_delivery(claim_id, self.allocation_id, self.role, self.nonce)
        if claim['start'] < self.last_end:
            raise RuntimeError('KKOT/material counter rollback rejected')
        if file_identity(self.spec['path']) != self.spec['identity']:
            raise RuntimeError('registered material file identity changed')
        # Advance before the first byte can escape. Failed delivery burns it too.
        self.last_end = claim['end']
        delivered = 0
        step = max(1, self.max_block_bytes // self.width)
        with Path(self.spec['path']).open('rb') as source:
            source.seek(self.spec['header_bytes'] + claim['start'] * self.width)
            while delivered < claim['end'] - claim['start']:
                amount = min(step, claim['end'] - claim['start'] - delivered)
                block = source.read(amount * self.width)
                if len(block) != amount * self.width:
                    raise EOFError('short material file; no restart or repeat')
                if file_identity(self.spec['path']) != self.spec['identity']:
                    raise RuntimeError('material changed during read')
                yield block
                delivered += amount
                self.ledger.delivered(claim_id, self.role, delivered)

    def ack(self, claim_id, protocol_checkpoint):
        self.ledger.acknowledge(claim_id, self.role, self.nonce, protocol_checkpoint)

    def close(self):
        if not self.closed:
            self.ledger.detach(self.allocation_id, self.role, self.nonce)
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class Semi2kStream:
    """A caller-provided pipe sink; header once, then only the granted records.

    Successful pipe writes are delivery observations, NOT proof of VM consumption.
    Only an explicit paired protocol ACK completes a claim. Pipe errors propagate.
    """
    def __init__(self, reader, header):
        if header != bytes.fromhex('0a000000000000005a325e31323880000000'):
            raise ValueError('expected native Semi2k 18-byte signature')
        self.reader, self.header, self.header_sent = reader, header, False

    @staticmethod
    def write_all(sink, data):
        pending = memoryview(data)
        while pending:
            written = sink.write(pending)
            if type(written) is not int or not 0 < written <= len(pending):
                raise IOError('pipe made no progress')
            pending = pending[written:]

    def send(self, claim_id, sink):
        if not self.header_sent:
            self.write_all(sink, self.header)
            self.header_sent = True
        for block in self.reader.blocks(claim_id):
            self.write_all(sink, block)


class KKOTReader(RangeReader):
    def __init__(self, *args, consumer_word_bits=8, **kwargs):
        if consumer_word_bits != 8:
            raise ValueError('uint64 consumer rejected; high 56 bits not recoverable')
        super().__init__(*args, **kwargs)
        from .codec import inspect_u8
        try:
            meta = inspect_u8(Path(self.spec['path']))
            allocation = self.ledger.info(self.allocation_id)
            if (meta['metadata']['role'] != self.role
                    or meta['metadata']['generation_id'] != allocation['generation_id']
                    or any(meta[k] != self.spec[k] for k in ('header_bytes','record_bytes','count'))):
                raise ValueError('KKOT artifact/ledger binding mismatch')
        except BaseException:
            self.close()
            raise
