"""Uint8-only KKOT records. No masking, truncating, or rewriting randomness."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct

MAGIC = b'PKKOTU81'
PREFIX = struct.Struct('<8sI')
MAX_META = 65536


def pack_2bit(values: bytes) -> bytes:
    if any(value > 3 for value in values):
        raise ValueError('2-bit encoding rejected: element outside 0..3')
    out = bytearray((len(values) + 3) // 4)
    for i, value in enumerate(values):
        out[i // 4] |= value << (2 * (i % 4))
    return bytes(out)


def unpack_2bit(data: bytes, count: int) -> bytes:
    if count < 0 or len(data) != (count + 3) // 4:
        raise ValueError('2-bit length mismatch')
    if count % 4 and data and data[-1] >> (2 * (count % 4)):
        raise ValueError('nonzero 2-bit padding')
    return bytes((data[i // 4] >> (2 * (i % 4))) & 3 for i in range(count))


def record_width(arity: int, role: str) -> int:
    if arity not in (8, 16) or role not in ('cloud', 'edge'):
        raise ValueError('unsupported KKOT arity/role')
    return arity if role == 'cloud' else 2


def write_u8(path: Path, *, role: str, arity: int, count: int,
             generation_id: str, blocks, origin='SYNTHETIC_TEST') -> dict:
    """Create a new artifact; payload is record-major and byte-identical.

    Cloud record: h[0..N-1][index]. Edge record: h[0][index], r_off[index].
    This tool does not create correlations. Caller supplies existing NEW data.
    """
    width = record_width(arity, role)
    if type(count) is not int or count < 1 or not generation_id:
        raise ValueError('invalid generation/count')
    metadata = dict(version=1, role=role, arity=arity, count=count,
                    generation_id=generation_id, origin=origin,
                    pad_bits=8, message_bits=2, consumer_word_bits=8,
                    layout='record-major', record_bytes=width)
    encoded = json.dumps(metadata, sort_keys=True, separators=(',', ':')).encode()
    digest, written = hashlib.sha256(), 0
    with Path(path).open('xb') as out:
        out.write(PREFIX.pack(MAGIC, len(encoded)))
        out.write(encoded)
        for block in blocks:
            if not isinstance(block, bytes) or len(block) % width:
                raise ValueError('unaligned uint8 block')
            if role == 'edge' and any(c >= arity for c in block[1::2]):
                raise ValueError('receiver choice outside arity')
            if written + len(block) > count * width:
                raise ValueError('too many records')
            out.write(block)
            digest.update(block)
            written += len(block)
        if written != count * width:
            raise ValueError('short uint8 payload')
        out.flush()
        os.fsync(out.fileno())
    return dict(metadata=metadata, payload_sha256=digest.hexdigest(),
                payload_bytes=written, header_bytes=PREFIX.size + len(encoded),
                file_bytes=Path(path).stat().st_size)


def inspect_u8(path: Path, *, consumer_word_bits=8) -> dict:
    if consumer_word_bits != 8:
        raise ValueError('uint64 consumer forbidden: h64 cannot be restored from h')
    with Path(path).open('rb') as source:
        head = source.read(PREFIX.size)
        if len(head) != PREFIX.size:
            raise ValueError('short KKOT header')
        magic, size = PREFIX.unpack(head)
        if magic != MAGIC or size > MAX_META:
            raise ValueError('invalid KKOT header')
        meta = json.loads(source.read(size))
    if (meta.get('version') != 1 or meta.get('pad_bits') != 8
            or meta.get('message_bits') != 2 or meta.get('consumer_word_bits') != 8
            or meta.get('layout') != 'record-major'):
        raise ValueError('KKOT consumer contract mismatch')
    width = record_width(meta['arity'], meta['role'])
    if type(meta['count']) is not int or meta['count'] < 1 or meta['record_bytes'] != width:
        raise ValueError('KKOT count/width mismatch')
    offset = PREFIX.size + size
    if Path(path).stat().st_size != offset + width * meta['count']:
        raise ValueError('KKOT file size mismatch')
    return dict(metadata=meta, header_bytes=offset, record_bytes=width,
                count=meta['count'])


def decode_records(payload: bytes, role: str, arity: int) -> dict:
    width = record_width(arity, role)
    if len(payload) % width:
        raise ValueError('unaligned KKOT records')
    if role == 'cloud':
        return dict(pads=[payload[i::arity] for i in range(arity)],
                    count=len(payload) // width)
    choices = payload[1::2]
    if any(c >= arity for c in choices):
        raise ValueError('receiver choice outside arity')
    return dict(pads=[payload[::2]], choices=choices, count=len(choices))
