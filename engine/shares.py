"""R128 own-share file format shared by the replay adapters."""

from pathlib import Path

ROLES = ('cloud', 'edge')
Q = 1 << 128


def words(path):
    raw = Path(path).read_bytes()
    if len(raw) % 16: raise ValueError('unaligned R128 share file')
    return [int.from_bytes(raw[i:i+16], 'little') for i in range(0, len(raw), 16)]


def write_words(path, values):
    Path(path).write_bytes(b''.join((int(x) % Q).to_bytes(16, 'little') for x in values))
