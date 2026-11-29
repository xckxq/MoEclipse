"""Bounded canonical Benchmark Replay through the VM's existing FIFO reader.

Each FIFO has its own reader position and producer thread. Only the existing
18-byte R128 header is sent once; the existing payload then repeats. No
preprocessing producer, cryptographic kernel, or expanded material file runs.
"""
import errno
import json
import os
from pathlib import Path
import re
import select
import threading
import tempfile
import time

from readout import digest

MODE='CANONICAL_FIFO_REPLAY_V1'
LIMIT=1<<40
CHUNK=256<<10


class Producer:
    def __init__(self,source,fifo,receipt,work,*,opening_timeout=300,limit=LIMIT):
        self.source=Path(source).resolve();self.fifo=Path(fifo)
        self.work=work
        self.receipt=Path(receipt);self.limit=limit
        self.opening_timeout=opening_timeout;self.stop=threading.Event()
        self.sent=0;self.error=None;self.reason=None
        self.thread=threading.Thread(target=self.run,name='canonical-fifo-'+self.fifo.name,daemon=True)

    def start(self):
        self.thread.start();return self

    def run(self):
        fd=None;began=time.monotonic();started=time.time()
        try:
            with self.source.open('rb') as source:
                signature=source.read(18)
                assert len(signature)==18 and signature[0]==10 and signature[8:14]==b'Z2^128'
                assert self.source.stat().st_size>18
                while not self.stop.is_set():
                    try:
                        fd=os.open(self.fifo,os.O_WRONLY|os.O_NONBLOCK);break
                    except OSError as error:
                        if error.errno==errno.ENOENT:
                            self.reason='unused FIFO removed';return
                        if error.errno!=errno.ENXIO:raise
                        if time.monotonic()-began>self.opening_timeout:
                            self.reason='unused FIFO was not opened within finite budget';return
                        self.stop.wait(.01)
                if fd is None:return
                pending=memoryview(signature)
                while not self.stop.is_set() and self.sent<self.limit:
                    if not pending:
                        block=source.read(min(CHUNK,self.limit-self.sent))
                        if not block:
                            source.seek(18);continue
                        pending=memoryview(block)
                    try:
                        count=os.write(fd,pending[:self.limit-self.sent])
                        assert count>0
                        self.sent+=count;pending=pending[count:]
                    except BlockingIOError:
                        select.select([], [fd], [], .05)
                    except BrokenPipeError:
                        self.reason='consumer exited';return
                self.reason='finite byte budget exhausted' if self.sent>=self.limit else 'producer stopped'
        except BaseException as error:
            self.error=repr(error);self.reason='producer failure'
        finally:
            if fd is not None:os.close(fd)
            payload=dict(mode=MODE,canonical=str(self.source),
                fifo=str(self.fifo),successful_pipe_write_bytes=self.sent,limit_bytes=self.limit,
                reason=self.reason,error=self.error,started_unix=started,ended_unix=time.time(),
                canonical_generated=0,material_payload_file_bytes=0,header_repeated=False,
                BENCHMARK_REPLAY_ONLY=True,source_sha256=digest(__file__))
            pending=self.receipt.with_suffix('.pending')
            pending.write_text(json.dumps(payload,indent=2)+'\n')
            os.replace(pending,self.receipt)
            # Only this producer owns this pipe; the last producer removes
            # its now-empty role directory. No recursive scratch deletion.
            assert self.fifo.parent.resolve().is_relative_to(self.work)
            if self.fifo.exists():self.fifo.unlink()
            try:self.fifo.parent.rmdir()
            except OSError:pass

    def close(self):
        self.stop.set();self.thread.join(timeout=2)
        assert not self.thread.is_alive(), 'bounded FIFO producer did not exit'


def install(material,rank,allowed,work,producers,*,opening_timeout=300):
    assert material.is_dir() and not material.is_symlink()
    evidence=material.parent.parent/'material_stream_receipts';evidence.mkdir(exist_ok=True)
    scratch=Path(tempfile.mkdtemp(prefix=f'prime_e2e_fifo_{os.getpid()}_r{rank}_',dir=work))
    assert scratch.resolve().is_relative_to(Path('/tmp').resolve())
    selected=[]
    for source in list(material.iterdir()):
        if '-T' in source.name or source.name.endswith('.new') or not source.is_file():continue
        if not re.search(r'-P'+str(rank)+r'(?:-|$)',source.name):continue
        canonical=source.resolve()
        assert canonical.is_relative_to(allowed), ('noncanonical replay source',source)
        alias=source.with_name(source.name+'-T0')
        assert not alias.exists() and not alias.is_symlink()
        with canonical.open('rb') as stream:header=stream.read(18)
        if canonical.stat().st_size>18 and len(header)==18 and header[0]==10 and header[8:14]==b'Z2^128':
            fifo=scratch/alias.name;os.mkfifo(fifo,0o600)
            alias.symlink_to(fifo)
            producer=Producer(canonical,fifo,evidence/(alias.name+'.json'),work,opening_timeout=opening_timeout).start()
            producers.append(producer);selected.append(producer)
        else:
            alias.symlink_to(canonical)
    assert selected, 'no nonempty R128 canonical streams for this native role'
    return selected


class MaterialReader:
    def __init__(self, work, allowed):
        self.work = work.resolve(strict=True)
        self.allowed = allowed.resolve(strict=True)
        self.producers = []

    def install(self, material, rank, *, opening_timeout):
        install(material, rank, self.allowed, self.work, self.producers, opening_timeout=opening_timeout)

    def close_producers(self):
        for producer in self.producers:
            producer.close()
        self.producers.clear()
