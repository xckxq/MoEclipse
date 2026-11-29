"""Own-role formal packaging of the already validated native offline producers.

No joint correlation opening. Every native child has fresh entropy and a single
own-role output root. The coordinator receives counts, hashes and receipts only.
"""
import array
import hashlib
import hmac
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

from apc_role import isolate, canonical, sha
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from privacy_exp.materials.codec import MAGIC, PREFIX


def emit(kind, **data):
    print(canonical(dict(kind=kind, **data)), flush=True)


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def main():
    config = json.loads(Path(sys.argv[1]).read_bytes())
    role, primitive = config['role'], config['primitive']
    own = Path(config['own']).resolve(strict=True)
    if own.name != role or own.parent.name != 'FORMAL_NON_APC_'+config['session']:
        raise RuntimeError('FORMAL_OWN_ROLE_NAMESPACE_REQUIRED')
    key = Path(config['key_path']).read_bytes()
    binary = Path(config['binary'])
    if sha(binary) != config['native_sha256']:
        raise RuntimeError('NATIVE_PIN_MISMATCH')
    software = own/'bin'; software.mkdir()
    shutil.copyfile(binary, software/binary.name); (software/binary.name).chmod(0o700)
    if not primitive.startswith('KKOT'):
        shutil.copyfile(binary.parent/'libSPDZ.so', software/'libSPDZ.so')
        if sha(software/'libSPDZ.so') != config['library_sha256']:
            raise RuntimeError('SHARED_LIBRARY_PIN_MISMATCH')
        shutil.copytree(config['programs'],own/'Programs')
    for path in (own/'native', own/'Player-Data'):
        path.mkdir()
    # Failing to deny the peer's real sentinel aborts before native generation.
    isolate(['/usr','/lib','/lib64','/etc/ld.so.cache','/dev/urandom','/dev/null'],[own])
    try:
        Path(config['peer_sentinel']).read_bytes()
    except PermissionError:
        pass
    else:
        raise RuntimeError('ROLE_FILESYSTEM_ISOLATION_FAILURE')
    os.nice(15)
    output = own/'material.raw'
    count = header_bytes = 0
    payload_hash, file_hash = hashlib.sha256(), hashlib.sha256()
    lineage = hashlib.sha256((config['session']+role+config['native_sha256']).encode())
    env={'PATH':'/usr/bin:/bin','OMP_NUM_THREADS':'1','LD_LIBRARY_PATH':str(software),'TMPDIR':str(own)}
    with output.open('xb') as sink:
        if primitive.startswith('KKOT'):
            arity=int(primitive[4:])
            metadata=dict(version=1,role=role,arity=arity,count=config['count'],generation_id=config['generation'],
                origin='FORMAL_FRESH',pad_bits=8,message_bits=2,consumer_word_bits=8,
                layout='record-major',record_bytes=arity if role=='cloud' else 2)
            encoded=canonical(metadata).encode()
            head=PREFIX.pack(MAGIC,len(encoded))+encoded
            sink.write(head); file_hash.update(head); header_bytes=len(head)
        emit('READY',role=role)
        for line in sys.stdin:
            command=json.loads(line)
            if command['op']=='SEAL':
                if count != config['count']:
                    raise RuntimeError('INCOMPLETE_FORMAL_SOURCE')
                break
            if command['op']!='GENERATE':
                raise RuntimeError('INVALID_ROLE_COMMAND')
            n,port=command['count'],command['port']
            if not 1<=n<=65536 or count+n>config['count']:
                raise RuntimeError('BOUNDED_QUOTA_REQUIRED')
            chunk=own/'native'/str(count);chunk.mkdir()
            if primitive.startswith('KKOT'):
                raw=chunk/'native.raw'
                args=[str(software/binary.name),str(1 if role=='cloud' else 2),str(port),primitive[4:],
                      str(n),str(raw),'FORMAL_ROLE_OWNED']
                width=metadata['record_bytes']; offset=0
            else:
                kind=config['native_kind'];rank=0 if role=='cloud' else 1
                args=[str(software/binary.name),'-p',str(rank),'-N','2','-R','128','-pn',str(port),
                      '-h','127.0.0.1','-b','101','--direct',config['program']]
                folder=own/'Player-Data/2-DR-128'
                name=(f'Triples-DR-P{rank}' if kind=='triples' else f'Bits-DR-P{rank}' if kind=='bits'
                    else f'Inputs-DR-P{rank}-{kind[-1]}' if kind.startswith('input') else f'daBits-DR-P{rank}')
                raw=folder/name
                width=(48 if kind=='triples' else 16 if kind=='bits' else 24 if kind=='dabits'
                       else 32 if int(kind[-1])==rank else 16)
                offset=18
            with (chunk/'native.log').open('xb') as log:
                child=subprocess.run(args,cwd=own,env=env,stdout=log,stderr=subprocess.STDOUT,
                                     timeout=150,preexec_fn=limits)
            if child.returncode:
                raise RuntimeError('FORMAL_NATIVE_GENERATION_FAILED')
            if not raw.exists() or raw.stat().st_size<offset+n*width:
                raise RuntimeError('SHORT_NATIVE_SOURCE')
            if not primitive.startswith('KKOT'):
                with raw.open('rb') as src:
                    if src.read(offset) != bytes.fromhex('0a000000000000005a325e31323880000000'):
                        raise RuntimeError('NATIVE_RING_HEADER_MISMATCH')
            if primitive.startswith('KKOT') and raw.stat().st_size!=n*width:
                raise RuntimeError('KKOT_WIDTH_MISMATCH')
            with raw.open('rb') as src:
                src.seek(offset);remaining=n
                while remaining:
                    amount=min(remaining,2048)
                    block=src.read(amount*width)
                    if len(block)!=amount*width:
                        raise RuntimeError('SHORT_NATIVE_CHUNK')
                    if primitive=='daBits':
                        dense=bytearray()
                        for j in range(0,len(block),24):
                            bit=int.from_bytes(block[j+16:j+24],'little')
                            if bit not in (0,1):
                                raise RuntimeError('NATIVE_DABIT_BOOLEAN_WIDTH')
                            dense.extend(bytes((bit,))+block[j:j+16])
                        block=bytes(dense)
                    elif role=='edge' and primitive.startswith('KKOT'):
                        if any(v>=int(primitive[4:]) for v in block[1::2]):
                            raise RuntimeError('KKOT_CHOICE_RANGE')
                    sink.write(block);payload_hash.update(block);file_hash.update(block)
                    remaining-=amount
            sink.flush();os.fsync(sink.fileno())
            lineage.update(canonical(dict(offset=count,count=n,port=port,
                native_log_sha256=sha(chunk/'native.log'))).encode())
            count+=n
            # Native producer outputs are private intermediates, never old pools.
            if raw.is_relative_to(own):raw.unlink()
            for extra in (own/'Player-Data').rglob('*'):
                if extra.is_file():extra.unlink()
            emit('CHUNK_STORED',count=count,role=role)
        else:
            raise RuntimeError('UNSEALED_FORMAL_SOURCE')
    width=config['record_bytes']
    if output.stat().st_size != header_bytes+count*width:
        raise RuntimeError('FINAL_ROLE_LAYOUT')
    body=dict(version=1,generation_id=config['generation'],fresh_session_id=config['session'],
        primitive=primitive,count=count,compatibility_sha256=config['compatibility_sha256'],origin='FORMAL_FRESH',
        validation_scope='CORRELATION_AND_FRESHNESS',role=role,producer_id=config['producer_id'],
        binary_sha256=config['binary_sha256'],source_sha256=config['source_sha256'],
        source=dict(path=str(output),count=count,record_bytes=width,header_bytes=header_bytes),
        payload_sha256=payload_hash.hexdigest(),file_sha256=file_hash.hexdigest(),
        lineage=[dict(root_id=lineage.hexdigest(),start=0,end=count)],state='SEALED_UNALLOCATED',consumed_records=0)
    receipt=dict(body=body,mac=hmac.new(key,canonical(body).encode(),hashlib.sha256).hexdigest())
    (own/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    emit('SEALED',receipt=receipt)


if __name__=='__main__':
    try:main()
    except Exception as error:
        # Logs remain own-role; protocol and key bytes never enter a shared error.
        code=(str(error) if isinstance(error,RuntimeError) and str(error).replace('_','').isalnum()
              else 'NATIVE_TIMEOUT' if isinstance(error,subprocess.TimeoutExpired) else 'ROLE_FAILURE')
        emit('FAILED',category=type(error).__name__,code=code)
        raise SystemExit(2)
