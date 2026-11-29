"""Own-role adapter for the pinned BFV/JL workers. No joint prepare().

Native AUDIT records terminate inside this role, never on the coordinator pipe.
TEST opening is performed by a different executable on a sacrificial namespace.
This module uses only the previously installed Python standard library.
"""
import ctypes
import hashlib
import hmac
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
PINS = {'bfv_worker': '4ff06ae491f2bdf69528f277702d644db4a0c5c95a68360d94b54d4389b72aee',
        'jl_worker': 'b6afd87fb2eff4a7b94f55d2a20049049987a657fc34a1d453ffbea118c30fc3'}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(65536), b''):
            h.update(block)
    return h.hexdigest()


def isolate(readonly, writable):
    """Mandatory Linux Landlock ABI >= 3; no broad workspace permission."""
    c = ctypes.CDLL(None, use_errno=True)
    if c.syscall(444, 0, 0, 1) < 3:
        raise RuntimeError('LANDLOCK_ABI_UNAVAILABLE')
    class Rules(ctypes.Structure):
        _fields_ = [('handled', ctypes.c_uint64)]
    class PathRule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [('allowed', ctypes.c_uint64), ('parent', ctypes.c_int32)]
    all_access = (1 << 15) - 1
    ro = 1 | 4 | 8
    rules = Rules(all_access)
    fd = c.syscall(444, ctypes.byref(rules), ctypes.sizeof(rules), 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), 'landlock create')
    try:
        for path, access in [(p, ro) for p in readonly] + [(p, all_access) for p in writable]:
            path = Path(path).resolve(strict=True)
            if not path.is_dir():
                access &= 1 | 2 | 4 | (1 << 14)
            parent = os.open(str(path), os.O_PATH | os.O_CLOEXEC)
            try:
                rule = PathRule(access, parent)
                if c.syscall(445, fd, 1, ctypes.byref(rule), 0):
                    raise OSError(ctypes.get_errno(), 'landlock rule')
            finally:
                os.close(parent)
        if c.prctl(38, 1, 0, 0, 0) or c.syscall(446, fd, 0):
            raise OSError(ctypes.get_errno(), 'landlock restrict')
        c.prctl(4, 0, 0, 0, 0)
    finally:
        os.close(fd)


def emit(kind, **fields):
    print(canonical(dict(kind=kind, **fields)), flush=True)


class Worker:
    def __init__(self, name, args, own):
        self.log = (own/(name+'.stderr')).open('xb')
        self.p = subprocess.Popen([str(own/name)] + args,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
            text=True, bufsize=1, env={'PATH': '/usr/bin:/bin', 'OMP_NUM_THREADS': '1'})

    def read(self, label, count=None):
        line = self.p.stdout.readline(4000000)
        parts = line.split()
        if not parts or parts[0] != label or (count is not None and len(parts)-1 != count):
            # Never put unexpected native records (potential secrets) in errors.
            raise RuntimeError('NATIVE_PROTOCOL_LABEL_OR_LENGTH_FAILURE:'+label)
        return parts[1:]

    def send(self, text):
        self.p.stdin.write(text+'\n')
        self.p.stdin.flush()

    def close(self):
        if self.p.poll() is None:
            self.send('EXIT')
            self.read('BYE')
            self.p.wait(timeout=5)
        if self.p.returncode:
            raise RuntimeError('NATIVE_EXIT_FAILURE')
        self.log.close()


def main():
    config = json.loads(Path(sys.argv[1]).read_text())
    own, wire = Path(config['own']), Path(config['wire'])
    role, origin = config['role'], config['origin']
    if origin not in ('FRESH_COMPONENT_TEST', 'FORMAL_FRESH'):
        raise RuntimeError('UNKNOWN_ORIGIN')
    if own.parent.name != origin+'_'+config['session']:
        raise RuntimeError('TEST_PRODUCTION_NAMESPACE_MISMATCH')
    # Open exactly this role's final sink before entering the Linux-only sandbox.
    # DrvFS remains outside native process access; no opposite-role fd is inherited.
    payload = Path(config['payload'])
    output_sink = payload.open('xb')
    for name, pin in PINS.items():
        if sha(ROOT/'runtime_dependencies/perf_opt2_frozen/bin'/name) != pin:
            raise RuntimeError('BINARY_PIN_MISMATCH')
        shutil.copyfile(ROOT/'runtime_dependencies/perf_opt2_frozen/bin'/name, own/name)
        (own/name).chmod(0o700)
    # DrvFS file-inode rules are not stable across reopen on this installation.
    # Stage only this role's dependencies, then allow its directory as a whole.
    # No process ever stages the other role's factors or authentication key.
    key_path = own/'receipt.key'
    with key_path.open('xb') as f:
        f.write(Path(config['key_path']).read_bytes())
    for letter, original in list(config['static'].items()):
        target = own/(letter+'.bin')
        with Path(original).open('rb') as src, target.open('xb') as dst:
            shutil.copyfileobj(src, dst, 65536)
        config['static'][letter] = str(target)
    static = [Path(p) for p in config['static'].values()]
    isolate(['/usr', '/lib', '/lib64', '/etc/ld.so.cache', '/dev/urandom', '/dev/null',
        ], [own, wire])
    # Exercise denial using an existing opposite-role sentinel, without secrets.
    try:
        Path(config['other_sentinel']).read_bytes()
    except PermissionError:
        pass
    else:
        raise RuntimeError('ROLE_FILESYSTEM_ISOLATION_FAILURE')
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_FSIZE, (512 << 20, 512 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (850, 850))
    os.nice(15)
    for letter, path in config['static'].items():
        if sha(path) != config['static_hashes'][letter]:
            raise RuntimeError('STATIC_IDENTITY_MISMATCH')
    bfv = Worker('bfv_worker', ['--'+role, str(wire), ','.join(map(str, config['primes']))], own)
    ready = bfv.read('READY')
    if ready[0] != role.upper():
        raise RuntimeError('BFV_ROLE_MISMATCH')
    if role == 'edge':
        bfv.read('COEFF_MODULUS')
    # Public-key files are the only BFV setup evidence exported.
    key_hashes = {p.name: sha(p) for p in sorted(wire.glob('channel_*.?k'))}
    emit('BFV_READY', public_keys=key_hashes, pid=bfv.p.pid)
    jl = Worker('jl_worker', ['--'+role], own)
    ready = jl.read('READY')
    if ready[0] != role.upper():
        raise RuntimeError('JL_ROLE_MISMATCH')
    public_jl = ready[2:4] if role == 'cloud' else []
    if role == 'cloud' and (len(public_jl) != 2 or int(public_jl[0]).bit_length() < 3072):
        raise RuntimeError('JL_KEY_SIZE')
    emit('JL_READY', public_key=public_jl, pid=jl.p.pid)
    if role == 'cloud':
        bfv.send('PRECOMPUTE')
        for i in range(len(config['primes'])):
            if int(bfv.read('W0_CHANNEL_PROGRESS')[0]) != i+1:
                raise RuntimeError('BFV_PRECOMPUTE_ORDER')
        bfv.read('W0_PRECOMPUTED')
    else:
        import array
        vals = []
        for letter in ('A', 'B'):
            a = array.array('q')
            with Path(config['static'][letter]).open('rb') as f:
                a.fromfile(f, 16384 if letter == 'A' else 8192)
            vals.extend(map(str, a))
        jl.send('LOAD_PRIVATE '+' '.join(vals))
        if list(map(int, jl.read('PRIVATE_LOADED'))) != [16384, 8192]:
            raise RuntimeError('JL_STATIC_DIMENSIONS')
        del vals
    emit('PREPARED')
    count = 0
    digest_state = hashlib.sha256()
    with output_sink as out:
        for command_line in sys.stdin:
            command = json.loads(command_line)
            op = command['op']
            if op == 'SEAL':
                if count != config['count']:
                    raise RuntimeError('INCOMPLETE_BATCH')
                break
            if count >= config['count']:
                raise RuntimeError('BATCH_QUOTA_EXHAUSTED')
            if op == 'BEGIN' and role == 'edge':
                bfv.send('CALL'); meta = bfv.read('INPUT_READY')
                re = list(map(int, bfv.read('AUDIT_RE', 2048)))
                emit('INPUT_READY', wire_bytes=int(meta[3]))
            elif op == 'ENCRYPT' and role == 'cloud':
                jl.send('ENCRYPT'); encrypted = jl.read('INPUT_CIPHERTEXTS', 2048)
                rc = list(map(int, jl.read('AUDIT_RC', 2048)))
                jl.read('ENCRYPT_SECONDS')
                emit('JL_INPUT', ciphertexts=encrypted)
            elif op == 'EVAL' and role == 'cloud':
                bfv.send('EVAL')
                for i in range(len(config['primes'])):
                    if int(bfv.read('CHANNEL_PROGRESS')[0]) != i+1:
                        raise RuntimeError('BFV_EVAL_ORDER')
                pc = list(map(int, bfv.read('AUDIT_PC', 1024)))
                meta = bfv.read('CLOUD_DONE')
                emit('BFV_OUTPUT', wire_bytes=int(meta[4]))
            elif op == 'EVAL' and role == 'edge':
                jl.send('EVAL '+' '.join(command['public_key']+command['ciphertexts']))
                for i in range(8):
                    if int(jl.read('A_PROGRESS')[0]) != i+1:
                        raise RuntimeError('JL_A_ORDER')
                for i in range(8):
                    if int(jl.read('B_PROGRESS')[0]) != (i+1)*128:
                        raise RuntimeError('JL_B_ORDER')
                masked = jl.read('MASKED_OUTPUT', 1024)
                te = list(map(int, jl.read('AUDIT_TE', 1024)))
                stats = jl.read('EDGE_STATS')
                if list(map(int, stats[:5])) != [16384, 8192, 1024, 1024, 1024]:
                    raise RuntimeError('JL_FRESHNESS_COUNTS')
                emit('JL_OUTPUT', ciphertexts=masked)
            elif op == 'DECRYPT' and role == 'cloud':
                jl.send('DECRYPT '+' '.join(command['ciphertexts']))
                tc = list(map(int, jl.read('CLOUD_SHARE', 1024)))
                jl.read('DECRYPT_SECONDS')
                raw = b''.join(v.to_bytes(16, 'little') for v in rc+pc+tc)
                out.write(raw); digest_state.update(raw)
                del rc, pc, tc
                count += 1; out.flush(); os.fsync(out.fileno())
                emit('ROW_STORED', count=count)
            elif op == 'DECRYPT' and role == 'edge':
                bfv.send('DECRYPT')
                for i in range(len(config['primes'])):
                    bfv.read('CHANNEL_'+str(i), 1024)
                bfv.read('CRT_Z', 1024)
                pe = list(map(int, bfv.read('EDGE_SHARE', 1024)))
                done = bfv.read('EDGE_DONE')
                if int(done[4]) <= 0:
                    raise RuntimeError('BFV_NOISE_EXHAUSTED')
                raw = b''.join(v.to_bytes(16, 'little') for v in re+pe+te)
                out.write(raw); digest_state.update(raw)
                del re, pe, te
                count += 1; out.flush(); os.fsync(out.fileno())
                emit('ROW_STORED', count=count)
            else:
                raise RuntimeError('INVALID_ROLE_COMMAND')
        else:
            raise RuntimeError('UNSEALED_SESSION')
    bfv.close(); jl.close()
    digest = digest_state.hexdigest()
    body = dict(version=1, generation_id=config['generation'], fresh_session_id=config['session'],
        primitive=config['primitive'], count=count, compatibility_sha256=config['compatibility_sha256'],
        origin=origin, validation_scope='CORRELATION_AND_FRESHNESS' if origin == 'FORMAL_FRESH'
            else 'CORRELATION_AND_FRESHNESS_TEST_ONLY', role=role, producer_id=config['producer_id'],
        binary_sha256=config['binary_sha256'], source_sha256=config['source_sha256'],
        source=dict(path=str(payload), count=count, header_bytes=0, record_bytes=65536),
        payload_sha256=digest, file_sha256=digest,
        lineage=[dict(root_id=hashlib.sha256((config['session']+role+canonical(key_hashes)+canonical(public_jl)).encode()).hexdigest(),start=0,end=count)],
        state='SEALED_UNALLOCATED', consumed_records=0)
    receipt = dict(body=body, mac=hmac.new(key_path.read_bytes(), canonical(body).encode(), hashlib.sha256).hexdigest())
    (own/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    key_path.unlink()
    for path in static:
        path.unlink()
    emit('SEALED', receipt=receipt)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        # Only controlled failure categories: never stringify native data.
        emit('FAILED', error_type=type(error).__name__,
             reason=str(error) if isinstance(error, (RuntimeError, OSError)) else 'ROLE_EXCEPTION')
        raise SystemExit(2)
