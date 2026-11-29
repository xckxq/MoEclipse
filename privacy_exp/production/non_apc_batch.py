"""Bounded formal native batches; relay public metadata only, no TEST opening."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import select
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid

PROD=Path(__file__).resolve().parent;HERE=PROD.parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from apc_role import canonical,sha
from apc_batch_v2 import save


def read(child,expected,deadline):
    line=bytearray()
    while not line.endswith(b'\n'):
        if not select.select([child.stdout],[],[],max(0,deadline-time.monotonic()))[0]:
            raise TimeoutError('FORMAL_ROLE_TIMEOUT')
        byte=os.read(child.stdout.fileno(),1)
        if not byte:raise RuntimeError('FORMAL_ROLE_EXIT_BEFORE_'+expected)
        line.extend(byte)
        if len(line)>16384:raise RuntimeError('ROLE_METADATA_LIMIT')
    value=json.loads(line)
    if value.get('kind')!=expected:raise RuntimeError('FORMAL_ROLE_PROTOCOL_FAILURE:'+str(value.get('category')))
    return value


class PortLifecycle:
    """One native pair per family; rotate outside automatic client ports.

    The family lock spans native exit and role sealing. A persisted cursor and
    /proc TCP inspection exclude connections in flight and TIME_WAIT even
    across batches. No system networking settings or native bodies change.
    """
    def __init__(self, primitive):
        self.start,self.stop=((4000,6000) if primitive=='KKOT8' else (6000,8000)
                              if primitive=='KKOT16' else (8000,10000))
        low,high=map(int,Path('/proc/sys/net/ipv4/ip_local_port_range').read_text().split())
        if not (self.stop<=low or self.start>high):
            raise RuntimeError('PRODUCER_PORTS_OVERLAP_EPHEMERAL_RANGE')
        family=primitive if primitive.startswith('KKOT') else 'Semi2k'
        self.lock=(PROD/('native_port_'+family+'.lock')).open('a+')
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.cursor=PROD/('native_port_'+family+'.json')
        self.next=(json.loads(self.cursor.read_bytes())['next'] if self.cursor.exists() else self.start)

    def allocate(self):
        deadline=time.monotonic()+130
        while time.monotonic()<deadline:
            occupied=set()
            for table in ('/proc/net/tcp','/proc/net/tcp6'):
                for line in Path(table).read_text().splitlines()[1:]:
                    fields=line.split()
                    occupied.update(int(fields[i].rsplit(':',1)[1],16) for i in (1,2))
            ports=list(range(self.start,self.stop-2,3))
            ordered=[p for p in ports if p>=self.next]+[p for p in ports if p<self.next]
            for port in ordered:
                if any(port+i in occupied for i in (0,1,2)):continue
                sockets=[]
                try:
                    for i in (0,1,2):
                        s=socket.socket();sockets.append(s);s.bind(('0.0.0.0',port+i))
                    self.next=port+3 if port+5<self.stop else self.start
                    save(self.cursor,dict(next=self.next,allocated=port,time=time.time()))
                    return port
                except OSError:pass
                finally:
                    for s in sockets:s.close()
            time.sleep(.25)
        raise RuntimeError('NO_NATIVE_PORT_BLOCK_AFTER_TCP_DRAIN')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--primitive',required=True)
    parser.add_argument('--count',type=int,required=True);parser.add_argument('--session',required=True)
    args=parser.parse_args()
    ports=PortLifecycle(args.primitive)
    config=json.loads((HERE/'config/non_apc_production.json').read_bytes())
    admission=json.loads((PROD/'non_apc_admission.json').read_bytes())
    source_hash=hashlib.sha256((sha(PROD/'non_apc_role.py')+sha(Path(__file__))).encode()).hexdigest()
    if not admission['PASS'] or admission['source_sha256']!=source_hash:
        raise RuntimeError('NON_APC_PRODUCER_NOT_ADMITTED')
    if args.primitive not in config['targets'] or not 1<=args.count<=67108864:
        raise RuntimeError('FIXED_FORMAL_QUOTA_REQUIRED')
    root=Path(config['storage_linux'])/('FORMAL_NON_APC_'+args.session)
    root.mkdir(mode=0o700)
    generation=uuid.uuid4().hex
    basis=config['primitives'][args.primitive]
    report=dict(state='STARTED',origin='FORMAL_FRESH',primitive=args.primitive,session=args.session,
        generation=generation,count=args.count,source_sha256=source_hash,binary_sha256=basis['binary_sha256'],
        coordinator_opened_material=False,committed_records=0,started=time.time(),path=str(root))
    save(root/'batch.json',report)
    for role in ('cloud','edge'):
        (root/role).mkdir();(root/role/'isolation.sentinel').write_text('nonsecret denial probe')
    processes={};logs=[];started=time.monotonic()
    try:
        for role in ('cloud','edge'):
            own=root/role
            ident=config['receipt_identities'][role]
            worker=dict(basis,role=role,own=str(own),session=args.session,generation=generation,count=args.count,
                record_bytes=basis['record_bytes'][role],producer_id=ident['producer_id'],key_path=ident['key_linux'],
                source_sha256=source_hash,primitive=args.primitive,
                peer_sentinel=str(root/('edge' if role=='cloud' else 'cloud')/'isolation.sentinel'))
            save(own/'config.json',worker)
            log=(own/'adapter.log').open('xb');logs.append(log)
            processes[role]=subprocess.Popen([sys.executable,'-B',str(PROD/'non_apc_role.py'),str(own/'config.json')],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,start_new_session=True,
                env={'PATH':'/usr/bin:/bin','PYTHONDONTWRITEBYTECODE':'1'})
        for role,child in processes.items():
            if read(child,'READY',time.monotonic()+30)['role']!=role:raise RuntimeError('ROLE_BINDING')
        count=0
        while count<args.count:
            if (PROD/'STOP_NON_APC.json').exists():raise RuntimeError('NON_APC_STOP_LATCH')
            n=min(65536,args.count-count);port=ports.allocate()
            wire=(canonical(dict(op='GENERATE',count=n,port=port))+'\n').encode()
            for child in processes.values():child.stdin.write(wire);child.stdin.flush()
            for child in processes.values():
                if read(child,'CHUNK_STORED',time.monotonic()+180)['count']!=count+n:
                    raise RuntimeError('PAIRED_GENERATION_COUNT_MISMATCH')
            count+=n;report['committed_records']=count
            report['elapsed_seconds']=time.monotonic()-started
            save(root/'batch.json',report)
        receipts={}
        for child in processes.values():child.stdin.write(b'{"op":"SEAL"}\n');child.stdin.flush()
        for role,child in processes.items():
            receipts[role]=read(child,'SEALED',time.monotonic()+30)['receipt']
            if child.wait(timeout=10):raise RuntimeError('ROLE_SEAL_FAILURE')
        save(root/'receipts.json',receipts)
        report.update(state='SEALED',elapsed_seconds=time.monotonic()-started,
            payload_bytes=args.count*sum(basis['record_bytes'].values()),native_processes_exited=True)
        save(root/'batch.json',report)
        print(canonical(dict(state='SEALED',path=str(root),primitive=args.primitive,count=args.count)),flush=True)
    except BaseException as error:
        report.update(state='STOPPED',failure=str(error),elapsed_seconds=time.monotonic()-started)
        save(root/'batch.json',report)
        raise
    finally:
        for child in processes.values():
            if child.poll() is None:
                try:os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                child.wait(timeout=10)
        for log in logs:log.close()
        # Successful role files are formal stock. Never clean them as TEST data.


if __name__=='__main__':main()
