"""Original compiled front/readout VM with finite, one-use material streams.

The allocator remains trusted and keeps the two role directories separate.
Only the child-native measured consumption can commit a paired ledger claim.
No snapshot staging, FIFO replay or fallback producer is present here.
"""
from __future__ import annotations
import errno
import hashlib
import itertools
import json
import os
from pathlib import Path
import secrets
import select
import signal
import socket
import subprocess
import tempfile
import shutil
import time

from privacy_exp.runtime.full16_binding import NativeIdentity

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parent
HEADER=bytes.fromhex('0a000000000000005a325e31323880000000')
Q=1<<128


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def program_digest(build,program):
    build=Path(build)
    files=[('Programs/Bytecode/'+p.name,p) for p in (build/'Programs/Bytecode').glob('*.bc')]
    files.append(('Programs/Schedules/'+program+'.sch',build/'Programs/Schedules'/(program+'.sch')))
    value=''.join(name+'\t'+sha(path)+'\n' for name,path in sorted(files))
    return hashlib.sha256(value.encode()).hexdigest()


def available_port(offsets=(0,1,2,3),*,start=10031,stop=28000):
    # Four-port block, wildcard bind, no probes sent to existing processes.
    for port in range(start,stop,7):
        probes=[]
        try:
            for offset in offsets:
                probe=socket.socket();probes.append(probe);probe.bind(('0.0.0.0',port+offset))
            return port
        except OSError:pass
        finally:
            for probe in probes:probe.close()
    raise RuntimeError('no isolated VM port block')


def finish_finite_fifo_delivery(processes,own_roots,streams,deadline):
    """Keep completed writers open until native readers finish opening/reading.

    The accounting wrapper keeps a read descriptor before forking the VM. Thus
    a tiny grant can fit into its FIFO before the VM opens its own read end.
    Early writer close would strand that later blocking open. No additional
    bytes are sent here; EOF is released after the VM exits, so the original
    wrapper can dispose of its granted padding and authenticate the same ACK.
    """
    while True:
        complete=True
        for process,own in zip(processes,own_roots):
            code=process.poll()
            if code not in (None,0):raise RuntimeError('native VM failed before FIFO EOF')
            if code==0:continue
            children_path=Path(f'/proc/{process.pid}/task/{process.pid}/children')
            try:children=children_path.read_text().split()
            except FileNotFoundError:children=[]
            active=False
            for pid in children:
                try:state=(Path('/proc')/pid/'stat').read_text().rsplit(')',1)[1].split()[0]
                except FileNotFoundError:continue
                active=active or state!='Z'
            # The guard's exit report also rules out the pre-fork empty-child
            # interval and a VM that started/exited between observations.
            if active or not (Path(own)/'vm_fifo_reads.tsv').is_file():complete=False
        if complete:break
        if time.monotonic()>=deadline:raise TimeoutError('finite VM native completion deadline')
        time.sleep(.002)
    for stream in streams:
        if stream['fd'] is not None:os.close(stream['fd']);stream['fd']=None


class FiniteVM:
    def __init__(self,bindings,allocation_for,*,timeout=180):
        self.bindings,self.allocation_for,self.timeout=bindings,allocation_for,timeout

    def run(self,*,directory,layer,stage,build,program,public,inputs,cost):
        if os.name=='nt':raise RuntimeError('use validated WSL interpreter')
        root=Path(directory);root.mkdir(parents=True,exist_ok=False)
        vm=ROOT/'external/MP-SPDZ/semi2k-party.x'
        accounting=bool(getattr(self.bindings,'formal_role_isolation',False))
        binary=HERE/('build/fresh_vm_accounting/fresh_vm' if accounting else 'build/fresh_vm/fresh_vm')
        guard=HERE/'build/fresh_vm/finite_vm_io.so'
        vmhash,binhash,guardhash=map(sha,(vm,binary,guard))
        build_pin=json.loads((HERE/('reports/fresh_vm_accounting_build.json' if accounting else 'reports/fresh_vm_build.json')).read_bytes())
        if not build_pin['PASS']:raise RuntimeError('VM wrapper private build has not passed compilation')
        for path,digest in build_pin['files'].items():
            if sha(HERE/path)!=digest:raise RuntimeError('VM wrapper source/binary differs from reviewed build: '+path)
        libraryhash=sha(vm.parent/'libSPDZ.so')
        tapehash=program_digest(build,program)
        logical=dict(triples=cost['triples'],bits=cost['bits'],
            input0=cost['input_owners'][0],input1=cost['input_owners'][1])
        operations={};processes=[];handles=[];streams=[];events=[];fifo_roots=[]
        began=time.monotonic();timeout=began+self.timeout;last_progress=0
        observer=getattr(self.bindings,'native_capture',None)
        from privacy_exp.runtime.own_observations import cloud_words,cloud_file
        suffix=getattr(self.bindings,'observation_attempt_suffix','')
        cloud_words(self.bindings,layer,'VM_'+stage+'_input'+suffix,'own_input_share',inputs['cloud'])
        capture=observer.open('VM_'+stage,layer,vm) if observer else None
        hardened=bool(getattr(self.bindings,'formal_role_isolation',False))
        if hardened:
            for role in ('cloud','edge'):
                (root/role).mkdir();(root/role/'isolation.sentinel').write_text('peer denial probe')
        try:
            port=available_port()
            for rank,role in enumerate(('cloud','edge')):
                own=root/role
                if not hardened:own.mkdir()
                pd=own/'Player-Data';pd.mkdir();material=pd/'2-DR-128';material.mkdir()
                fifo_root=Path(tempfile.mkdtemp(prefix='privacy_vm_'+role+'_',dir='/tmp'))
                fifo_roots.append(fifo_root)
                programs=own/'Programs';programs.mkdir()
                for sub in ('Bytecode','Schedules'):
                    if hardened:shutil.copytree(Path(build)/'Programs'/sub,programs/sub)
                    else:(programs/sub).symlink_to(Path(build)/'Programs'/sub,target_is_directory=True)
                (programs/'Public-Input').mkdir()
                (programs/'Public-Input'/program).write_text('\n'.join(map(str,public))+'\n')
                (pd/f'Input-P{rank}-0').write_text('\n'.join(str(x-Q if x>=Q//2 else x) for x in inputs[role])+'\n')
                table=[]
                for key,n in logical.items():
                    if not n:continue
                    name=(('Triples' if key=='triples' else 'Bits')+f'-DR-P{rank}-T0'
                          if key in ('triples','bits') else f'Inputs-DR-P{rank}-{key[-1]}-T0')
                    fifo=fifo_root/name;os.mkfifo(fifo,0o600)
                    (material/name).symlink_to(fifo)
                    context=own/(key+'.ack')
                    physical=((n+100)//101)*101
                    width=48 if key=='triples' else 16 if key=='bits' else 32 if key=='input'+str(rank) else 16
                    table.append(f'{key} {n} {physical} {width} {name} {context}')
                    streams.append(dict(path=fifo,key=key,role=role,fd=None,
                        pending=memoryview(b''),done=False,sent=0))
                (own/'channels.tsv').write_text('\n'.join(table)+'\n')
                # Zero-use files contain no one-time payload; never an old pool.
                for name in (f'Triples-DR-P{rank}-T0',f'Bits-DR-P{rank}-T0',
                             f'Inputs-DR-P{rank}-0-T0',f'Inputs-DR-P{rank}-1-T0'):
                    if not (material/name).exists():(material/name).write_bytes(HEADER)
                err=(own/'wrapper.stderr').open('xb');handles.append(err)
                env={k:v for k,v in os.environ.items() if k!='LD_PRELOAD' and not k.startswith('PRIME_REPLAY')
                     and k not in ('BENCHMARK_REPLAY_ONLY','PRIME_MATERIAL_STREAM')}
                if capture:
                    env=capture.environment(role,env)
                    library=env.pop('LD_PRELOAD',None)
                    if role=='cloud':
                        env['PRIVACY_VM_CAPTURE_LIBRARY']=library
                        env['PRIVACY_VM_CAPTURE_LIBRARY_SHA256']=sha(library)
                executable,local_vm,local_guard=binary,vm,guard
                enter=None
                if hardened:
                    from privacy_exp.runtime.native_isolation import preexec,stage_vm
                    executable,local_vm,local_guard=stage_vm(own,binary,vm,guard,env,capture=bool(capture and role=='cloud'))
                    enter=preexec(own,root/('edge' if role=='cloud' else 'cloud')/'isolation.sentinel',
                        extra_writable=[fifo_root],extra_readonly=[local_vm.parent],require_catalog=False)
                process=subprocess.Popen(['/usr/bin/nice','-n','15',str(executable),str(rank),str(port),program,
                    str(local_vm),vmhash,tapehash,str(local_guard),guardhash,str(own/'channels.tsv')],
                    cwd=own,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,
                    text=True,bufsize=1,start_new_session=True,preexec_fn=enter,
                    pass_fds=(capture.sink_fd,) if capture and role=='cloud' and capture.sink_fd is not None else ())
                processes.append(process)
            for rank,role in enumerate(('cloud','edge')):
                process=processes[rank]
                if not select.select([process.stdout],[],[],max(.01,timeout-time.monotonic()))[0]:
                    raise TimeoutError('native VM wrapper readiness deadline')
                line=process.stdout.readline()
                if line.strip()!=f'READY {process.pid}':raise RuntimeError('pinned VM wrapper failed before READY')
            # Loader, isolation and pinned-program checks must all pass before
            # burning any material interval. The wrapper blocks until RUN.
            for key,n in logical.items():
                if not n:continue
                physical=((n+100)//101)*101
                operation=f'{stage}_{key}_used{n}_VM{vmhash}_P{tapehash}_LIB{libraryhash}'
                allocation=self.allocation_for(layer,stage,key,physical)
                op=self.bindings.bind(layer,operation,allocation,physical)
                for rank,role in enumerate(('cloud','edge')):
                    width=48 if key=='triples' else 16 if key=='bits' else 32 if key=='input'+str(rank) else 16
                    if op.readers[role].width!=width:raise RuntimeError('native material tuple width mismatch')
                operations[key]=op
            for stream in streams:
                op=operations[stream['key']];reader=op.readers[stream['role']]
                stream.update(reader=reader,claim=op.claim_id,
                    blocks=iter(itertools.chain((HEADER,),reader.blocks(op.claim_id))))
            for rank,role in enumerate(('cloud','edge')):
                process=processes[rank]
                for key,op in operations.items():
                    op.context_file(role,root/role/(key+'.ack'),NativeIdentity(process.pid,binhash,secrets.token_bytes(32)))
            for process in processes:process.stdin.write('RUN\n');process.stdin.flush()
            while any(not stream['done'] for stream in streams):
                for process in processes:
                    if process.poll() not in (None,0):raise RuntimeError('native VM/FIFO failed; inspect '+str(root))
                now=time.monotonic()
                if now-last_progress>=5:
                    progress=dict(layer=layer,stage=stage,state='DELIVERING_FINITE_MATERIAL',
                        elapsed_seconds=now-began,wall_limit_seconds=self.timeout,
                        wrapper_exit_codes=[p.poll() for p in processes],
                        streams=[dict(role=s['role'],key=s['key'],sent_bytes=s['sent'],done=s['done']) for s in streams])
                    temporary=root/'progress.tmp';temporary.write_text(json.dumps(progress)+'\n');temporary.replace(root/'progress.json')
                    last_progress=now
                if now>=timeout:raise TimeoutError('finite VM material deadline')
                for stream in streams:
                    if stream['done']:continue
                    if stream['fd'] is None:
                        try:stream['fd']=os.open(stream['path'],os.O_WRONLY|os.O_NONBLOCK)
                        except OSError as error:
                            if error.errno==errno.ENXIO:continue
                            raise
                    if not stream['pending']:
                        try:stream['pending']=memoryview(next(stream['blocks']))
                        except StopIteration:
                            stream['done']=True;continue
                    try:
                        count=os.write(stream['fd'],stream['pending'])
                        if count<=0:raise IOError('finite FIFO made no progress')
                        stream['sent']+=count;stream['pending']=stream['pending'][count:]
                    except BlockingIOError:pass
                # Bounded readiness wait, without SQLite calls in other threads.
                writable=[s['fd'] for s in streams if s['fd'] is not None and not s['done']]
                if writable:select.select([],writable,[],.002)
                else:time.sleep(.002)
            finish_finite_fifo_delivery(processes,[root/r for r in ('cloud','edge')],streams,timeout)
            for process in processes:
                remaining=max(.01,timeout-time.monotonic())
                out,_=process.communicate(timeout=remaining)
                if process.returncode:raise RuntimeError('native VM receipt failed; inspect '+str(root))
                event=json.loads(out)
                if event['event']!='PRIVACY_VM_DONE' or event['VM_sha256']!=vmhash or event['program_sha256']!=tapehash:
                    raise RuntimeError('VM receipt identity mismatch')
                if event['shared_library_sha256']!=libraryhash:raise RuntimeError('VM shared-library identity mismatch')
                if event['actual_logical_records']!={k:logical[k] for k in logical}:
                    # Native output includes the four zero-use types as well.
                    raise RuntimeError('VM actual logical usage differs')
                if accounting:
                    for key,op in operations.items():
                        actual=event['actual_native_fifo_read_bytes'][key]
                        discarded=event['discarded_padding_bytes'][key]
                        width=op.readers['cloud' if len(events)==0 else 'edge'].width
                        minimum=18+((logical[key]*(3 if key=='triples' else 1)+100)//101)*101*(16 if key=='triples' else width)
                        if (actual<minimum or discarded<0 or
                                actual+discarded!=18+(op.claim['end']-op.claim['start'])*width):
                            raise RuntimeError('VM read and explicit padding disposal differ from complete grant')
                events.append(event)
                for receipt in event['material_acks']:
                    op=next(v for v in operations.values() if v.claim_id==receipt['claim_id'])
                    op.accept_native_ack(receipt)
            if not all(op.committed for op in operations.values()):raise RuntimeError('missing paired VM ACK')
            if capture:
                capture.pid=events[0]['vm_pid']
                capture.checkpoint('VM_'+stage,operations=list(operations.values()))
                capture.finish(success=True)
            own_output=root/'cloud/Player-Data/Binary-Output-P0-0'
            if own_output.exists():cloud_file(self.bindings,layer,'VM_'+stage+'_output','own_intermediate',own_output)
            report=dict(PASS=True,layer=layer,stage=stage,program=program,VM_sha256=vmhash,
                program_sha256=tapehash,events=events,streams=[dict(path=str(s['path']),
                    bytes=s['sent'],header_bytes=18) for s in streams],finite_only=True,
                material_generated=False,historical_material_consumed=False)
            (root/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
            return report
        except BaseException as error:
            # Record state BEFORE closing FIFO writers. Cleanup-induced EOF must
            # never be confused with the native failure that triggered cleanup.
            processes_before_cleanup=[]
            for process in processes:
                children=[]
                children_path=Path(f'/proc/{process.pid}/task/{process.pid}/children')
                if children_path.exists():
                    for pid in children_path.read_text().split():
                        stat=Path('/proc')/pid/'stat'
                        try:children.append(dict(pid=int(pid),stat=stat.read_text()))
                        except FileNotFoundError:pass
                processes_before_cleanup.append(dict(pid=process.pid,exit_code=process.poll(),children=children))
            (root/'failure.json').write_text(json.dumps(dict(error=repr(error),no_implicit_retry=True,
                elapsed_seconds=time.monotonic()-began,wall_limit_seconds=self.timeout,
                processes_before_fifo_close=processes_before_cleanup,
                streams=[dict(role=s['role'],key=s['key'],sent_bytes=s['sent'],done=s['done']) for s in streams],
                native_logs_before_fifo_close={r:dict(bytes=(root/r/'vm.log').stat().st_size,
                    sha256=sha(root/r/'vm.log'),rewind_assertion_present='BufferBase::try_rewind()' in (root/r/'vm.log').read_text(errors='replace'))
                    for r in ('cloud','edge') if (root/r/'vm.log').exists()}),indent=2)+'\n')
            raise
        finally:
            for stream in streams:
                if stream['fd'] is not None:os.close(stream['fd'])
            for process in processes:
                if process.poll() is None:
                    os.killpg(process.pid,signal.SIGTERM)
                    try:process.wait(timeout=3)
                    except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
            for handle in handles:handle.close()
            for op in operations.values():op.close()
            for folder in fifo_roots:
                assert folder.parent==Path('/tmp') and folder.name.startswith('privacy_vm_')
                for stream in streams:
                    if stream['path'].parent==folder and stream['path'].exists():stream['path'].unlink()
                folder.rmdir()
            if hardened and processes and all(p.returncode==0 for p in processes):
                for role in ('cloud','edge'):
                    own=(root/role).resolve(strict=True)
                    input_copy=own/'Player-Data'/f'Input-P{0 if role=="cloud" else 1}-0'
                    if input_copy.exists():input_copy.unlink()
                    for name in ('bin','Programs','privacy_exp'):
                        target=own/name
                        if target.exists():
                            if target.is_symlink() or target.resolve().parent!=own:raise RuntimeError('UNSAFE_VM_STAGE_CLEANUP')
                            shutil.rmtree(target)
            if hardened:
                for role in ('cloud','edge'):
                    record=root/role/'code_staging.json'
                    if record.exists():
                        scratch=Path(json.loads(record.read_bytes())['private_tmpfs'])
                        if scratch.parent!=Path('/dev/shm') or not scratch.name.startswith('privacy_vm_code_'):raise RuntimeError('FOREIGN_VM_CODE_SCRATCH')
                        shutil.rmtree(scratch)
