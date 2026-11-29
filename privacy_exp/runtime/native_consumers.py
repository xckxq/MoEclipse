"""Fresh per-operation host adapters for the accepted APC/W0/P2 kernels."""
from pathlib import Path
import json
import os
import secrets
import select
import signal
import subprocess
import time
import tempfile
import shutil

from privacy_exp.materials.codec import write_u8
from privacy_exp.runtime.full16_binding import NativeIdentity
from privacy_exp.runtime.semi2k import HERE,available_port,sha
from privacy_exp.runtime.own_observations import cloud_words

ROLES=('cloud','edge');Q=1<<128


def words(path):
    raw=Path(path).read_bytes()
    if len(raw)%16:raise ValueError('unaligned ring128 vector')
    return [int.from_bytes(raw[i:i+16],'little') for i in range(0,len(raw),16)]


def write_words(path,values):
    with Path(path).open('xb') as out:
        for start in range(0,len(values),4096):
            out.write(b''.join((int(x)%Q).to_bytes(16,'little') for x in values[start:start+4096]))


class BlockSlices:
    def __init__(self,blocks):self.blocks=iter(blocks);self.pending=memoryview(b'')
    def take(self,length):
        while length:
            if not self.pending:
                try:self.pending=memoryview(next(self.blocks))
                except StopIteration:raise EOFError('bounded packet export exhausted')
            amount=min(length,len(self.pending));yield bytes(self.pending[:amount])
            self.pending=self.pending[amount:];length-=amount
    def finish(self):
        if self.pending:raise RuntimeError('unassigned packet bytes')
        try:next(self.blocks)
        except StopIteration:return
        raise RuntimeError('unexpected extra packet block')


class NativeSession:
    def __init__(self,binary,arguments,directory,trace,*,timeout=120):
        self.root,self.trace,self.timeout=Path(directory),Path(trace),timeout
        self.root.mkdir(parents=True,exist_ok=False)
        self.binary=Path(binary);self.digest=sha(binary)
        if self.binary.name in ('fresh_apc','fresh_w0'):
            pinned=json.loads((HERE/'reports/fresh_linear_build.json').read_bytes())['kernels'][self.binary.name]['sha256']
        elif self.binary.name=='fresh_p2_packet':
            pinned=json.loads((HERE/'reports/fresh_p2_build.json').read_bytes())['kernel_sha256']
        else:raise RuntimeError('unapproved native consumer')
        if self.digest!=pinned:raise RuntimeError('native consumer differs from its reviewed private build')
        self.capture=None
        observer=getattr(getattr(self,'bindings',None),'native_capture',None)
        if observer:
            self.binary=observer.consumer_binary(self.binary);self.digest=sha(self.binary)
            self.capture=observer.open(self.binary.name,self.layer,self.binary)
        self.processes=[];self.handles=[];self.events=[];self.ready=[]
        self.private_code=[]
        env={k:v for k,v in os.environ.items() if k!='LD_PRELOAD' and not k.startswith('PRIME_REPLAY')
             and k not in ('BENCHMARK_REPLAY_ONLY','PRIME_MATERIAL_STREAM')}
        env['OMP_NUM_THREADS']='1'
        try:
            hardened=bool(getattr(self.bindings,'formal_role_isolation',False))
            if hardened:
                from privacy_exp.runtime.native_isolation import stage,preexec
                for role in ROLES:
                    (self.root/role).mkdir();(self.root/role/'isolation.sentinel').write_text('peer denial probe')
            for rank,role in enumerate(ROLES):
                own=self.root/role
                if not hardened:own.mkdir()
                log=(own/'stderr.log').open('xb');self.handles.append(log)
                child_env=self.capture.environment(role,env) if self.capture else env
                executable,args=self.binary,list(map(str,arguments(role)))
                enter=None
                if hardened:
                    # P2 has no static catalog. Its files/grants are already
                    # confined to this role; linear kernels stage their own model.
                    if self.binary.name!='fresh_p2_packet':executable,args=stage(role,self.binary,args,own)
                    else:
                        (own/'bin').mkdir();executable=own/'bin/self';__import__('shutil').copyfile(self.binary,executable);executable.chmod(0o700)
                        (own/'catalog.tsv').write_text('P2 own-role runtime grants\n')
                    code=[]
                    if role=='cloud' and self.capture:
                        scratch=Path(tempfile.mkdtemp(prefix='privacy_capture_code_',dir='/dev/shm'))
                        self.private_code.append(scratch);code.append(scratch)
                        library=scratch/'cloud_capture.so';shutil.copyfile(child_env['LD_PRELOAD'],library)
                        child_env['LD_PRELOAD']=str(library)
                    enter=preexec(own,self.root/('edge' if role=='cloud' else 'cloud')/'isolation.sentinel',extra_readonly=code)
                self.processes.append(subprocess.Popen(['/usr/bin/nice','-n','15',str(executable),str(rank),*args],
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,bufsize=0,start_new_session=True,
                    env=child_env,cwd=own if hardened else None,preexec_fn=enter,
                    pass_fds=(self.capture.sink_fd,) if self.capture and role=='cloud' and self.capture.sink_fd is not None else ()))
                if self.capture and role=='cloud':self.capture.pid=self.processes[-1].pid
            for process in self.processes:
                for _ in range(17):
                    line=self.line(process)
                    if line!='connected':break  # Exact existing SCI startup marker.
                else:raise RuntimeError('excessive SDK startup markers')
                if line.split()[:2]!=['READY',str(process.pid)]:raise RuntimeError('new native backend readiness mismatch')
                self.ready.append(line)
            if self.capture:self.capture.checkpoint('session_startup')
        except BaseException as error:
            try:self.close()
            except BaseException as capture_error:
                (self.root/'capture_failure.json').write_text(json.dumps(dict(type=type(capture_error).__name__))+'\n')
            (self.root/'startup_failure.json').write_text(json.dumps(dict(type=type(error).__name__,
                native_exit_codes=[p.returncode for p in self.processes]))+'\n')
            raise

    def line(self,process):
        deadline=time.monotonic()+self.timeout;raw=bytearray()
        while True:
            if not select.select([process.stdout],[],[],max(0,deadline-time.monotonic()))[0]:
                raise TimeoutError('owned native reply deadline')
            byte=os.read(process.stdout.fileno(),1)
            if not byte:raise RuntimeError('owned native role exited: '+str(self.root))
            if byte==b'\n':return raw.decode()
            raw.extend(byte)
            if len(raw)>2_000_000:raise RuntimeError('unbounded native receipt')

    def send(self,commands):
        for role,process in zip(ROLES,self.processes):
            process.stdin.write((commands[role]+'\n').encode());process.stdin.flush()
        events=[]
        for process in self.processes:
            event=json.loads(self.line(process));events.append(event);self.events.append(event)
            with self.trace.open('a') as out:out.write(json.dumps(event)+'\n')
        return events

    def prune_material_copies(self,grant,role,operations):
        """Keep own-role provenance, reclaim only exported one-use copies.

        Admitted source pools and input/output shares are not removed. They
        remain dependencies of the offline privacy-view reconstruction.
        """
        grant=Path(grant)
        if not grant.resolve().is_relative_to(self.root.resolve()):raise ValueError('foreign staging path')
        if not all(op.committed for op in operations):raise RuntimeError('cleanup before paired ACK')
        receipts=[dict(material_id=op.info['material_id'],generation_id=op.info['generation_id'],
            claim_id=op.claim_id,start=op.claim['start'],end=op.claim['end'],
            own_source=op.readers[role].spec,own_native_receipt=op.receipts[role]) for op in operations]
        (grant/'material_binding.json').write_text(json.dumps(receipts,indent=2)+'\n')
        # This fixed list cannot traverse the admitted source pools.
        paths=list(grant.glob('*.raw'))+list(grant.glob('lane*/N*.bin'))
        for path in paths:
            if not path.resolve().is_relative_to(grant.resolve()) or path.is_symlink():raise ValueError('unsafe staging cleanup')
            path.unlink()

    def close(self):
        for process in self.processes:
            if process.poll() is None:
                try:process.stdin.write(b'FINISH\n');process.stdin.flush()
                except (BrokenPipeError,OSError):pass
        for process in self.processes:
            if process.poll() is None:
                try:process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGTERM)
                    try:process.wait(timeout=3)
                    except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
            for stream in (process.stdin,process.stdout):
                if stream:stream.close()
        for handle in self.handles:handle.close()
        if self.capture and self.capture.pid:
            self.capture.finish(success=all(p.returncode==0 for p in self.processes))
        for scratch in self.private_code:
            if scratch.parent!=Path('/dev/shm') or not scratch.name.startswith('privacy_capture_code_'):raise RuntimeError('FOREIGN_CODE_SCRATCH')
            shutil.rmtree(scratch)
        self.private_code=[]
        if (getattr(self.bindings,'formal_role_isolation',False) and self.capture
                and all(p.returncode==0 for p in self.processes)):
            # Children exited and their complete frames round-tripped. Only
            # exported copies are reclaimed; admitted sources stay untouched.
            for role in ROLES:
                own=(self.root/role).resolve(strict=True)
                for name in ('models','bin'):
                    staged=own/name
                    if staged.exists():
                        if staged.is_symlink() or staged.resolve().parent!=own:raise RuntimeError('FOREIGN_NATIVE_STAGE')
                        shutil.rmtree(staged)
                # Successful child exit does not mean the surrounding layer
                # has committed. Preserve both shares through host failures.

    def reclaim_committed_outputs(self,layer_root):
        layer_root=Path(layer_root).resolve(strict=True)
        if not self.root.resolve().is_relative_to(layer_root):raise RuntimeError('FOREIGN_COMMITTED_SESSION')
        for role in ROLES:
            own=(self.root/role).resolve(strict=True)
            for pattern in ('*.input.bin','*.output.bin','*.rowmap.bin'):
                for staged in own.glob(pattern):
                    if staged.is_symlink() or staged.resolve().parent!=own:raise RuntimeError('FOREIGN_NATIVE_COPY')
                    staged.unlink()


class FreshLinear(NativeSession):
    def __init__(self,kind,layer,bindings,catalog,directory,static_catalogs,trace):
        if kind not in ('W0','APC'):raise ValueError('linear consumer')
        self.kind,self.layer,self.bindings,self.catalog=kind,layer,bindings,catalog
        binary=HERE/'build/fresh_linear'/('fresh_w0' if kind=='W0' else 'fresh_apc')
        port=available_port((0,),start=30031,stop=31980)
        super().__init__(binary,lambda role:[port,Path(static_catalogs)/role/'catalog.tsv',1],directory,trace)

    def run(self,label,inputs,command):
        # The original arithmetic's host supplies this exact W0/APC command ABI.
        cloud_words(self.bindings,self.layer,label+'_input','own_input_share',inputs['cloud'])
        args=command('cloud','INPUT','OUTPUT').split()
        if args[0]!=self.kind:raise ValueError('linear command kind mismatch')
        if self.kind=='W0':qualifier=args[1];count=int(args[2])
        else:qualifier='E'+args[1]+'_P'+args[2]+'_H'+args[3];count=int(args[4])
        allocation=self.catalog.allocate(self.layer,label,self.kind,count,qualifier=qualifier)
        op=self.bindings.bind(self.layer,label+'_'+self.kind+'_'+qualifier,allocation,count)
        commands={};outputs={};grants=[]
        try:
            for rank,role in enumerate(ROLES):
                own=self.root/role;grant=own/(label+'.grant');grant.mkdir();grants.append(grant)
                op.context_file(role,grant/'material.ack',NativeIdentity(self.processes[rank].pid,self.digest,secrets.token_bytes(32)))
                with (grant/'material.raw').open('xb') as sink:op.export_raw(role,sink)
                inp=own/(label+'.input.bin');out=own/(label+'.output.bin');write_words(inp,inputs[role]);outputs[role]=out
                call=command(role,inp,out)
                if self.kind=='APC' and getattr(self.bindings,'formal_role_isolation',False):
                    fields=call.split();source=Path(fields[-1]);staged=own/(label+'.rowmap.bin')
                    __import__('shutil').copyfile(source,staged);fields[-1]=str(staged);call=' '.join(fields)
                commands[role]=call+' '+str(grant)
            events=self.send(commands)
            for event in events:op.accept_native_ack(event['material_ack'])
            if not op.committed:raise RuntimeError('linear operation lacks paired native ACK')
            if self.capture:self.capture.checkpoint(label,operations=[op])
            result={role:words(path) for role,path in outputs.items()}
            cloud_words(self.bindings,self.layer,label+'_output','own_intermediate',result['cloud'])
            for role,grant in zip(ROLES,grants):self.prune_material_copies(grant,role,[op])
            return result
        finally:op.close()


class FreshNonlinear(NativeSession):
    def __init__(self,layer,bindings,catalog,directory,trace,capacity=8192):
        if capacity!=8192:raise ValueError('keep actual accepted packet capacity')
        self.layer,self.bindings,self.catalog,self.sequence=layer,bindings,catalog,0
        port=available_port((0,1,2,3,50,51,52,53,100,101,102,103))
        super().__init__(HERE/'build/fresh_p2/fresh_p2_packet',lambda role:[port],directory,trace)

    def transform(self,operation,inputs,shift=None):
        if operation not in ('PWL','TRUNC'):raise ValueError('nonlinear operation')
        width=2 if operation=='PWL' else 1
        length=len(inputs['cloud'])//width
        if length<1 or any(len(inputs[r])!=length*width for r in ROLES):raise ValueError('packet input shape')
        result={r:[] for r in ROLES}
        for start in range(0,length,8192):
            count=min(8192,length-start)
            if count%32:raise ValueError('actual P2 requires a full 32-value group; no padding fallback')
            self.sequence+=1;label=f'packet_{self.sequence:05d}_{operation}'
            payload={r:[x for half in range(width) for x in inputs[r][half*length+start:half*length+start+count]] for r in ROLES}
            values=self.packet(label,operation,count,payload,20 if operation=='PWL' else shift)
            for role in ROLES:result[role].extend(values[role])
        return result

    def packet(self,label,operation,count,inputs,shift):
        if shift not in (20,40):raise ValueError('accepted truncation precision')
        cloud_words(self.bindings,self.layer,label+'_input','own_input_share',inputs['cloud'])
        pwl=operation=='PWL'
        requirements={'KKOT8':(328 if pwl else 29)*count,
            'KKOT16':725*count//2 if pwl else 33*count,'daBits':(13 if pwl else 2)*count}
        if pwl:requirements['PWL_triples']=2*count
        operations={};commands={};outputs={};grants={}
        try:
            for kind,n in requirements.items():
                allocation=self.catalog.allocate(self.layer,label,kind,n)
                operations[kind]=self.bindings.bind(self.layer,label+'_'+kind,allocation,n,kkot=kind.startswith('KKOT'))
            for rank,role in enumerate(ROLES):
                own=self.root/role;grant=own/(label+'.grant');grant.mkdir();grants[role]=grant
                for kind,op in operations.items():
                    ackname='triples' if kind=='PWL_triples' else kind
                    op.context_file(role,grant/(ackname+'.ack'),NativeIdentity(self.processes[rank].pid,self.digest,secrets.token_bytes(32)))
                    if kind.startswith('KKOT'):
                        arity=int(kind[4:]);per=requirements[kind]//4
                        if per*4!=requirements[kind]:raise ValueError('unaligned worker split')
                        slices=BlockSlices(op.readers[role].blocks(op.claim_id));record_bytes=arity if role=='cloud' else 2
                        for lane in range(4):
                            folder=grant/('lane'+str(lane));folder.mkdir(exist_ok=True)
                            write_u8(folder/('N'+str(arity)+'.bin'),role=role,arity=arity,count=per,
                                generation_id=op.info['generation_id'],origin=op.info['origin'],
                                blocks=slices.take(per*record_bytes))
                        slices.finish()
                    elif kind=='daBits':
                        # Transform each granted record once. Only the arithmetic
                        # staging stream is reread, never its one-time source.
                        temp=grant/'arith.part'
                        with (grant/'dabits.raw').open('xb') as out,temp.open('xb') as arithmetic:
                            for block in op.readers[role].blocks(op.claim_id):
                                if len(block)%17:raise ValueError('daBit record alignment')
                                out.write(block[::17]);arithmetic.write(b''.join(block[j+1:j+17] for j in range(0,len(block),17)))
                        with (grant/'dabits.raw').open('ab') as out,temp.open('rb') as arithmetic:
                            while block:=arithmetic.read(65536):out.write(block)
                        temp.unlink()
                    else:
                        with (grant/'triples.raw').open('xb') as out:op.export_raw(role,out)
                inp=own/(label+'.input.bin');out=own/(label+'.output.bin');write_words(inp,inputs[role]);outputs[role]=out
                commands[role]=f'{operation} {count} {shift} {inp} {out} {grant}'
            events=self.send(commands)
            for event in events:
                for receipt in event['material_acks']:
                    op=next(p for p in operations.values() if p.claim_id==receipt['claim_id']);op.accept_native_ack(receipt)
            if not all(op.committed for op in operations.values()):raise RuntimeError('P2 paired ACK missing')
            if self.capture:self.capture.checkpoint(label,operations=list(operations.values()))
            result={role:words(path) for role,path in outputs.items()}
            cloud_words(self.bindings,self.layer,label+'_output','own_intermediate',result['cloud'])
            for role,grant in grants.items():self.prune_material_copies(grant,role,list(operations.values()))
            return result
        finally:
            for op in operations.values():op.close()
