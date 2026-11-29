"""One whole-prompt layer lifecycle, own-share-only gather/queue/scatter.

This uses existing canonical preprocessing in BENCHMARK_REPLAY_ONLY mode.
No Python reconstruction, clear attention/router, or complete-window loop exists.
"""
from pathlib import Path
import json
import os
import select
import subprocess
import time
from .shares import ROLES, words, write_words

F=1<<20
def load(path): return json.loads(Path(path).read_bytes())

class NativePair:
    def __init__(self, binary, arguments, directory, trace, launch, *, timeout=15):
        self.root,self.trace,self.timeout=Path(directory),trace,timeout
        self.root.mkdir(parents=True,exist_ok=True)
        self.processes,self.handles,self.events=[],[],[]
        self.buffers={}
        try:
            for rank,role in enumerate(ROLES):
                (self.root/role).mkdir(exist_ok=True)
                log=(self.root/role/'stderr.log').open('x'); self.handles.append(log)
                child=launch([str(binary),str(rank),*map(str,arguments(role))],
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,
                    # Unbuffered bytes avoid select/TextIOWrapper read-ahead.
                    bufsize=0,env={**os.environ,'BENCHMARK_REPLAY_ONLY':'YES','OMP_NUM_THREADS':'1'})
                self.processes.append(child)
                self.buffers[child]=bytearray()
            self.ready=[]
            for p in self.processes:
                while True:
                    line=self.line(p)
                    if line.startswith('READY '): self.ready.append(line); break
        except BaseException:
            self.close(); raise

    def line(self,proc):
        deadline=time.monotonic()+self.timeout
        raw=self.buffers[proc]
        while True:
            delimiter=raw.find(b'\n')
            if delimiter>=0:
                line=raw[:delimiter].decode().strip()
                del raw[:delimiter+1]
                return line
            if not select.select([proc.stdout],[],[],max(0,deadline-time.monotonic()))[0]:
                raise TimeoutError('native response exceeded short request budget')
            chunk=os.read(proc.stdout.fileno(),4096)
            if not chunk: raise RuntimeError('native role exited; inspect '+str(self.root))
            raw.extend(chunk)

    def run(self, label, inputs, command):
        paths={}
        for role,p in zip(ROLES,self.processes):
            inp=self.root/role/(label+'.input.bin'); out=self.root/role/(label+'.output.bin')
            write_words(inp,inputs[role]); paths[role]=out
            p.stdin.write((command(role,inp,out)+'\n').encode());p.stdin.flush()
        for p in self.processes:
            event=json.loads(self.line(p)); self.events.append(event)
            with self.trace.open('a') as log: log.write(json.dumps(event)+'\n')
        return {r:words(p) for r,p in paths.items()}

    def close(self):
        try:
            for p in self.processes:
                if p.poll() is None:
                    try:p.stdin.write(b'FINISH\n');p.stdin.flush()
                    except BrokenPipeError:pass
            for p in self.processes:
                if p.poll() is None:
                    try:
                        if not self.line(p).startswith('FINISHED '): raise RuntimeError('native finalization')
                        p.wait(timeout=2)
                    except BaseException:
                        p.kill();p.wait();raise
        finally:
            for p in self.processes:
                if p.poll() is None:p.kill();p.wait()
                for stream in (p.stdin,p.stdout):
                    if stream:stream.close()
            for h in self.handles:h.close()

class Nonlinear(NativePair):
    def __init__(self,directory,trace,capacity,*,bin_dir,materials,snapshots,launch):
        self.capacity=capacity;self.sequence=0
        super().__init__(bin_dir/'nonlinear_session',lambda role:
            ['31040',materials/role,snapshots/role/'snapshot',capacity,8192],directory,trace,launch)

    def transform(self,op,inputs,shift=None):
        width=2 if op=='PWL' else 1
        n=len(inputs['cloud'])//width
        if n<1 or len(inputs['edge'])!=n*width or len(inputs['cloud'])!=n*width:
            raise ValueError('nonlinear own-share shape')
        result={r:[] for r in ROLES}
        for start in range(0,n,self.capacity):
            count=min(self.capacity,n-start);self.sequence+=1
            packet={r:[v for half in range(width) for v in inputs[r][half*n+start:half*n+start+count]] for r in ROLES}
            out=self.run(f'packet_{self.sequence}',packet,lambda role,inp,dest:
                ' '.join([op,str(count)]+([str(shift)] if shift is not None else [])+[str(inp),str(dest)]))
            for role in ROLES:result[role].extend(out[role])
        return result

