"""Bounded runtime-L Semi2k adapter using existing file preprocessing only.

Each stage consumes a private read-only view of a canonical snapshot. A shared
artifact runs all modes; inputs/outputs are raw additive R128 shares. No offline
producer or plaintext front is available in this module.
"""
from pathlib import Path
import json
import os
import re
import subprocess
import time
from .shares import Q, ROLES

D = 2048
LABELS = ('norm', 'attention', 'post', 'router', 'combine')
SOURCES = ('decoder_front_norm_raw', 'decoder_front_attention', 'decoder_front_post',
           'decoder_front_router', 'combine_t0')

def signed(x):
    x = int(x) % Q
    return x-Q if x >= Q//2 else x

def decode_share_output(path, rows, matrices=1):
    raw = Path(path).read_bytes()
    if len(raw) != rows*D*16*matrices: raise ValueError('front output shape')
    output, offset = [], 0
    for _ in range(matrices):
        result = []
        for _ in range(rows):
            low = [int.from_bytes(raw[offset+i*8:offset+(i+1)*8], 'little') for i in range(D)]
            offset += D*8
            high = [int.from_bytes(raw[offset+i*8:offset+(i+1)*8], 'little') for i in range(D)]
            offset += D*8
            result.extend(a+(b<<64) for a,b in zip(low, high))
        output.append(result)
    return output

class BoundedFront:
    def __init__(self, directory, length, layer, *, local, snapshot, launch,
                 prefix=0, position=0, timeout=20):
        if not 1 <= length <= 128 or not 0 <= prefix <= 128 or position < prefix:
            raise ValueError('bounded L/prefix/position')
        self.root, self.length = Path(directory), length
        self.layer = layer
        self.prefix, self.position, self.timeout = prefix, position, timeout
        self.local, self.snapshot, self.launch = local, snapshot, launch
        self.receipts = []

    def run(self, mode, inputs, public=()):
        stage_started = time.perf_counter()
        if mode not in range(5): raise ValueError(mode)
        root = self.root/f'{len(self.receipts):02d}_{LABELS[mode]}'
        root.mkdir(parents=True, exist_ok=False)
        program = f"attention_{LABELS[mode]}"
        pd = root/'Player-Data'; pd.mkdir()
        (root/'Programs').mkdir()
        for sub in ('Bytecode', 'Schedules'):
            (root/'Programs'/sub).symlink_to(self.local/'stages'/LABELS[mode]/'Programs'/sub, target_is_directory=True)
        pubdir = root/'Programs/Public-Input'; pubdir.mkdir()
        payload = [mode, self.length, self.prefix, self.position, 0, 1, self.length, self.position, *public]
        (pubdir/program).write_text('\n'.join(str(int(x)) for x in payload)+'\n')
        for rank,role in enumerate(ROLES):
            (pd/f'Input-P{rank}-0').write_text('\n'.join(str(signed(x)) for x in inputs[role])+'\n')
        # Generic triples/bits/input masks are independent of the old schedule.
        # Never copy/write a canonical file. Failure on exhaustion stays a failure.
        source = self.snapshot/SOURCES[mode]/'Player-Data/2-DR-128'
        material = pd/'2-DR-128'; material.mkdir()
        for path in source.iterdir():
            if not path.is_file(): continue
            (material/path.name).symlink_to(path)
        processes, handles, logs = [], [], []
        # A unique block per layer and mode within the dedicated namespace.
        port = 32000 + 8*(5*self.layer+mode)
        began = time.perf_counter()
        precision = self.local/'bin/log_precision.so'
        if not precision.is_file(): raise RuntimeError('build_w0.py must build log_precision.so first')
        try:
            for rank in range(2):
                log = (root/f'party{rank}.log').open('x'); handles.append(log)
                processes.append(self.launch([str(self.local/'bin/semi2k-party.x'),
                    '-p', str(rank), '-N', '2', '-R', '128', '-pn', str(port), '-h', '127.0.0.1',
                    '-v', '--direct', '-F', program], cwd=root, stdout=log, stderr=log,
                    env={**os.environ, 'BENCHMARK_REPLAY_ONLY':'YES',
                         'LD_PRELOAD':str(precision)+(':'+os.environ['LD_PRELOAD'] if os.environ.get('LD_PRELOAD') else '')}))
            deadline = began+self.timeout
            for proc in processes: proc.wait(timeout=max(.01, deadline-time.perf_counter()))
            for handle in handles: handle.flush()
            logs = [(root/f'party{rank}.log').read_text() for rank in range(2)]
            if any(p.returncode for p in processes):
                raise RuntimeError('bounded front protocol failed: '+ '\n'.join(logs)[-3000:])
            if not any(f'BOUNDED_{LABELS[mode].upper()}_DONE' in x for x in logs):
                raise RuntimeError('missing bounded front completion marker')
            sent = []
            for log in logs:
                match = re.search(r'Data sent = ([\d.eE+-]+) MB', log)
                if match is None: raise RuntimeError('missing Semi2k send counter')
                sent.append(round(float(match[1])*1_000_000))
            receipt = dict(stage=LABELS[mode], length=self.length, prefix=self.prefix,
                artifact=program, wall_seconds=time.perf_counter()-began,
                cloud_to_edge_sent_bytes=sent[0], edge_to_cloud_sent_bytes=sent[1],
                material_generation=0, material_source=str(source), returncodes=[p.returncode for p in processes])
            receipt['BENCHMARK_REPLAY_ONLY'] = True
            receipt['replay_copies'] = 1
            receipt['stage_total_wall_seconds'] = time.perf_counter()-stage_started
            receipt['input_material_staging_seconds'] = began-stage_started
            receipt['send_counter_scope'] = 'exact native MP-SPDZ application payload; no recv or TCP headers'
            receipt['log_precision_digits'] = 17
            receipt['native_setup_seconds_by_role'] = [float(re.search(r'Setup took ([\d.eE+-]+) seconds', x)[1]) for x in logs]
            receipt['native_program_seconds_by_role'] = [float(re.findall(r'\bTime = ([\d.eE+-]+) seconds', x)[-1]) for x in logs]
            (root/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
            self.receipts.append(receipt)
            if mode == 3:
                raw = (pd/'Binary-Output-P0-0').read_bytes()
                if len(raw) != self.length*8*2*8: raise ValueError('Top-8 output length')
                values = [int.from_bytes(raw[i:i+8], 'little', signed=True) for i in range(0,len(raw),8)]
                if any(x % (1<<20) for x in values[::2]): raise ValueError('fractional expert ID')
                ids = [[values[(t*8+k)*2]//(1<<20) for k in range(8)] for t in range(self.length)]
                weights = [[values[(t*8+k)*2+1] for k in range(8)] for t in range(self.length)]
                return ids, weights
            return {role: decode_share_output(pd/f'Binary-Output-P{rank}-0', self.length,
                        matrices=2 if mode == 2 else 1)
                    for rank,role in enumerate(ROLES)}
        finally:
            for proc in processes:
                if proc.poll() is None: proc.kill(); proc.wait()
            for handle in handles: handle.close()
