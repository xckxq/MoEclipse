"""All five actual front modes and final readout through the same finite VM."""
import json
from pathlib import Path

from privacy_exp.runtime.semi2k import FiniteVM,HERE,ROOT

F=1<<20;D=2048
LABELS=('norm','attention','post','router','combine')


def decode_own(path,length,matrices=1):
    raw=Path(path).read_bytes()
    if len(raw)!=length*D*16*matrices:raise ValueError('VM own-share output shape')
    result=[];offset=0
    for _ in range(matrices):
        values=[]
        for _ in range(length):
            low=[int.from_bytes(raw[offset+i*8:offset+(i+1)*8],'little') for i in range(D)];offset+=D*8
            high=[int.from_bytes(raw[offset+i*8:offset+(i+1)*8],'little') for i in range(D)];offset+=D*8
            values.extend(a+(b<<64) for a,b in zip(low,high))
        result.append(values)
    return result


class PrivateFront:
    def __init__(self,directory,length,layer,bindings,catalog,*,timeout=180):
        if length!=52 or not 0<=layer<16:raise ValueError('fixed PIQA52 Pilot configuration')
        self.root,self.length,self.layer=Path(directory),length,layer
        self.vm=FiniteVM(bindings,catalog.semi2k,timeout=timeout);self.receipts=[]
        self.costs=json.loads((HERE/'reports/semi2k_physical_plan.json').read_bytes())['stages']

    def run(self,mode,inputs,public=()):
        if mode not in range(5) or len(self.receipts)!=mode:raise ValueError('front mode order changed')
        stage=LABELS[mode];cost=next(r for r in self.costs if r['layer']==self.layer and r['stage']==stage)
        root=self.root/f'{mode:02d}_{stage}'
        report=self.vm.run(directory=root,layer=self.layer,stage=stage,
            build=ROOT/'prime_v2_attention_p0_20261020/build_w512_n32',program='attention_p0',
            public=[mode,self.length,0,0,0,1,self.length,0,*public],inputs=inputs,
            cost=dict(triples=cost['logical']['triples'],bits=cost['logical']['bits'],input_owners=cost['input_owners']))
        self.receipts.append(report)
        if mode==3:
            raw=(root/'cloud/Player-Data/Binary-Output-P0-0').read_bytes()
            if len(raw)!=self.length*8*16:raise ValueError('exact Top8 output shape')
            values=[int.from_bytes(raw[j:j+8],'little',signed=True) for j in range(0,len(raw),8)]
            if any(x%F for x in values[::2]):raise ValueError('fractional expert ID')
            ids=[[values[(t*8+k)*2]//F for k in range(8)] for t in range(self.length)]
            weights=[[values[(t*8+k)*2+1] for k in range(8)] for t in range(self.length)]
            return ids,weights
        return {role:decode_own(root/role/f'Player-Data/Binary-Output-P{rank}-0',self.length,2 if mode==2 else 1)
                for rank,role in enumerate(('cloud','edge'))}


def final_readout(bindings,catalog,directory,inputs,public,*,length=52,timeout=180):
    if length!=52 or public['labels']!=['A','B']:raise ValueError('fixed PIQA52 readout labels/length')
    rows={role:values[(length-1)*D:length*D] for role,values in inputs.items()}
    if set(rows)!={'cloud','edge'} or any(len(v)!=D for v in rows.values()):raise ValueError('readout final own row')
    vm=FiniteVM(bindings,catalog.semi2k,timeout=timeout)
    report=vm.run(directory=directory,layer=16,stage='readout',
        build=ROOT/'prime_e2e_length_uniform_20261025/builds/readout_2',program='secure_readout',
        public=[length,length-1]+public['final_gamma']+public['canonical_head_rows'],inputs=rows,
        cost=dict(triples=4514,bits=141,input_owners=[0,1]))
    raw=(Path(directory)/'edge/Player-Data/Binary-Output-P1-0').read_bytes()
    if len(raw)!=8:raise ValueError('readout winner byte count')
    winner=int.from_bytes(raw,'little',signed=True)
    if winner not in (0,1):raise ValueError('noncanonical readout winner')
    report.update(prediction=public['labels'][winner],cloud_disclosed_bytes=0,edge_disclosed_bytes=8)
    return report
