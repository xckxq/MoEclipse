"""Stdlib host adapter for the established stable expert-major row mapping.

WSL's native runner has no NumPy dependency. This is only metadata scheduling;
the secret calculations stay in the original native backends and Semi2k.
"""
from dataclasses import asdict, dataclass
from itertools import accumulate
import math

@dataclass(frozen=True)
class Branch:
    token_id: int
    top8_rank: int
    expert_id: int
    original_slot: int

@dataclass(frozen=True)
class MatMul:
    expert_id: int
    projection: str
    output_half: int
    row_start: int
    row_stop: int
    input_columns: int

class PromptLayerPlan:
    def __init__(self,request_id,layer_id,length,max_matmul_rows=64):
        if not request_id or not 0<=layer_id<16 or not 1<=length<=128 or max_matmul_rows<1:
            raise ValueError('plan identity/shape')
        self.request_id,self.layer_id,self.length=request_id,layer_id,length
        self.max_matmul_rows=max_matmul_rows;self.rows=None

    def bind_top8(self,ids,weights):
        if self.rows is not None:raise RuntimeError('routing may bind only once')
        if len(ids)!=self.length or len(weights)!=self.length:raise ValueError('routing rows')
        for row,w in zip(ids,weights):
            if len(row)!=8 or len(w)!=8 or len(set(row))!=8:raise ValueError('exact distinct Top-8')
            if any(type(x)is not int or not 0<=x<64 for x in row):raise ValueError('expert ID')
            if any(not math.isfinite(x) or x<0 for x in w):raise ValueError('routing weight')
        self.ids,self.weights=ids,weights
        self.rows=tuple(sorted((Branch(t,k,ids[t][k],t*8+k)
            for t in range(self.length) for k in range(8)),key=lambda row:row.expert_id))
        self.inverse=[0]*len(self.rows)
        for i,row in enumerate(self.rows):self.inverse[row.original_slot]=i
        self.offsets=[0]+list(accumulate(sum(r.expert_id==e for r in self.rows) for e in range(64)))
        return self

    def matmuls(self,projection):
        if self.rows is None or projection not in ('gate','up','down'):raise ValueError('unbound projection')
        for expert in range(64):
            first,end=self.offsets[expert:expert+2]
            for start in range(first,end,self.max_matmul_rows):
                for half in ((0,1) if projection=='down' else (0,)):
                    yield MatMul(expert,projection,half,start,min(start+self.max_matmul_rows,end),
                                 1024 if projection=='down' else 2048)

    def document(self):
        return dict(request_id=self.request_id,layer_id=self.layer_id,length=self.length,
            rows=[asdict(r) for r in self.rows],inverse_map=self.inverse,expert_offsets=self.offsets,
            original_top8=self.ids,original_weights=self.weights,
            attention=dict(query_rows=self.length,exclusive_key_stop=list(range(1,self.length+1)),
                           layer_attention_invocations=1))
