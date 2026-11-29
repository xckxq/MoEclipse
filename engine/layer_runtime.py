"""Existing dynamic engine with runtime layer selection; native protocols unchanged.

Historical front mask keys q0_0 etc are slot ABI aliases inside each LAYER's
distinct manifest, not a request to use layer-0 matrices or masks.
"""
from pathlib import Path
import json
import struct
import time
from .secure_front import BoundedFront
from .shares import ROLES, words, write_words
from .prompt_runtime import F, load, NativePair, Nonlinear
from .dynamic_plan import PromptLayerPlan

class PromptLayer:
    def __init__(self,inputs,output,*,local,resources,catalogs,launch,timeout,capacity):
        self.inputs,self.root=Path(inputs),Path(output)
        self.request=load(self.inputs/'request.json');self.public=load(self.inputs/'public.json')
        self.length=self.request['length'];self.layer_id=self.request['layer'];self.sessions=[];self.native_events=[]
        if not 0<=self.layer_id<16 or self.request['prefix_length']!=0:
            raise ValueError('cross-layer adapter currently supports initial prefill with no prefix')
        self.root.mkdir(parents=True,exist_ok=False)
        self.trace=self.root/'native_trace.jsonl'
        self.bin=local/'bin'
        self.resources,self.catalogs,self.launch=resources,catalogs,launch
        self.front=BoundedFront(self.root/'front',self.length,self.layer_id,local=local,
                                snapshot=resources.semi2k,launch=launch,timeout=timeout)
        self.capacity=capacity

    def run(self):
        began=time.perf_counter();phases=[]
        def phase(name):
            phases.append(dict(phase=name,elapsed=time.perf_counter()-began))
            (self.root/'progress.json').write_text(json.dumps(dict(phases=phases,committed=False),indent=2)+'\n')
            print('PROMPT_PHASE '+name,flush=True)
        try:
            phase('begin_whole_prompt')
            hidden={r:words(self.inputs/r/'hidden.bin') for r in ROLES}
            if any(len(v)!=self.length*2048 for v in hidden.values()):raise ValueError('input hidden shape')
            wcat=self.catalogs.w0(self.root/'w0_material_views',self.layer_id)
            w0=NativePair(self.bin/'front_w0_batch',lambda r:['30882',wcat/r/'catalog.tsv',4],self.root/'w0',self.trace,self.launch)
            self.sessions.append(w0)
            nl=Nonlinear(self.root/'nonlinear',self.trace,self.capacity,bin_dir=self.bin,
                         materials=self.resources.p2,snapshots=self.resources.kkot,launch=self.launch)
            self.sessions.append(nl)
            online_started=time.perf_counter()
            def linear(name,x):
                halves=[]
                for h in range(1 if name=='router' else 2):
                    y=w0.run(f'{name}_{h}',x,lambda role,inp,out:f'W0 {name}0_{h} {self.length} {h} {inp} {out}')
                    halves.append(y)
                width=64 if name=='router' else 1024
                raw={r:[v for t in range(self.length) for half in halves for v in half[r][t*width:(t+1)*width]] for r in ROLES}
                return raw
            phase('whole_prompt_norm_qkv')
            norm=self.front.run(0,hidden,self.public['input_gamma'])
            norm={r:norm[r][0] for r in ROLES}
            q,k,v=[linear(name,norm) for name in ('q','k','v')]
            phase('whole_prompt_causal_attention')
            attention=self.front.run(1,{r:q[r]+k[r]+v[r] for r in ROLES},
                self.public['q_gamma']+self.public['k_gamma']+self.public['rope'])
            context={r:attention[r][0] for r in ROLES}
            output=linear('o',context)
            phase('attention_residual_postnorm')
            post=self.front.run(2,{r:hidden[r]+output[r] for r in ROLES},self.public['post_gamma'])
            residual,moe=[{r:post[r][i] for r in ROLES} for i in (0,1)]
            for role in ROLES:
                (self.root/role).mkdir()
                write_words(self.root/role/'attention_residual.bin',residual[role])
                write_words(self.root/role/'moe_input.bin',moe[role])
            phase('whole_prompt_router_top8')
            logits=linear('router',moe)
            ids,weights=self.front.run(3,logits)
            plan=PromptLayerPlan(self.root.name,self.layer_id,self.length).bind_top8(ids,[[w/F for w in row] for row in weights])
            (self.root/'plan.json').write_text(json.dumps(plan.document(),indent=2)+'\n')
            (self.root/'weights_raw.json').write_text(json.dumps(weights)+'\n')
            acat=self.catalogs.apc(self.root/'apc_material_views',plan)
            apc=NativePair(self.bin/'apc_batch',lambda r:['30880',acat/r/'catalog.tsv',4],self.root/'apc',self.trace,self.launch)
            self.sessions.append(apc)
            grouped={r:[v for row in plan.rows for v in moe[r][row.token_id*2048:(row.token_id+1)*2048]] for r in ROLES}
            def expert_projection(projection,x,width):
                halves=2 if projection=='down' else 1
                result={r:[[0]*(len(plan.rows)*1024) for _ in range(halves)] for r in ROLES}
                for i,task in enumerate(plan.matmuls(projection)):
                    a,b=task.row_start,task.row_stop
                    rowmap=self.root/'apc'/f'{projection}_{i}.map.bin'
                    rowmap.write_bytes(b''.join(struct.pack('<QQQ',r.token_id,r.top8_rank,r.expert_id) for r in plan.rows[a:b]))
                    inp={r:[v for row in range(a,b) for v in
                         (x[r][row*width:(row+1)*width]+([0]*1024 if width==1024 else []))] for r in ROLES}
                    p={'gate':0,'up':1,'down':2}[projection]
                    y=apc.run(f'{projection}_{i}',inp,lambda role,src,dest:
                        f'APC {task.expert_id} {p} {task.output_half} {b-a} 2048 1024 {src} {dest} {rowmap}')
                    for role in ROLES: result[role][task.output_half][a*1024:b*1024]=y[role]
                # APC scale alignment is unchanged: exact floor40 after f60 sum.
                raw={r:[v for row in range(len(plan.rows)) for h in range(halves)
                        for v in result[r][h][row*1024:(row+1)*1024]] for r in ROLES}
                return nl.transform('TRUNC',raw,40)
            phase('expert_grouped_gate_up')
            gate,up=[expert_projection(p,grouped,2048) for p in ('gate','up')]
            phase('persistent_cross_expert_swiglu_queue')
            pwl=nl.transform('PWL',{r:gate[r]+up[r] for r in ROLES})
            for role in ROLES: write_words(self.root/role/'pwl.bin',pwl[role])
            phase('expert_grouped_down')
            down=expert_projection('down',pwl,1024)
            for role in ROLES: write_words(self.root/role/'down_grouped.bin',down[role])
            # Exactly one consumption of each real PWL row, with its original map.
            (self.root/'pwl_down_map.json').write_text(json.dumps(dict(valid_elements=len(plan.rows)*1024,
                consumed_elements=len(plan.rows)*1024,rows=[dict(grouped_row=i,token_id=r.token_id,
                rank=r.top8_rank,expert=r.expert_id,source_begin=i*1024,source_stop=(i+1)*1024)
                for i,r in enumerate(plan.rows)]),indent=2)+'\n')
            phase('original_scatter_combine_residual')
            combine={r:[] for r in ROLES}
            for role in ROLES:
                for token in range(self.length):
                    combine[role].extend(residual[role][token*2048:(token+1)*2048])
                    for rank in range(8):
                        row=int(plan.inverse[token*8+rank])
                        combine[role].extend(down[role][row*2048:(row+1)*2048])
            final=self.front.run(4,combine,[w for row in weights for w in row])
            for role in ROLES: write_words(self.root/role/'hidden_output.bin',final[role][0])
            output_ready=time.perf_counter()
            phase('whole_prompt_layer_commit')
            for session in reversed(self.sessions):session.close()
            events=[e for session in self.sessions for e in session.events]
            receipt=dict(monotonic_started=began,online_started_at=online_started,output_ready_at=output_ready,
                committed=True,full_secure_layer_executed=True,correctness_verified=False,
                length=self.length,layer=self.layer_id,BENCHMARK_REPLAY_ONLY=True,material_generation=0,
                total_wall_seconds=time.perf_counter()-began,phases=phases,
                initial_ready_wall_seconds=online_started-began,
                online_prompt_wall_seconds=output_ready-online_started,
                cleanup_wall_seconds=time.perf_counter()-output_ready,
                front_receipts=self.front.receipts,native_role_ready=[s.ready for s in self.sessions],
                cloud_to_edge_sent_bytes=sum(e['sent_bytes'] for e in events if e['role']==0)
                    +sum(e['cloud_to_edge_sent_bytes'] for e in self.front.receipts),
                edge_to_cloud_sent_bytes=sum(e['sent_bytes'] for e in events if e['role']==1)
                    +sum(e['edge_to_cloud_sent_bytes'] for e in self.front.receipts),
                output_shape=[self.length,2048],window_layer_executions=0,
                communication_scope='native application sends; APC/W0 framing included; MPC setup handshakes and TCP headers excluded',
                mpc_log_precision_digits=17)
            receipt['total_sent_bytes']=receipt['cloud_to_edge_sent_bytes']+receipt['edge_to_cloud_sent_bytes']
            receipt['wall_seconds_per_token']=receipt['total_wall_seconds']/self.length
            receipt['bytes_per_token']=receipt['total_sent_bytes']/self.length
            receipt['online_seconds_per_token']=receipt['online_prompt_wall_seconds']/self.length
            (self.root/'commit.json').write_text(json.dumps(receipt,indent=2)+'\n')
            return receipt
        except BaseException as error:
            (self.root/'failure.json').write_text(json.dumps(dict(error=str(error),phases=phases,
                committed=False,material_generation=0),indent=2)+'\n')
            raise
        finally:
            for session in reversed(self.sessions):
                if any(p.poll() is None for p in session.processes):
                    try:session.close()
                    except Exception:pass
