import argparse,json,random,time
from hashlib import sha256
from pathlib import Path
import numpy as np
from .adaptive import Adaptive,allocation,fixed_eval
from ..purple_vsa2_source_plan_p146.fixture import high_fixture
from ..purple_vsa2_stable_sense_pages_p134.native import WORDS,DOMAINS
from ..purple_vsa2_stable_sense_pages_p134.stable import Stable
from ..purple_vsa2_context_sense_p124.sense import Evidence
from ..purple_vsa2_compositional_source_p113.native import capture
from ..purple_vsa2_compositional_source_p113.composition import Observation,segments
from ..purple_vsa2_source_plan_p146.plan import Plan
from ..purple_vsa2_batched_source_p148.batch import Batch
from ..purple_vsa2_packed_global_p147.packed import Codes
from ..purple_vsa2_domain_alias_p139.alias import Aware
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10673,10679)
EXTRA=tuple(('described explained compared counted calculated estimated classified divided assembled repaired replaced removed inserted joined separated combined ordered sorted arranged packed unpacked washed cleaned painted printed copied folded stretched compressed measured weighed balanced lifted dropped placed stored retrieved received delivered sent collected gathered shared distributed borrowed returned purchased sold traded offered requested refused granted denied allowed prohibited promised suggested recommended advised praised criticized questioned challenged examined reviewed inspected evaluated assessed analyzed studied investigated explored discovered invented designed constructed adapted modified transformed organized planned scheduled').split())
ALL=tuple(dict.fromkeys(WORDS+EXTRA));assert len(ALL)>=128;ALL=ALL[:128]
def run(core,seed):
    G,L,D,S,J,a=high_fixture(core,seed);M=a.memory;stock=a.base;prior=None;old={};last=48;results=[];start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));plain=next(r.view for r in S.rows)
    for load in (48,80,128):
        for i,word in enumerate(ALL[last:load],last):
            for j,(a,b) in enumerate((('Mara','Ellis'),('Niko','Jules'))):
                _,v,sp,h=capture(core,a,b,word,'.');L=L.write(Observation(h,f'p159-lex-{i}-{j}','predicate',segments(v,sp)[1],word),expected_digest=L.digest)
            for d,mark in DOMAINS.items():
                for j,(a,b) in enumerate((('Zara','Otto'),('Ari','Cora'))):
                    _,v,sp,h=capture(core,a,b,word,mark+'.');M=M.write(Evidence(h,f'p159-sense-{i}-{d}-{j}',word,d,f'sense-{i}-{d}'),expected_digest=M.digest)
        if load!=48:stock=Stable.compile(M,512,seed,False,stock)
        B=Stable(M,256,seed,False,stock.layout);t=time.perf_counter();A=Adaptive.compile(M,seed,stock.layout,prior);elapsed=time.perf_counter()-t
        x=fixed_eval(B);y=fixed_eval(stock);z=A.evaluate();assert set(x)==set(y)==set(z) and len(z)==load*3
        # Independent actual held source receipts with full fixed512 reader. Exact qualified source candidate status expected unless numerical interference.
        from ..purple_vsa2_domain_alias_p139.alias import AliasMemory
        aware=Aware(stock,AliasMemory());pins=(G.digest,L.digest,D.digest,S.digest,J.digest,aware.pin);P=Plan(G,L,D,S,J,aware,pins);batch=Batch(P,Codes(stock,True));rows=[];keys=[]
        for word in ALL[:load]:
            for d,mark in DOMAINS.items():
                for mid in (word,'was '+word+' by'):
                    _,v,sp,h=capture(core,'Maximilian','Annalise',mid,mark+'.');rows.append((v,sp,ContextReceipt.from_observation('plain',h,v,sp),h));keys.append((word,d))
        qs,_=batch.read(rows,expected_pins=pins,expected_plan=P.digest,expected_code=batch.code.pin)
        assert all(q.lexical==k[0] and q.domains==(k[1],) and (q.status=='candidate_only')==y[k] for q,k in zip(qs,keys))
        comp=allocation(stock.layout,(512,)*len(stock.pages),stock.labels);alloc=A.allocation();retained=sum(z[k] for k,v in old.items() if v);previous=sum(old.values());prom=sum(a==256 and b==512 for a,b in zip(prior.widths,A.widths)) if prior else 0
        results.append(dict(load=load,keys=len(z),held_sources=len(qs),correct={'256':sum(x.values()),'512':sum(y.values()),'adaptive':sum(z.values())},missed_fixed=sum(y[k] and not z[k] for k in y),old_retained=retained,old_correct=previous,widths={str(w):A.widths.count(w) for w in (256,512)},promoted=prom,storage={'256':allocation(B.layout,(256,)*len(B.pages),B.labels),'512':comp,'adaptive':alloc},refresh_s=elapsed))
        print(seed,load,results[-1],flush=True);prior=A;old=z;last=load
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));r=results[-1];gate=not any(q['missed_fixed'] or q['old_retained']!=q['old_correct'] for q in results) and r['storage']['adaptive']['total']<=.9*r['storage']['512']['total'];return dict(seed=seed,physical_ticks=0,rows=results,gate=gate)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P159_adaptive_page_width',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True)+'\n')
    finally:core.close()
if __name__=='__main__':main()
