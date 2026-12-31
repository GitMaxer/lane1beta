import argparse,json,random,time
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_joint_demix_p161.demix import demix,Transient
from ..purple_vsa2_selective_demix_p162.repair import repair
from .parallel import peel
import statistics
from ..purple_vsa2_adaptive_width_p159.adaptive import allocation,fixed_eval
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
SEEDS=(10721,10723)
EXTRA=tuple(('described explained compared counted calculated estimated classified divided assembled repaired replaced removed inserted joined separated combined ordered sorted arranged packed unpacked washed cleaned painted printed copied folded stretched compressed measured weighed balanced lifted dropped placed stored retrieved received delivered sent collected gathered shared distributed borrowed returned purchased sold traded offered requested refused granted denied allowed prohibited promised suggested recommended advised praised criticized questioned challenged examined reviewed inspected evaluated assessed analyzed studied investigated explored discovered invented designed constructed adapted modified transformed organized planned scheduled').split())
ALL=tuple(dict.fromkeys(WORDS+EXTRA));assert len(ALL)>=128;ALL=ALL[:128]
def run(core,seed):
    from ..purple_vsa2_domain_alias_p139.alias import AliasMemory
    G,L,D,S,J,a=high_fixture(core,seed);M=a.memory;stock=a.base;prior={};history={};last=48;results=[];start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    for load in (48,80,128):
        for i,word in enumerate(ALL[last:load],last):
            for j,(a,b) in enumerate((("Mara","Ellis"),("Niko","Jules"))):
                _,v,sp,h=capture(core,a,b,word,'.');L=L.write(Observation(h,f'p163-lex-{i}-{j}','predicate',segments(v,sp)[1],word),expected_digest=L.digest)
            for d,mark in DOMAINS.items():
                for j,(a,b) in enumerate((("Zara","Otto"),("Ari","Cora"))):
                    _,v,sp,h=capture(core,a,b,word,mark+'.');M=M.write(Evidence(h,f'p163-sense-{i}-{d}-{j}',word,d,f'sense-{i}-{d}'),expected_digest=M.digest)
        if load!=48:stock=Stable.compile(M,512,seed,False,stock)
        y=fixed_eval(stock);rows=[];keys=[]
        for word in ALL[:load]:
            for d,mark in DOMAINS.items():
                for mid in (word,'was '+word+' by'):
                    _,v,sp,h=capture(core,'Maximilian','Annalise',mid,mark+'.');rows.append((v,sp,ContextReceipt.from_observation('plain',h,v,sp),h));keys.append((word,d))
        for word in ALL[:8]:
            for suffix,scope,foreign in ((' on the moon.','plain',False),(' by phone.','reported',False),(' by phone.','plain',True),(' by phone and in court.','plain',False)):
                _,v,sp,h=capture(core,'Maximilian','Annalise',word,suffix);rows.append((v,sp,ContextReceipt.from_observation(scope,h,v,sp),'0'*64 if foreign else h));keys.append(None)
        def plan(a):
            aware=Aware(a,AliasMemory());pins=(G.digest,L.digest,D.digest,S.digest,J.digest,aware.pin);P=Plan(G,L,D,S,J,aware,pins)
            return P, pins
        P,pins=plan(stock);base=Batch(P,Codes(stock,True)).read(rows,expected_pins=pins,expected_plan=P.digest,expected_code=Codes(stock,True).pin)[0]
        assert all((q.status=='candidate_only')==bool(k and y[k]) for q,k in zip(base,keys))
        B=Stable(M,256,seed,False,stock.layout);C=Codes(B,True);D512=Codes(stock,True);kk=sorted(B._index);full,_=demix(B,False);full_tuple=tuple(full[k] for k in kk)
        z,metrics=peel(C,kk,expected_page=B.pin,expected_code=C.pin);assert z==full_tuple
        times={k:[] for k in ('full','repair','peel','direct256','direct512')};rng=random.Random(seed)
        for subset_name,subset in (('all',kk),('subset',kk[::8])):
            times={k:[] for k in times}
            for _ in range(3):
                order=list(times);rng.shuffle(order)
                for mode in order:
                    t=time.perf_counter()
                    if mode=='full':f,_=demix(B,False);got=tuple(f[k] for k in subset);assert got==tuple(full[k] for k in subset)
                    elif mode=='repair':got,_=repair(C,subset,expected_page=B.pin,expected_code=C.pin);assert got==tuple(full[k] for k in subset)
                    elif mode=='peel':got,met=peel(C,subset,expected_page=B.pin,expected_code=C.pin);assert got==tuple(full[k] for k in subset)
                    else:
                        c=C if mode=='direct256' else D512;got,_=c.read_batch(subset,expected_page=c.page.pin,expected_code=c.pin)
                    times[mode].append(time.perf_counter()-t)
            med={k:statistics.median(v) for k,v in times.items()};results.append(dict(load=load,subset=subset_name,keys=len(subset),metrics=met,times=med,ratio=med['repair']/med['peel'],full_ratio=med['full']/med['peel'],direct512_ratio=med['direct512']/med['peel']))
        A=Transient(B,dict(zip(kk,z)),False);P,pins=plan(A);qs=[P.read(v,sp,r,expected_source=h,expected_pins=pins,expected_plan=P.digest) for v,sp,r,h in rows]
        wrong=bad=0;cur={}
        for q,k in zip(qs,keys):
            if k is None:bad+=q.status=='candidate_only';continue
            if q.status=='candidate_only':wrong+=q.sense!=M.support(*k)[1]
            ok=q.status=='candidate_only' and q.sense==M.support(*k)[1];cur[k]=ok
        prior=history.get('repair',{});retained=sum(cur[k] for k,v in prior.items() if v);previous=sum(prior.values());history['repair']=cur
        results[-2].update(correct=sum(cur.values()),global512=sum(y.values()),old_retained=retained,old_correct=previous,wrong=wrong,false_accept=bad,held_sources=sum(k is not None for k in keys),negative_sources=sum(k is None for k in keys),storage=allocation(B.layout,(256,)*len(B.pages),B.labels),global_storage=allocation(stock.layout,(512,)*len(stock.pages),stock.labels));print(seed,load,results[-2],flush=True)
        last=load
    # Actual source conflict and revoke: same logical layout, independent veto.
    q=Evidence(capture(core,'Una','Viktor',ALL[0],DOMAINS['d0']+'.')[-1],'p163-conflict',ALL[0],'d0','other');M2=M.write(q,expected_digest=M.digest);M3=M2.revoke(q.source,q.revision,expected_digest=M2.digest)
    for mm in (M2,M3):
        P=Stable(mm,256,seed,False,B.layout);code=Codes(P,True);expected,_=demix(P,False);got,_=peel(code,kk,expected_page=P.pin,expected_code=code.pin);assert got==tuple(expected[k] for k in kk)
        if mm is M2:assert got[kk.index((ALL[0],'d0'))][0]=='conflict'
        else:assert got==z
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));r=[q for q in results if q['subset']=='all'];gate=all(q['correct']>=q['global512'] and q['old_retained']==q['old_correct'] and q['wrong']==q['false_accept']==0 for q in r) and r[-1]['ratio']>=2;return dict(seed=seed,physical_ticks=0,rows=results,conflict_revoke=True,gate=gate)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P163_parallel_cancel',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True)+'\n')
    finally:core.close()
if __name__=='__main__':main()
