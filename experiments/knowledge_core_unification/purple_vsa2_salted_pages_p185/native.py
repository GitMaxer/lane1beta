import argparse,json,random,time,statistics,itertools
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_adaptive_width_p159.native import ALL,DOMAINS
from ..purple_vsa2_adaptive_width_p159.adaptive import allocation
from ..purple_vsa2_source_plan_p146.fixture import high_fixture
from ..purple_vsa2_stable_sense_pages_p134.stable import Stable
from ..purple_vsa2_context_sense_p124.sense import Evidence,SenseMemory
from ..purple_vsa2_compositional_source_p113.native import capture
from ..purple_vsa2_compositional_source_p113.composition import Observation,Memory,segments
from ..purple_vsa2_source_plan_p146.plan import Plan
from ..purple_vsa2_batched_source_p148.batch import Batch
from ..purple_vsa2_packed_global_p147.packed import Codes
from ..purple_vsa2_bounded_decision_p167.decision import Decision,digest_scores
from ..purple_vsa2_parallel_cancel_p163.parallel import peel
from ..purple_vsa2_sparse_spill_p183.spill import Spill
from .salt import SaltPage,Packed as SaltPacked
from .decision import Decision as SaltDecision
from .peel import GlobalCode as SaltCode,global_peel as salt_peel
from ..purple_vsa2_page_density_p181.wide import Page,Packed
from ..purple_vsa2_page_density_p181.decision import Decision as WideDecision
from ..purple_vsa2_page_density_p181.peel import GlobalCode,global_peel
from ..purple_vsa2_domain_alias_p139.alias import Aware,AliasMemory
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10907,10913)
SYLL=('ba','ke','mi','no','ru','ti','ve','zo')
WORDS=ALL+tuple('rel'+''.join(x) for x in itertools.islice(itertools.product(SYLL,repeat=3),384));assert len(WORDS)==len(set(WORDS))==512

def run(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));G,L,D,S,J,a=high_fixture(core,seed);M=a.memory;stock=a.base;old={};previous={};last=48;results=[]
    for load in (128,256,512):
        lex=list(L.rows);facts=list(M.rows)
        for i,word in enumerate(WORDS[last:load],last):
            for j,(a,b) in enumerate((('Mara','Ellis'),('Niko','Jules'))):
                _,v,sp,h=capture(core,a,b,word,'.');lex.append(Observation(h,f'p183-lex-{i}-{j}','predicate',segments(v,sp)[1],word))
            for d,mark in DOMAINS.items():
                for j,(a,b) in enumerate((('Zara','Otto'),('Ari','Cora'))):
                    _,v,sp,h=capture(core,a,b,word,mark+'.');facts.append(Evidence(h,f'p183-sense-{i}-{d}-{j}',word,d,f'sense-{i}-{d}'))
        L=Memory(tuple(sorted(lex,key=lambda r:r.source)));M=SenseMemory(tuple(sorted(facts,key=lambda r:r.source)))
        stock=Stable.compile(M,512,seed,False,stock);D512=Decision(Codes(stock,True));kk=sorted(stock._index);base,_=D512.read_batch(kk,expected_page=stock.pin,expected_code=D512.pin);assert len(kk)==3*load
        # Every held raw source receipt is independently resolved, then the numerical call.
        rows=[];keys=[]
        for word in WORDS[:load]:
            for d,mark in DOMAINS.items():
                for mid in (word,'was '+word+' by'):
                    _,v,sp,h=capture(core,'Maximilian','Annalise',mid,mark+'.');rows.append((v,sp,ContextReceipt.from_observation('plain',h,v,sp),h));keys.append((word,d))
        for word in WORDS[:16]:
            for suffix,scope,foreign in ((' on the moon.','plain',False),(' by phone.','reported',False),(' by phone.','plain',True),(' by phone and in court.','plain',False)):
                _,v,sp,h=capture(core,'Maximilian','Annalise',word,suffix);rows.append((v,sp,ContextReceipt.from_observation(scope,h,v,sp),'0'*64 if foreign else h));keys.append(None)
        for cap in (24,25):
            compile_t=time.perf_counter();root_preserved=True;splits=0
            if cap==24:
                saved=Spill.compile(M,seed,previous.get(cap));B=saved.page;splits=saved.spilled;Q=WideDecision(Packed(B));fn=global_peel;wrapper=GlobalCode;alloc=allocation(B.layout,(256,)*len(B.pages),B.labels);attempts=changes=fail=0
            else:
                saved=SaltPage.compile(M,seed,previous.get(cap));B=saved;packed=SaltPacked(B);Q=SaltDecision(packed);fn=salt_peel;wrapper=SaltCode;alloc=packed.allocation();attempts=B.attempts;changes=B.changed;fail=B.failed
                if cap in previous:root_preserved=all(B._index[k]==i for k,i in previous[cap]._index.items());assert root_preserved
            compile_s=time.perf_counter()-compile_t;t=time.perf_counter();direct,_=Q.read_batch(kk,expected_page=B.pin,expected_code=Q.pin);direct_s=time.perf_counter()-t
            timings=[]
            for _ in range(3):
                t=time.perf_counter();repaired,metrics=fn(Q,kk,expected_page=B.pin,expected_code=Q.pin);timings.append(time.perf_counter()-t)
            A=Aware(B,AliasMemory());pins=(G.digest,L.digest,D.digest,S.digest,J.digest,A.pin);P=Plan(G,L,D,S,J,A,pins);pc=wrapper(Q);q,_=Batch(P,pc).read(rows,expected_pins=pins,expected_plan=P.digest,expected_code=pc.pin)
            numeric=dict(zip(kk,repaired));correct={};wrong=negative=0
            for x,k in zip(q,keys):
                if k is None:negative+=x.status=='candidate_only';continue
                assert x.lexical==k[0] and x.domains==(k[1],) and (x.status,x.sense)==numeric[k]
                if x.status=='candidate_only':wrong+=x.sense!=M.support(*k)[1]
                correct[k]=x.status=='candidate_only' and x.sense==M.support(*k)[1]
            before=old.get(cap,{});retained=sum(correct[k] for k,v in before.items() if v);prior=sum(before.values());old[cap]=correct;previous[cap]=saved
            results.append(dict(load=load,cap=cap,keys=len(kk),source_rows=len(rows),correct=sum(correct.values()),direct256=sum(x[0]=='candidate_only' for x in direct),direct512=sum(x[0]=='candidate_only' for x in base),old_retained=retained,old_correct=prior,wrong=wrong,false_accept=negative,metrics=metrics,splits=splits,root_preserved=root_preserved,pages=len(B.pages),compile_s=compile_s,median_s=statistics.median(timings),direct_s=direct_s,attempts=attempts,salt_changed=changes,failed_certificate=fail,storage=alloc,global_storage=allocation(stock.layout,(512,)*len(stock.pages),stock.labels)));print(seed,load,cap,results[-1],flush=True)
        last=load
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));reference=next(r for r in results if r['load']==512 and r['cap']==24)['storage']['total'];passed=[cap for cap in (25,) if all(r['correct']==r['keys'] and r['old_retained']==r['old_correct'] and r['wrong']==r['false_accept']==0 for r in results if r['cap']==cap) and next(r for r in results if r['load']==512 and r['cap']==cap)['storage']['total']<=.9*reference];return dict(seed=seed,physical_ticks=0,rows=results,passed_caps=passed)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P185_salted_pages',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True)+'\n')
    finally:core.close()
if __name__=='__main__':main()
