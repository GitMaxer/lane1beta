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
from .global_peel import GlobalCode,global_peel
from ..purple_vsa2_domain_alias_p139.alias import Aware,AliasMemory
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10781,10789)
SYLL=('ba','ke','mi','no','ru','ti','ve','zo')
WORDS=ALL+tuple('rel'+''.join(x) for x in itertools.islice(itertools.product(SYLL,repeat=3),384));assert len(WORDS)==len(set(WORDS))==512

def run(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));G,L,D,S,J,a=high_fixture(core,seed);M=a.memory;stock=a.base;old={};last=48;results=[]
    for load in (128,256,512):
        lex=list(L.rows);facts=list(M.rows)
        for i,word in enumerate(WORDS[last:load],last):
            for j,(a,b) in enumerate((('Mara','Ellis'),('Niko','Jules'))):
                _,v,sp,h=capture(core,a,b,word,'.');lex.append(Observation(h,f'p169-lex-{i}-{j}','predicate',segments(v,sp)[1],word))
            for d,mark in DOMAINS.items():
                for j,(a,b) in enumerate((('Zara','Otto'),('Ari','Cora'))):
                    _,v,sp,h=capture(core,a,b,word,mark+'.');facts.append(Evidence(h,f'p169-sense-{i}-{d}-{j}',word,d,f'sense-{i}-{d}'))
        L=Memory(tuple(sorted(lex,key=lambda r:r.source)));M=SenseMemory(tuple(sorted(facts,key=lambda r:r.source)))
        stock=Stable.compile(M,512,seed,False,stock);B=Stable(M,256,seed,False,stock.layout);C=Codes(B,True);D512=Codes(stock,True);Q=Decision(C);Q512=Decision(D512);kk=sorted(B._index);assert len(kk)==3*load
        # Audit exact global score hash on deterministic 1/17 held key sample.
        sampled=kk[::17];raw=C.read_batch(sampled,expected_page=B.pin,expected_code=C.pin);_,receipt=Q.read_batch(sampled,expected_page=B.pin,expected_code=Q.pin,receipt=True);assert receipt['score_sha']==digest_scores(raw[1])
        times={k:[] for k in ('direct256','direct512','peel256','global256')};rng=random.Random(seed)
        for _ in range(3):
            order=list(times);rng.shuffle(order)
            for mode in order:
                t=time.perf_counter()
                if mode=='peel256':reference,_=peel(Q,kk,expected_page=B.pin,expected_code=Q.pin)
                elif mode=='global256':repaired,metrics=global_peel(Q,kk,expected_page=B.pin,expected_code=Q.pin)
                else:
                    code=Q if mode=='direct256' else Q512;v,_=code.read_batch(kk,expected_page=code.page.pin,expected_code=code.pin)
                    if mode=='direct256':direct=v
                    else:base=v
                times[mode].append(time.perf_counter()-t)
        assert repaired==reference
        # Every held raw source receipt is independently resolved, then the numerical call.
        rows=[];keys=[]
        for word in WORDS[:load]:
            for d,mark in DOMAINS.items():
                for mid in (word,'was '+word+' by'):
                    _,v,sp,h=capture(core,'Maximilian','Annalise',mid,mark+'.');rows.append((v,sp,ContextReceipt.from_observation('plain',h,v,sp),h));keys.append((word,d))
        for word in WORDS[:16]:
            for suffix,scope,foreign in ((' on the moon.','plain',False),(' by phone.','reported',False),(' by phone.','plain',True),(' by phone and in court.','plain',False)):
                _,v,sp,h=capture(core,'Maximilian','Annalise',word,suffix);rows.append((v,sp,ContextReceipt.from_observation(scope,h,v,sp),'0'*64 if foreign else h));keys.append(None)
        A=Aware(B,AliasMemory());pins=(G.digest,L.digest,D.digest,S.digest,J.digest,A.pin);P=Plan(G,L,D,S,J,A,pins);pc=GlobalCode(Q);t=time.perf_counter();q,_=Batch(P,pc).read(rows,expected_pins=pins,expected_plan=P.digest,expected_code=pc.pin);source_s=time.perf_counter()-t
        numeric=dict(zip(kk,repaired));correct={};wrong=negative=0
        for x,k in zip(q,keys):
            if k is None:negative+=x.status=='candidate_only';continue
            assert x.lexical==k[0] and x.domains==(k[1],) and (x.status,x.sense)==numeric[k]
            if x.status=='candidate_only':wrong+=x.sense!=M.support(*k)[1]
            correct[k]=x.status=='candidate_only' and x.sense==M.support(*k)[1]
        retained=sum(correct[k] for k,v in old.items() if v);previous=sum(old.values());old=correct;med={k:statistics.median(v) for k,v in times.items()}
        results.append(dict(load=load,keys=len(kk),source_rows=len(rows),correct=sum(correct.values()),direct256=sum(x[0]=='candidate_only' for x in direct),direct512=sum(x[0]=='candidate_only' for x in base),old_retained=retained,old_correct=previous,wrong=wrong,false_accept=negative,metrics=metrics,score_hash_sample=receipt['score_sha'],sampled_global_scores=receipt['scored'],times=med,source_batch_s=source_s,storage=allocation(B.layout,(256,)*len(B.pages),B.labels),global_storage=allocation(stock.layout,(512,)*len(stock.pages),stock.labels)));print(seed,load,results[-1],flush=True);last=load
    # Verify localized conflict and exact restoration; other keys must not change.
    q=Evidence(capture(core,'Una','Viktor',WORDS[0],DOMAINS['d0']+'.')[-1],'p169-conflict',WORDS[0],'d0','other');M2=M.write(q,expected_digest=M.digest);M3=M2.revoke(q.source,q.revision,expected_digest=M2.digest)
    lifecycle=[]
    for mm in (M2,M3):
        Z=Stable(mm,256,seed,False,B.layout);c=Decision(Codes(Z,True));v,_=global_peel(c,kk,expected_page=Z.pin,expected_code=c.pin);ref,_=peel(c,kk,expected_page=Z.pin,expected_code=c.pin);assert v==ref;lifecycle.append(sum(a==b for a,b in zip(v,repaired)))
        if mm is M2:assert v[kk.index((WORDS[0],'d0'))][0]=='conflict'
        else:assert v==repaired
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));gate=all(r['correct']==r['keys'] and r['old_retained']==r['old_correct'] and r['wrong']==r['false_accept']==0 for r in results) and lifecycle==[len(kk)-1,len(kk)] and results[-1]['times']['peel256']/results[-1]['times']['global256']>=2;return dict(seed=seed,physical_ticks=0,rows=results,lifecycle=lifecycle,gate=gate)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P169_global_layer_peel',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True)+'\n')
    finally:core.close()
if __name__=='__main__':main()
