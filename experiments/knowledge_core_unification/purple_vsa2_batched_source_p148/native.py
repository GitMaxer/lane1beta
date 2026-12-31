"""Actual source qualification plan parity and cold/warm timing."""
import argparse,json,random,time,statistics
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..purple_vsa2_source_plan_p146.plan import Plan
from .batch import Batch
from ..purple_vsa2_packed_global_p147.packed import Codes
from ..purple_vsa2_stable_sense_pages_p134.stable import Stable
from ..purple_vsa2_source_plan_p146.fixture import high_fixture
from ..purple_vsa2_alias_common_hkb_p140.fixture import fixture
from ..purple_vsa2_domain_alias_p139.native import ALIASES
from ..purple_vsa2_domain_alias_p139.alias import Aware,read_alias
from ..purple_vsa2_context_sense_p124.sense import Compiled
from ..purple_vsa2_context_sense_p124.native import DOMAINS
from ..purple_vsa2_sense_pages_p133.native import WORDS,DOMAINS as HIGH_DOMAINS
from ..purple_vsa2_compositional_source_p113.native import capture,SCOPES
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10589,10597)

def trial(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    G,L,D,S,M,J,A=fixture(core);aware=Aware(Stable.compile(M,512,seed),A)
    aliases=(G,L,D,S,J,aware);alias_queries=[]
    def add(rows,c,scope,foreign=False):
        _,v,s,h=c;rows.append((v,s,ContextReceipt.from_observation(scope,h,v,s),"0"*64 if foreign else h))
    for a,b in (("Maximilian","Annalise"),("Zhi Wei","Genevieve")):
        for surface,canonical,d,sense,wrong in ALIASES:
            for mid in (surface,"was "+surface+" by"):
                for ctx,suff in SCOPES.items():
                    add(alias_queries,capture(core,a,b,mid,DOMAINS[d][1]+suff),ctx)
                    add(alias_queries,capture(core,a,b,mid,DOMAINS[wrong][0]+suff),ctx)
        add(alias_queries,capture(core,a,b,"phoned"," by phone and over the telephone."),"plain")
        add(alias_queries,capture(core,a,b,"phoned"," by phone and by name."),"plain")
        add(alias_queries,capture(core,a,b,"phoned"," by phone."),"imagined")
        add(alias_queries,capture(core,a,b,"phoned"," by phone."),"plain",True)
    high=high_fixture(core,seed);high_queries=[]
    for lex in WORDS:
        for domain,mark in HIGH_DOMAINS.items():
            for mid in (lex,"was "+lex+" by"):
                add(high_queries,capture(core,"Talia","Witness",mid,mark+"."),"plain")
    for lex in WORDS[:8]:
        add(high_queries,capture(core,"Talia","Witness",lex," on the moon."),"plain")
        add(high_queries,capture(core,"Talia","Witness",lex,HIGH_DOMAINS["d0"]+"."),"plain",True)
    def test(name,lanes,rows):
        g,l,d,s,j,a=lanes;pins=(g.digest,l.digest,d.digest,s.digest,j.digest,a.pin)
        t=time.perf_counter();plan=Plan(g,l,d,s,j,a,pins);compile_s=time.perf_counter()-t
        t=time.perf_counter();code=Codes(a.base,True);batch=Batch(plan,code);code_s=time.perf_counter()-t
        def baseline():
            return [read_alias(g,l,d,s,j,a,v,sp,r,expected_source=h,expected_pins=pins) for v,sp,r,h in rows]
        def fast():
            return [plan.read(v,sp,r,expected_source=h,expected_pins=pins,expected_plan=plan.digest) for v,sp,r,h in rows]
        def batched():
            return batch.read(rows,expected_pins=pins,expected_plan=plan.digest,expected_code=code.pin)
        ref=baseline();got,count=batched();assert ref==got==fast()
        times={k:[] for k in ('plan','batch')};rng=random.Random(seed)
        for _ in range(3):
            modes=list(times);rng.shuffle(modes)
            for m in modes:
                t=time.perf_counter();q=fast() if m=='plan' else batched()[0];times[m].append(time.perf_counter()-t);assert q==ref
        med={k:statistics.median(v) for k,v in times.items()}
        assert all(q.status=='stale_lane' for q in batch.read(rows,expected_pins=pins,expected_plan='foreign',expected_code=code.pin)[0])
        print(seed,name,med,count,flush=True)
        return dict(panel=name,queries=len(rows),candidate=sum(q.status=='candidate_only' for q in ref),
                    statuses={k:sum(q.status==k for q in ref) for k in sorted({q.status for q in ref})},
                    compile_s=compile_s,code_s=code_s,median=med,code_bytes=len(code.code_blob),distinct_numeric_keys=count,parity=True,
                    gate=(name!='high_load' or med['plan']>=3*med['batch'])),plan
    ar,plan=test("aliases",aliases,alias_queries);hr,_=test("high_load",high,high_queries)
    w=next(r for r in A.rows if r.group=="alias-0-0");dead=Aware(aware.base,A.revoke(w.group,w.revision,expected_digest=A.digest))
    pins=plan.pins[:-1]+(dead.pin,)
    v,s,r,h=alias_queries[0]
    assert plan.read(v,s,r,expected_source=h,expected_pins=pins,expected_plan=plan.digest).status=="stale_lane"
    q=Plan(G,L,D,S,J,dead,pins);B=Batch(q,Codes(dead.base,True))
    c=capture(core,"Maximilian","Annalise","phoned"," by phone.");_,v,s,h=c;r=ContextReceipt.from_observation("plain",h,v,s)
    assert B.read([(v,s,r,h)],expected_pins=pins,expected_plan=q.digest,expected_code=B.code.pin)[0][0].status!="candidate_only"
    c=capture(core,"Maximilian","Annalise","called"," by phone.");_,v,s,h=c;r=ContextReceipt.from_observation("plain",h,v,s)
    assert B.read([(v,s,r,h)],expected_pins=pins,expected_plan=q.digest,expected_code=B.code.pin)[0][0].status=="candidate_only"
    assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==start
    return dict(seed=seed,physical_ticks=0,reports=[ar,hr],stale_plan_refused=True,local_alias_refusal=True,gate=ar["gate"] and hr["gate"])

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3])
    assert runtime==("87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71",233)
    seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
    try:
        r=trial(core,seed)
        a.out.write_text(json.dumps(dict(scope="P148_actual_batched_source",runtime=runtime,assets=ASSETS,seeds={str(seed):r}),sort_keys=True,indent=2)+"\n")
    finally:core.close()
if __name__=="__main__":main()
