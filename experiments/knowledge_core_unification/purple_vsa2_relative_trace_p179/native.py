import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_discourse_trace_p177.trace import event
from .relative import Relative,read
from ..purple_vsa2_trace_demix_p178.trace2 import Trace2
from dataclasses import replace
import time,statistics
from ..purple_vsa2_alias_common_hkb_p140.fixture import fixture
from ..purple_vsa2_domain_alias_p139.alias import Aware
from ..purple_vsa2_context_sense_p124.sense import Compiled
from ..purple_vsa2_context_sense_p124.native import DOMAINS
from ..purple_vsa2_compositional_source_p113.native import capture
from ..purple_vsa2_compositional_source_p113.composition import Observation,Memory,point
from ..purple_vsa2_source_plan_p146.plan import Plan
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10853,10859)
NAMES=('Talia','Mila','Hector','Lucian','Selena','Nora','Ruth','Tomas','Iona','Valentin','Annalise','Maximilian','Genevieve','Zara','Otto','Ari')
REFS=('the previous agent','the previous patient','the first agent','the first patient')
def run(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));G,L,D,S,M,J,A=fixture(core);aware=Aware(Compiled(M,512,seed),A);pins=(G.digest,L.digest,D.digest,S.digest,J.digest,aware.pin);P=Plan(G,L,D,S,J,aware,pins);N=Memory();R=Memory()
    for i,name in enumerate(NAMES):
        for j,b in enumerate(('Frederick','Cassandra')):
            _,v,sp,h=capture(core,name,b,'met','.');a,c=sp[0];N=N.write(Observation(h,f'p179-name-{i}-{j}','predicate',tuple(point(t) for t in v[a:c]),name),expected_digest=N.digest)
    for i,ref in enumerate(REFS):
        for j,b in enumerate(('Benjamin','Seraphina')):
            _,v,sp,h=capture(core,ref,b,'met','.');a,c=sp[0];R=R.write(Observation(h,f'p179-ref-{i}-{j}','predicate',tuple(point(t) for t in v[a:c]),ref.replace('the ','').replace(' ','-')),expected_digest=R.digest)
    used_s=set(G.sources);used_g=set(G.groups)
    for mem in (L,D,S,J,M,N,R):
        for r in mem.rows:assert r.source not in used_s and r.group not in used_g;used_s.add(r.source);used_g.add(r.group)
    for r in A.rows:assert r.source_a not in used_s and r.source_b not in used_s and r.group not in used_g;used_s.update((r.source_a,r.source_b));used_g.add(r.group)
    def cv(a,b,mid,suffix,scope='plain'):
        _,v,sp,h=capture(core,a,b,mid,suffix);return v,sp,ContextReceipt.from_observation(scope,h,v,sp),h
    results=[];times=[];T=None;history=[];seen=[];neg=0
    for i in range(32):
        a=NAMES[i%14];b=NAMES[(i+i//14+5)%14];E=event(P,N,*cv(a,b,'called',DOMAINS['contact'][1]+'.'),i);history.append(E);seen.append(E.source)
        if T is None:T=Relative.compile(tuple(history),NAMES,256,seed,16,tuple(seen));continue
        old=T;measure={k:[] for k in ('append','full')};rng=random.Random(seed+i)
        for _ in range(3):
            order=list(measure);rng.shuffle(order)
            for k in order:
                t=time.perf_counter();z=old.append(E,expected_current=old.pin) if k=='append' else Relative.compile(tuple(history[-16:]),NAMES,256,seed,16,tuple(seen));measure[k].append(time.perf_counter()-t)
                if k=='append':T=z
                else:full=z
        assert T.blob==full.blob and T.pin==full.pin
        times.append(dict(ordinal=i,append=statistics.median(measure['append']),full=statistics.median(measure['full'])))
        if i in (7,15,23,31):
            C=Trace2.compile(tuple(replace(e,ordinal=k) for k,e in enumerate(T.events)),NAMES,256,seed,'demix');correct=wrong=refused=other=0
            for j,ref in enumerate(REFS):
                for passive in (False,True):
                    a,b=(ref,'Otto') if not passive else ('Otto',ref);mid='called' if not passive else 'was called by';v,sp,r,h=cv(a,b,mid,DOMAINS['contact'][1]+'.');q=read(T,P,N,R,v,sp,r,h,expected_trace=T.pin,expected_names=N.digest,expected_refs=R.digest,ordinal=i+1)
                    prior=T.events[-1] if j<2 else T.events[0];expected=prior.actor if j%2==0 else prior.patient
                    if q.status=='hypothesis_only':
                        if (q.actor,q.patient)==(expected,'Otto'):correct+=1
                        else:wrong+=1
                    else:refused+=1
                    other+=C.retrieve(ref.replace('the ','').replace(' ','-'))==expected
                    assert not q.fact_authority and not q.execution_permitted
                    for pin,ord,header in ((old.pin,i+1,h),(T.pin,i,h),(T.pin,i+1,'0'*64)):
                        z=read(T,P,N,R,v,sp,r,header,expected_trace=pin,expected_names=N.digest,expected_refs=R.digest,ordinal=ord);neg+=z.status=='hypothesis_only'
            results.append(dict(ordinal=i,capacity=len(T.events),positive=8,correct=correct,wrong=wrong,refused=refused,absolute_correct=other,same_pin=True,signal_bytes=len(T.blob),seen_count=len(T.seen)))
            print(seed,i,results[-1],flush=True)
    # Replay an expired source with forged next ordinal must refuse.
    try:T.append(replace(history[0],ordinal=32),expected_current=T.pin)
    except ValueError:pass
    else:raise AssertionError('expired source replay')
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));ratio=statistics.median(x['full'] for x in times)/statistics.median(x['append'] for x in times);gate=sum(r['correct'] for r in results)>=.95*sum(r['positive'] for r in results) and not neg and not any(r['wrong'] for r in results) and ratio>=2;return dict(seed=seed,physical_ticks=0,rows=results,times=times,ratio=ratio,negative_false=neg,replay_refused=True,gate=gate)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P179_relative_trace',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True)+'\n')
    finally:core.close()
if __name__=='__main__':main()
