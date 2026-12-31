import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_discourse_trace_p177.trace import event,read
from .trace2 import Trace2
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
SEEDS=(10843,10847)
NAMES=('Talia','Mila','Hector','Lucian','Selena','Nora','Ruth','Tomas','Iona','Valentin','Annalise','Maximilian','Genevieve','Zara','Otto','Ari')
REFS=('the previous agent','the previous patient','the first agent','the first patient')
def run(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));G,L,D,S,M,J,A=fixture(core);aware=Aware(Compiled(M,512,seed),A);pins=(G.digest,L.digest,D.digest,S.digest,J.digest,aware.pin);P=Plan(G,L,D,S,J,aware,pins);N=Memory();R=Memory()
    for i,name in enumerate(NAMES):
        for j,b in enumerate(('Frederick','Cassandra')):
            _,v,sp,h=capture(core,name,b,'met','.');a,c=sp[0];N=N.write(Observation(h,f'p178-name-{i}-{j}','predicate',tuple(point(t) for t in v[a:c]),name),expected_digest=N.digest)
    for i,ref in enumerate(REFS):
        for j,b in enumerate(('Benjamin','Seraphina')):
            _,v,sp,h=capture(core,ref,b,'met','.');a,c=sp[0];R=R.write(Observation(h,f'p178-ref-{i}-{j}','predicate',tuple(point(t) for t in v[a:c]),ref.replace('the ','').replace(' ','-')),expected_digest=R.digest)
    used_s=set(G.sources);used_g=set(G.groups)
    for mem in (L,D,S,J,M,N,R):
        for r in mem.rows:assert r.source not in used_s and r.group not in used_g;used_s.add(r.source);used_g.add(r.group)
    for r in A.rows:assert r.source_a not in used_s and r.source_b not in used_s and r.group not in used_g;used_s.update((r.source_a,r.source_b));used_g.add(r.group)
    def cv(a,b,mid,suffix,scope='plain'):
        _,v,sp,h=capture(core,a,b,mid,suffix);return v,sp,ContextReceipt.from_observation(scope,h,v,sp),h
    results=[];history={}
    for n in (2,4,8,16):
        for w,mode in ((64,"direct"),(64,"demix"),(256,"direct"),(256,"demix"),(256,"chunked")):
            correct=wrong=refused=neg=0;changed=0;before={}
            for cohort in range(4):
                pairs=[(NAMES[(j+cohort*3)%14],NAMES[(j//14+j+5+cohort*3)%14]) for j in range(n)]
                if cohort%2:pairs=list(reversed([(NAMES[(j+(cohort-1)*3)%14],NAMES[(j//14+j+5+(cohort-1)*3)%14]) for j in range(n)]))
                E=tuple(event(P,N,*cv(a,b,'called',DOMAINS['contact'][1]+'.'),i) for i,(a,b) in enumerate(pairs));T=Trace2.compile(E,NAMES,w,seed,mode)
                for i,ref in enumerate(REFS):
                    for passive in (False,True):
                        a,b=(ref,'Otto') if not passive else ('Otto',ref);mid='called' if not passive else 'was called by';v,sp,r,h=cv(a,b,mid,DOMAINS['contact'][1]+'.')
                        x=read(T,P,N,R,v,sp,r,h,expected_trace=T.pin,expected_names=N.digest,expected_refs=R.digest,ordinal=n)
                        prior=E[-1] if i<2 else E[0];expected=prior.actor if i%2==0 else prior.patient
                        if x.status=='hypothesis_only':
                            if (x.actor,x.patient)==(expected,'Otto'):correct+=1
                            else:wrong+=1
                        else:refused+=1
                        assert not x.fact_authority and not x.execution_permitted
                        key=(i,passive)
                        if cohort%2 and key in before:assert before[key][0]==h;changed+=x.actor!=before[key][1] and x.status=='hypothesis_only' and before[key][2]=='hypothesis_only'
                        else:before[key]=(h,x.actor,x.status)
                        # wrong ordinal, stale trace, false source, unknown phrase.
                        for pin,ord,header in (('0'*64,n,h),(T.pin,n+1,h),(T.pin,n,'0'*64)):
                            z=read(T,P,N,R,v,sp,r,header,expected_trace=pin,expected_names=N.digest,expected_refs=R.digest,ordinal=ord);neg+=z.status=='hypothesis_only'
                for a,b,scope,suffix in (('the former','Otto','plain',DOMAINS['contact'][1]+'.'),('the previous agent','Unknownperson','plain',DOMAINS['contact'][1]+'.'),('the previous agent','Otto','reported',DOMAINS['contact'][1]+' according to a report.')):
                    v,sp,r,h=cv(a,b,'called',suffix,scope);x=read(T,P,N,R,v,sp,r,h,expected_trace=T.pin,expected_names=N.digest,expected_refs=R.digest,ordinal=n);neg+=x.status=='hypothesis_only'
            results.append(dict(events=n,width=w,mode=mode,signal_bytes=sum(map(len,T.blobs)),positive=correct+wrong+refused,correct=correct,wrong=wrong,refused=refused,false_accept=neg,negative=4*(8*3+3),same_source_order_changed=changed));print(seed,n,w,results[-1],flush=True)
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));gate=all(r['correct']>=.95*r['positive'] and r['wrong']==r['false_accept']==0 for r in results if r['width']==256 and r['mode']=='demix');return dict(seed=seed,physical_ticks=0,rows=results,gate=gate)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P178_trace_demix',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True)+'\n')
    finally:core.close()
if __name__=='__main__':main()
