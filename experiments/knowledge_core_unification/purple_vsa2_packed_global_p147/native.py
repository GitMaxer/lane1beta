import argparse,json,random,time,statistics
from hashlib import sha256
from pathlib import Path
import numpy as np
from .packed import Codes
from ..purple_vsa2_source_plan_p146.fixture import high_fixture
from ..purple_vsa2_stable_sense_pages_p134.stable import Stable,scores
from ..purple_vsa2_stable_sense_pages_p134.native import WORDS,DOMAINS
from ..purple_vsa2_context_sense_p124.sense import Evidence
from ..purple_vsa2_compositional_source_p113.native import capture
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..purple_vsa2_domain_alias_p139.alias import read_alias
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10579,10583)
def run(core,seed):
    g,l,d,s,j,a=high_fixture(core,seed);m=a.base.memory;p=a.base
    pins=(g.digest,l.digest,d.digest,s.digest,j.digest,a.pin);keys=sorted(p._index)
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));qualified=0
    for word,domain in keys:
        for mid in (word,'was '+word+' by'):
            _,v,sp,h=capture(core,'Maximilian','Annalise',mid,DOMAINS[domain]+'.');r=ContextReceipt.from_observation('plain',h,v,sp)
            q=read_alias(g,l,d,s,j,a,v,sp,r,expected_source=h,expected_pins=pins)
            assert q.status=='candidate_only' and q.lexical==word and q.domains==(domain,)
            qualified+=1
    def stock(p,ks):
        out=[];raw=[]
        for k in ks:
            st,t=p.memory.support(*k)
            if st!='qualified':out.append((st,None));raw.append(None);continue
            vv=dict((s,v) for v,s in scores(p.pages[p._index[k]],*k,p.labels));vals=tuple(vv[s] for s in p.labels);raw.append(vals)
            votes=sorted(zip(vals,p.labels),reverse=True)
            out.append(('candidate_only',votes[0][1]) if votes[0][0]>=p.width//2 and (len(votes)==1 or votes[0][0]-votes[1][0]>=p.width//4) and votes[0][1]==t else ('interference',None))
        return tuple(out),tuple(raw)
    results=[]
    for w in (256,512):
        z=Stable(m,w,seed,False,p.layout);ks=keys+[('missing','d0'),(keys[0][0],'unknown')];modes={};compile_t={}
        for mode,packed in [('dense',False),('packed',True)]:
            t=time.perf_counter();modes[mode]=Codes(z,packed);compile_t[mode]=time.perf_counter()-t
        def f(mode,zz=z,kk=ks):
            if mode=='stock':return stock(zz,kk)
            code=modes[mode];return code.read_batch(kk,expected_page=zz.pin,expected_code=code.pin)
        # independently compare the actual scalar reader (not only duplicated decision).
        ref=f('stock');assert tuple(z.read(*k) for k in ks)==ref[0]
        times={mode:[] for mode in ('stock','dense','packed')};rng=random.Random(seed)
        for _ in range(3):
            order=list(times);rng.shuffle(order)
            for mode in order:
                t=time.perf_counter();got=f(mode);times[mode].append(time.perf_counter()-t);assert got==ref
        # Conflict, revoke, revision freshness. Recompile numeric memory; old code refuses new pin.
        word,domain=keys[0];bad=Evidence(capture(core,'Una','Viktor',word,DOMAINS[domain]+'.')[-1],'p147-conflict',word,domain,'other-sense')
        mm=m.write(bad,expected_digest=m.digest);rr=mm.revoke(bad.source,bad.revision,expected_digest=mm.digest)
        for state in (mm,rr):
            new=Stable.compile(state,w,seed,False,z);C=Codes(new,True);assert C.read_batch(ks,expected_page=new.pin,expected_code=C.pin)==stock(new,ks)
            try:modes['packed'].read_batch(ks,expected_page=new.pin,expected_code=modes['packed'].pin)
            except ValueError:pass
            else:raise AssertionError('stale accepted')
        med={k:statistics.median(v) for k,v in times.items()};alloc={k:len(v.code_blob) for k,v in modes.items()}
        results.append(dict(width=w,keys=len(keys),global_scores=len(keys)*len(z.labels),parity=True,allocation=alloc,compile_s=compile_t,times=med,gate=alloc['packed']<alloc['dense']*.25 and med['stock']>med['packed']*2))
        print(seed,w,results[-1],flush=True)
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    return dict(seed=seed,qualified=qualified,physical_ticks=0,rows=results)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P147_global_packed_codes',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True)+'\n')
    finally:core.close()
if __name__=='__main__':main()
