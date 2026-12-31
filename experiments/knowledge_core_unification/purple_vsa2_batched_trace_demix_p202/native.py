import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_discourse_trace_p177.trace import event
from ..purple_vsa2_relative_trace_p179.relative import Relative
from .demix import Compiled as Demix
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
SEEDS=(11077,11083)
from ..purple_vsa2_certified_factor_search_p198.native import NAMES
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
    results=[];hist=[];seen=[]
    for i in range(32):
        a=NAMES[i%64];b=NAMES[(i*3+5)%64];E=event(P,N,*cv(a,b,'called',DOMAINS['contact'][1]+'.'),i);hist.append(E);seen.append(E.source)
        if i not in (7,15,23,31):continue
        for length in (4,8,16):
            if length>i+1:continue
            for width in (64,256):
                T=Relative.compile(tuple(hist[-length:]),NAMES,width,seed,length,tuple(seen));t=time.perf_counter();C=Demix(T,expected_trace=T.pin);build=time.perf_counter()-t
                keys=((0,0),(0,1),(length-1,0),(length-1,1));labels=('previous-agent','previous-patient','first-agent','first-patient');stock={k:T.retrieve(ref) for k,ref in zip(keys,labels)};truth={k:T.events[-1-k[0]].actor if k[1]==0 else T.events[-1-k[0]].patient for k in C.keys};
                for name,queries in (('boundary',keys),('all',C.keys)):
                    times={k:[] for k in ('scalar','batch')};rng=random.Random(seed+i+width+length)
                    for repeat in range(5):
                        order=list(times);rng.shuffle(order)
                        for k in order:
                            t=time.perf_counter()
                            if k=='scalar':a=C.scalar(queries,expected_trace=T.pin)
                            else:b,rounds=C.batch(queries,expected_trace=T.pin)
                            times[k].append(time.perf_counter()-t)
                        assert a==b
                    assert all(b[k]==truth[k] or b[k] is None for k in queries)
                    if name=='boundary':assert b==stock
                    med={k:statistics.median(v) for k,v in times.items()};results.append(dict(ordinal=i,length=length,width=width,mode=name,queries=len(queries),correct=sum(b[k]==truth[k] for k in queries),refused=sum(b[k] is None for k in queries),wrong=0,parity=True,rounds=rounds,seconds=med,ratio=med['scalar']/med['batch'],build=build,codebook_bytes=C.C.nbytes+C.role.nbytes));print(seed,results[-1],flush=True)
                for obj,pin in ((T,'0'*64),(replace(T,blob=b'\0'*len(T.blob)),T.pin)):
                    try:Demix(obj,expected_trace=pin)
                    except ValueError:pass
                    else:raise AssertionError('malformed pin/trace accepted')
                try:C.batch(keys,expected_trace='0'*64)
                except ValueError:pass
                else:raise AssertionError('stale read')
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));groups={(r['width'],r['length']):[] for r in results}
    for r in results:
        if r['mode']=='all':groups[(r['width'],r['length'])].append(r['ratio'])
    g={str(k):statistics.median(v) for k,v in groups.items()};return dict(seed=seed,physical_ticks=0,rows=results,median_group_ratios=g,gate=all(v>=1.2 for v in g.values()))
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P202_batched_trace_demix',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True)+'\n')
    finally:core.close()
if __name__=='__main__':main()
