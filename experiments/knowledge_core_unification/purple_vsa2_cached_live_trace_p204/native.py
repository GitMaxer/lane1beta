import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_discourse_trace_p177.trace import event
from ..purple_vsa2_relative_trace_p179.relative import Relative
from ..purple_vsa2_batched_trace_demix_p202.demix import Compiled as Demix
from .live import Live
from ..purple_vsa2_context_trace_pin_p201.joint import generation,envelope
from ..purple_vsa2_trace_hkb_p186.bridge import ObservedTrace
from ..purple_vsa2_sense_hkb_query_p127.bridge import LocationReceipt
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
SEEDS=(11093,11113)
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
    results=[];T=None;L=None;first=None;pin=None
    def observed(a,b,ordinal,context='episode'):
        v,sp,r,h=cv(a,b,'called',DOMAINS['contact'][1]+'.');return (v,sp,r,h),LocationReceipt.from_observation('plain',context,ordinal,h,v,sp)
    for i in range(33):
        a=NAMES[i%64];b=NAMES[(i*3+5)%64];row,loc=observed(a,b,i)
        if i==0:
            first=row;T=ObservedTrace.create(P,N,R,((row,loc),),context='episode',seed=seed);L=Live.compile(T,expected_envelope=envelope(T),expected_generation=generation(T));basis=L.reader.C;continue
        old=L;prev=T;t0=time.perf_counter();L=L.append(row,loc,expected_current=L.pin);update=time.perf_counter()-t0;t1=time.perf_counter();T=T.append(row,loc,expected_trace=T.trace.pin);C=Demix(T.trace,expected_trace=T.trace.pin);cold_update=time.perf_counter()-t1;assert L.observed.trace==T.trace and L.pin==envelope(T) and L.reader.C is basis
        keys=((0,0),(0,1),(len(T.trace.events)-1,0),(len(T.trace.events)-1,1));all_keys=C.keys
        for name,query in (('boundary',keys),('all',all_keys)):
            times={k:[] for k in ('cold','live')};rng=random.Random(seed+i)
            for k in range(5):
                order=list(times);rng.shuffle(order)
                for method in order:
                    t=time.perf_counter()
                    if method=='live':a,ra=L.read(query,expected_current=L.pin)
                    else:b,rb=C.batch(query,expected_trace=T.trace.pin)
                    times[method].append(time.perf_counter()-t)
                assert a==b and ra==rb
            med={k:statistics.median(v) for k,v in times.items()};results.append(dict(i=i,mode=name,queries=len(query),parity=True,correct=sum(v is not None for v in a.values()),refused=sum(v is None for v in a.values()),update=update,cold_update=cold_update,seconds=med,lifecycle_ratio=(cold_update+med['cold'])/(update+med['live'])))
        # Independent controls are ordinary source and context receipts, not mutations.
        if i in (1,16,32):
            v,sp,r,h=row;fv,fsp,fr,fh=first;badloc=LocationReceipt.from_observation('plain','foreign',i+1,h,v,sp);replayloc=LocationReceipt.from_observation('plain','episode',i+1,fh,fv,fsp)
            for rr,ll,ep in ((row,loc,old.pin),(row,badloc,L.pin),(first,replayloc,L.pin)):
                before=L.pin
                try:L.append(rr,ll,expected_current=ep)
                except ValueError:pass
                else:raise AssertionError('unsafe append accepted')
                assert L.pin==before and L.reader.C is basis
            unknown,uloc=observed('unseenpersonxyz',NAMES[0],i+1)
            try:L.append(unknown,uloc,expected_current=L.pin)
            except ValueError:pass
            else:raise AssertionError('unknown source admitted')
            try:L.read(keys,expected_current=old.pin)
            except ValueError:pass
            else:raise AssertionError('stale read')
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));ratios={k:statistics.median(r['lifecycle_ratio'] for r in results if r['mode']==k) for k in ('boundary','all')};return dict(seed=seed,physical_ticks=0,rows=results,ratios=ratios,codebook_bytes=basis.nbytes+L.reader.role.nbytes,layout_bytes=sum(x[1].nbytes+x[2].nbytes for x in L.layout.values()),layout_count=len(L.layout),gate=all(v>=1.2 for v in ratios.values()))
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P204_cached_live_trace',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True)+'\n')
    finally:core.close()
if __name__=='__main__':main()
