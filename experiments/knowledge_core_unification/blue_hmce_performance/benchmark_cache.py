"""CPU actual V1 encode/profile, R1 literal synthetic observations only.

No labels accessed by cache or profile algorithms; split metadata used only
to admit FIT/CAL, select held source observations and measure exact receipts.
"""
from __future__ import annotations
import argparse, cProfile, gc, hashlib, json, os, pstats, resource, statistics, sys, time
from pathlib import Path
import numpy as np
import typed_geometry as v1
from cache_atlas import CachedAtlas64, allocation_audit, PIN
import dataset

SEEDS=(5801,5839,5851)
FAMILIES=('local','sparse_mix','global_mix')
MODES=('baseline','code','typed','full')
VARIANTS=tuple(v1.VARIANTS)
CONFIG=dict(max_edges_per_dest=2,bridge_strength=.25,angle=.35)
def require(x,m):
    if not x:raise RuntimeError(m)
def sha(x):return hashlib.sha256(x).hexdigest()
def recsha(rs):
    # All fields including block receipts and actual source/vector SHA bind to digest
    # comparisons below; this checksum independently pins ordered bytes/digests.
    h=hashlib.sha256()
    for r in rs:
        h.update(r.typed_bytes);h.update(r.vector_bytes);h.update(r.digest.encode('ascii'))
    return h.hexdigest()
def checked(actual,expected):
    require(len(actual)==len(expected),'receipt length')
    for a,b in zip(actual,expected):
        require(a==b and a.typed_bytes==b.typed_bytes and a.vector_bytes==b.vector_bytes and a.digest==b.digest,
                'exact receipt parity failure')
        require(not a.typed.flags.writeable and not a.vector.flags.writeable,'immutable public vector')
def timed_pass(model,requests):
    gc.collect();enabled=gc.isenabled();gc.disable()
    try:
        start=time.perf_counter_ns()
        out=[model.encode(o,b,v) for o,b,v in requests]
        return (time.perf_counter_ns()-start)/1e9,out
    finally:
        if enabled:gc.enable()
def bare_pass(model,requests):return [model.encode(o,b,v)for o,b,v in requests]
def stats(m):
    return {} if not hasattr(m,'cache_stats')else m.cache_stats()['tally']
def delta(before,after):
    return {k:int(v-before.get(k,0))for k,v in after.items()if v-before.get(k,0)}
def reset(m):
    if hasattr(m,'clear_cache'):m.clear_cache()
def timing(m,requests,expected,repeats,*,prime=None):
    ts=[];deltas=[]
    for _ in range(repeats):
        reset(m)
        if prime is not None:bare_pass(m,prime)
        before=stats(m);t,out=timed_pass(m,requests);after=stats(m)
        checked(out,expected);ts.append(t);deltas.append(delta(before,after))
    return dict(calls=len(requests),seconds=ts,median_seconds=statistics.median(ts),
                median_us_per_call=statistics.median(ts)*1e6/len(requests),
                tally_deltas=deltas,exact_receipts_checked=len(requests)*repeats,
                receipt_sha=recsha(expected))
def workload(rows,seed,n):
    # Only split category used here; no hidden target labels.
    pool=[r for r in rows if r.gold.split.startswith('held')]
    g=np.random.default_rng(np.random.SeedSequence([seed,9713]))
    order=g.permutation(len(pool))[:n]
    samples=[pool[int(i)]for i in order]
    require(len(samples)==n,'fixed held source inventory')
    unique=[(s.observation,s.base_query,v)for s in samples for v in VARIANTS]
    changed=[(s.observation,np.roll(s.base_query,1).astype(np.float32),v)for s in samples for v in VARIANTS]
    require(all(b.tobytes()!=d.tobytes()for (_,b,_),(_,d,_)in zip(unique,changed)),'actual changed base bytes')
    single=[(s.observation,s.base_query,'adaptive')for s in samples]
    return samples,unique,changed,single
def fit_owner(rows,seed,mode):
    m=v1.TypedAtlas64(seed=seed,**CONFIG)if mode=='baseline'else CachedAtlas64(seed=seed,**CONFIG,cache_mode=mode)
    t0=time.perf_counter()
    for r in rows:
        spl=r.gold.split
        if spl in ('fit','fit_trajectory','cal'):m.observe(r.observation,split='cal'if spl=='cal'else'fit')
    obs_t=time.perf_counter()-t0;t0=time.perf_counter();s=m.fit();fit_t=time.perf_counter()-t0
    require(s['fit_sources']==896 and s['cal_sources']==384,'exact source split')
    return m,dict(observe_seconds=obs_t,fit_seconds=fit_t,summary=s)
def cp_profile(m,requests):
    p=cProfile.Profile();p.enable();bare_pass(m,requests);p.disable()
    st=pstats.Stats(p)
    rows=[]
    for (name,line,fn),(cc,nc,tt,ct,callers)in st.stats.items():
        if name.endswith('typed_geometry.py'):
            rows.append(dict(function=fn,line=line,primitive_calls=cc,total_calls=nc,exclusive_s=tt,inclusive_s=ct))
    return dict(profile_total_s=st.total_tt,rows=sorted(rows,key=lambda a:-a['inclusive_s']))
def micro(m,samples,repeats=3):
    typed=[m._typed(s.observation,'adaptive')[1]for s in samples]
    tasks={
      'validate_many':lambda s,i:s.observation.validate(),
      'receipt_sha_many':lambda s,i:s.observation.receipt_sha(),
      'raw_blocks_many':lambda s,i:m._raw_blocks(s.observation),
      'typed_adaptive_many':lambda s,i:m._typed(s.observation,'adaptive'),
      'typed_sham_many':lambda s,i:m._typed(s.observation,'sham'),
      'transport_many':lambda s,i:m._transport(s.base_query,typed[i],'adaptive'),
      'pure_code_many':lambda s,i:v1.code(m.seed,'identity',[s.observation.identity.text(s.observation.raw)],m.layout.identity),
    }
    out={}
    for name,fn in tasks.items():
        ts=[]
        for _ in range(repeats):
            gc.collect();t0=time.perf_counter_ns()
            for i,s in enumerate(samples):fn(s,i)
            ts.append((time.perf_counter_ns()-t0)/1e9)
        out[name]=dict(calls=len(samples),median_us_per_call=statistics.median(ts)*1e6/len(samples),seconds=ts)
    return out
def one(seed,family,n,repeats):
    start=time.perf_counter()
    rows=dataset.build(seed,family,v1)
    samples,unique,changed,single=workload(rows,seed,n)
    outputs={}
    base,base_fit=fit_owner(rows,seed,'baseline')
    expected_unique=bare_pass(base,unique);expected_changed=bare_pass(base,changed);expected_single=bare_pass(base,single)
    snapshot=base.bridge_snapshot()
    expected_summary=base.summary()
    profile=cp_profile(base,unique)
    microtiming=micro(base,samples)
    for mode in MODES:
        if mode=='baseline':m,f=base,base_fit
        else:m,f=fit_owner(rows,seed,mode)
        require(f['summary']==expected_summary,'fit summary parity')
        require(m.bridge_snapshot()==snapshot,'fit exact bridge snapshot parity')
        result={}
        result['unique_single_cold']=timing(m,single,expected_single,repeats)
        result['multi_variant_cold']=timing(m,unique,expected_unique,repeats)
        result['multi_variant_repeat_warm']=timing(m,unique,expected_unique,repeats,prime=unique)
        result['multi_variant_changed_base_warm']=timing(m,changed,expected_changed,repeats,prime=unique)
        require(m.summary()==expected_summary,'eval mutated model')
        outputs[mode]=dict(training=dict(observe_seconds=f['observe_seconds'],fit_seconds=f['fit_seconds']),
                           performance=result,allocation=allocation_audit(m)if mode=='baseline'else m.allocation_audit())
        if mode!='baseline':del m
    for mode,x in outputs.items():
        for k,r in x['performance'].items():
            ref=outputs['baseline']['performance'][k]['median_seconds']
            r['speedup_vs_baseline']=ref/r['median_seconds']
    return dict(seed=seed,family=family,held_source_count=n,fit_sources=896,cal_sources=384,
                model_sha=expected_summary['model_sha'],candidate_parameter_counts=expected_summary['parameters'],
                model_snapshot_sha=snapshot['sha256'],profile=profile,microtiming=microtiming,modes=outputs,
                peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                wall_s=time.perf_counter()-start)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--n',type=int,default=128)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--pair',action='store_true',help='3 paired seed/family workloads (first qualification)')
    a=p.parse_args()
    require(1<=a.n<=128 and 1<=a.repeats<=5,'bounded workload')
    require(hashlib.sha256(Path(v1.__file__).read_bytes()).hexdigest()==PIN,'fixed donor source SHA')
    pairs=list(zip(SEEDS,FAMILIES))if a.pair else[(s,f)for s in SEEDS for f in FAMILIES]
    result=dict(scope='detached CPU actual encode, no physical ticks/GPU/energy/knowledge acquisition',
                pin=PIN,settings=dict(n=a.n,repeats=a.repeats,pairs=pairs,variants=VARIANTS),
                environment=dict(python=sys.version.split()[0],numpy=np.__version__,threads={k:os.environ.get(k)for k in('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')}),
                rows=[])
    for seed,family in pairs:
        r=one(seed,family,a.n,a.repeats);result['rows'].append(r)
        # Incremental atomic checkpoint for bounded cycle recovery.
        tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,allow_nan=False));tmp.replace(a.out)
        print(seed,family,'wall',round(r['wall_s'],2),'peakRSSKiB',r['peak_process_rss_kib'],
              {mode:{k:round(z['speedup_vs_baseline'],3)for k,z in m['performance'].items()}for mode,m in r['modes'].items()},flush=True)
if __name__=='__main__':main()
