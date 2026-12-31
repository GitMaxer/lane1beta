"""M211 packed private source inventory exact vs M207 original owner.\nActual KIT source waves, same numeric solver/receipt generation.\nTiming CPU owner operations, logical Python object footprint, not runtime RSS.\n"""
import argparse,json,hashlib,time,sys
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows,encode
from .benchmark_kit_signed_operators import effect,features
from .benchmark_scope_operator import Native
from .protected_effect_growth import observe,ProtectedEffectGrowth
from .prepared_protected_effect_growth import PreparedProtectedEffectGrowth
from .intervention_geometry import _pin

def run(seed,rs,cache,native_pin,max_width=1024):
    groups=sorted({r['group'] for r in rs});rng=np.random.default_rng(seed);groups=list(rng.permutation(groups));nf=int(.5*len(groups));ns=int(.25*len(groups));sets=[set(groups[:nf]),set(groups[nf:nf+ns]),set(groups[nf+ns:])]
    split={k:[i for i,r in enumerate(rs) if r['group'] in g] for k,g in zip(('base','new','external'),sets)}
    fi,su,he=(split[k] for k in ('base','new','external'))
    Y=np.stack([effect(r) for r in rs]);scale=np.maximum(Y[fi].std(0),[.35,.35,np.pi/4]);Y=Y/scale
    caps={i:[q for q in r['captions'] if q in cache] for i,r in enumerate(rs)}
    old=[(i,q) for i in fi for q in caps[i]];support=[(i,caps[i][0]) for i in su if caps[i]];alt=[(i,q) for i in su for q in caps[i][1:]]
    if min(map(len,(old,support,alt)))<8:return dict(seed=seed,qualified=False)
    vv=sorted({v for i,q in old+support for v in features(q,'context_sparse')});vi={v:i for i,v in enumerate(vv)};df=np.zeros(len(vv))
    for i,q in old:
        for t in set(features(q,'context_sparse')):df[vi[t]]+=1
    idf=np.log((len(old)+1)/(df+1))+1
    # Fixed prefix of same deterministic signed geometry as M203/204.
    H=np.stack([np.random.default_rng((seed+int(hashlib.sha256(t.encode()).hexdigest()[:16],16))%(2**63)).integers(0,2,size=max_width,dtype=np.int8)*2-1 for t in vv])
    ep=_pin(('KIT-protected-growth-encoder',seed,max_width,native_pin,vv,tuple(map(float,idf)),tuple(map(float,scale))))
    raw={}
    for q in sorted({q for i,q in old+support+alt}):
        v=np.zeros(len(vi))
        for t in features(q,'context_sparse'):
            if t in vi:v[vi[t]]+=1
        raw[q]=(v*idf)@H
    def ob(i,qs):
        z=[raw[q] for q in qs if np.linalg.norm(raw[q])>1e-12]
        return observe(rs[i]['id'],rs[i]['pin'],z,Y[i],max_width=max_width) if z else None
    base=[o for i in fi if (o:=ob(i,caps[i])) is not None]
    order=list(rng.permutation(len(support)));waves=[]
    for ix in np.array_split(order,4):
        w=[o for j in ix if (o:=ob(support[j][0],(support[j][1],))) is not None]
        if w:waves.append(w)
    kw=dict(initial_width=256,max_width=max_width,extensions=(128,256,512),observed_ratio=.2,conflict_tolerance=tuple(np.array([.35,.35,np.pi/4])/scale))
    t=time.perf_counter();a=ProtectedEffectGrowth(base,ep,**kw);init_a=time.perf_counter()-t
    t=time.perf_counter();b=PreparedProtectedEffectGrowth(base,ep,**kw);init_b=time.perf_counter()-t
    assert a.pin()==b.pin()
    steps=[];history=list(base);query_checks=0;stale=0
    for wave in waves:
        probes=[o.raw_keys[0] for o in history[::max(1,len(history)//8)]]
        prior=[(x,a.query(x,expected=a.pin(),expected_encoder=ep)) for x in probes]
        t=time.perf_counter();pa=a.append(wave,expected=a.pin());ta=time.perf_counter()-t
        t=time.perf_counter();pb=b.append(wave,expected=b.pin());tb=time.perf_counter()-t
        assert pa==pb and np.array_equal(a.diagnostics()['weight'],b.diagnostics()['weight'])
        history+=list(wave);probes=[o.raw_keys[0] for o in history[::max(1,len(history)//12)]]
        t=time.perf_counter();qa=[a.query(x,expected=pa,expected_encoder=ep) for x in probes];tqa=time.perf_counter()-t
        t=time.perf_counter();qb=[b.query(x,expected=pb,expected_encoder=ep) for x in probes];tqb=time.perf_counter()-t
        assert qa==qb;query_checks+=len(qa)
        for x,r in zip(probes,qa):
            if r is not None:assert b.resolve(r,x,expected=pb,expected_encoder=ep,expected_receipt=r.digest()) is not None
        # The previous generation is refused regardless of exact cue.
        for x,r in prior:
            if r is not None:
                assert a.resolve(r,x,expected=pa,expected_encoder=ep,expected_receipt=r.digest()) is None
                assert b.resolve(r,x,expected=pb,expected_encoder=ep,expected_receipt=r.digest()) is None;stale+=1
        steps.append(dict(append_original=ta,append_packed=tb,query_original=tqa,query_packed=tqb,checks=len(qa)))
    victim=waves[0][0];t=time.perf_counter();pa=a.retire(victim.source,victim.source_pin,expected=a.pin());ra=time.perf_counter()-t
    t=time.perf_counter();pb=b.retire(victim.source,victim.source_pin,expected=b.pin());rb=time.perf_counter()-t
    assert pa==pb and np.array_equal(a.diagnostics()['weight'],b.diagnostics()['weight'])
    # Logical resident Python tuple/floats vs immutable source bytes, not RSS.
    rows0=a._base+tuple(o for w in a._waves for o in w);rows1=b._base+tuple(o for w in b._waves for o in w)
    tuple_bytes=sum(sys.getsizeof(o.raw_keys)+sum(sys.getsizeof(x)+sum(sys.getsizeof(v) for v in x) for x in o.raw_keys)+sys.getsizeof(o.effect)+sum(sys.getsizeof(v) for v in o.effect) for o in rows0)
    packed_bytes=sum(sys.getsizeof(o.key_bytes)+sys.getsizeof(o.effect_bytes) for o in rows1)
    return dict(seed=seed,base_sources=len(base),waves=steps,initial_original=init_a,initial_packed=init_b,query_checks=query_checks,stale_rejected=stale,retire_original=ra,retire_packed=rb,source_tuple_bytes=tuple_bytes,source_packed_bytes=packed_bytes,exact_pin_weight=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);native=Native(a.assets,186101);cache=encode(native,rs,186101);panels=[]
    for seed in (200101,200111,200121):
        v=run(seed,rs,cache,native.initial);panels.append(v);print(seed,v['exact_pin_weight'],v['source_tuple_bytes']/v['source_packed_bytes'],[(w['append_original']/w['append_packed'],w['query_original']/w['query_packed']) for w in v['waves']],flush=True)
    a.out.write_text(json.dumps(dict(scope='actual source-current protected adaptive effect owner packed exact equivalence, stable pin and candidate proof, CPU timing, logical source memory only',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
