"""M207 actual acquired effect waves through source-current owner.
Adaptive prefix-stable field, protected all prior observed outputs,
strict exact cue contradiction/refusal, independent replay after source
retirement. Replayed later source predictions may legitimately change.
"""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows,encode
from .benchmark_kit_signed_operators import effect,features
from .benchmark_scope_operator import Native
from .protected_effect_growth import observe,ProtectedEffectGrowth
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
    memory=ProtectedEffectGrowth(base,ep,**kw);history=list(base);p=memory.pin();checks=[];stale=0
    def numerical(m,rows):
        d=m.diagnostics();W=d['weight'];widths=d['widths'];start=0;z=[]
        X=np.concatenate([np.asarray(o.raw_keys) for o in rows])
        for width in widths:
            a=X[:,start:start+width];z.append(a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12));start+=width
        return np.concatenate(z,axis=1)@W
    for wave in waves:
        before=numerical(memory,history)
        probes=[(o.raw_keys[0],memory.query(o.raw_keys[0],expected=p,expected_encoder=ep)) for o in history[::max(1,len(history)//6)]]
        t=time.perf_counter();p2=memory.append(wave,expected=p);elapsed=time.perf_counter()-t
        after=numerical(memory,history);err=float(np.max(abs(before-after)));assert err<1e-8
        for key,r in probes:
            if r is not None:assert memory.resolve(r,key,expected=p2,expected_encoder=ep,expected_receipt=r.digest()) is None;stale+=1
        qual=refused=0
        for o in wave:
            r=memory.query(o.raw_keys[0],expected=p2,expected_encoder=ep)
            if r is None:refused+=1;continue
            pr=memory.resolve(r,o.raw_keys[0],expected=p2,expected_encoder=ep,expected_receipt=r.digest())
            assert pr is not None and not pr.execution_permitted and pr.vector==r.field;qual+=1
        checks.append(dict(trace=memory.diagnostics()['trace'][-1],actual_old_delta=err,qual=qual,refused=refused,append_seconds=elapsed))
        history+=list(wave);p=p2
    # Source removal of an earlier actual new observation; explicit
    # downstream replay vs a separately initialized owner with same log.
    victim=waves[0][0];before_base=numerical(memory,base);before_later=numerical(memory,[o for w in waves[1:] for o in w])
    r0=memory.query(victim.raw_keys[0],expected=p,expected_encoder=ep)
    t=time.perf_counter();p2=memory.retire(victim.source,victim.source_pin,expected=p);retire_time=time.perf_counter()-t
    if r0 is not None:assert memory.resolve(r0,victim.raw_keys[0],expected=p2,expected_encoder=ep,expected_receipt=r0.digest()) is None;stale+=1
    surviving=[tuple(o for o in w if o.source!=victim.source) for w in waves];surviving=[w for w in surviving if w]
    ref=ProtectedEffectGrowth(base,ep,**kw)
    for w in surviving:ref.append(w,expected=ref.pin())
    d1=memory.diagnostics();d2=ref.diagnostics();assert d1['widths']==d2['widths'] and np.array_equal(d1['weight'],d2['weight'])
    after_base=numerical(memory,base);after_later=numerical(memory,[o for w in waves[1:] for o in w])
    base_err=float(np.max(abs(before_base-after_base)));assert base_err<1e-8
    later_change=int(np.sum(np.max(abs(before_later-after_later),axis=1)>1e-10))
    return dict(seed=seed,base_sources=len(base),waves=checks,stale_rejected=stale,retirement=dict(actual_source_withdrawn=True,exact_independent_replay=True,base_protected=len(before_base),base_delta=base_err,dependent_later=len(before_later),dependent_later_changed=later_change,width_after=d1['widths'],replay_seconds=retire_time))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);native=Native(a.assets,186101);cache=encode(native,rs,186101);panels=[]
    for seed in (200101,200111,200121):
        v=run(seed,rs,cache,native.initial);panels.append(v);print(seed,v['retirement'],[w['trace']['widths'] for w in v['waves']],flush=True)
    a.out.write_text(json.dumps(dict(scope='actual source-current protected adaptive effect owner; whole old response span exact, new lexical acquisition strict evidence, dependent retirement replay, no execution permission',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
