"""M159 prepared exact cue/source receipts, canonical parity with lifecycle.
Owner-private bounded caches for actual word cue and compositional
hypothesis, revalidate current physical pair each read. Repeated CPU
access only, no claim of end-to-end physical acceleration.
"""
import argparse,json
from pathlib import Path
from dataclasses import replace
from time import perf_counter
import numpy as np
from .benchmark_compositional_context_authority import prepare_corpus,physical,policy
from .compositional_context_authority import ContextComposer
from .benchmark_wisdm_physical_views import read_cache
from .benchmark_scope_operator import ASSETS
from .benchmark_corpus_hdc_geometry import WIKI_SHA,WIKI_URL
from .wisdm_sensor_geometry import WISDM_SHA

def run(assets):
    bank,comp,old,new,cues,native64=prepare_corpus(assets);p=bank.pin()
    # Actual distinct native word cues, no semantic identifier used.
    words=[];seen=set()
    for z in cues.values():
        for q in z:
            key=np.ascontiguousarray(q).tobytes()
            if key not in seen:seen.add(key);words.append(q)
    def word_audit(p):
        reference=[(bank.admit(w,expected_pin=p),w) for w in words]
        def batch(prepared):
            f=bank.admit_prepared if prepared else bank.admit;g=bank.resolve_prefix_prepared if prepared else bank.resolve_prefix
            result=[]
            for w in words:
                r=f(w,expected_pin=p);result.append((r,g(r,w,256,expected_pin=p) if r is not None else None))
            return result
        times=[[],[]];ref=None
        for _ in range(5):
            for i,prepared in enumerate((False,True)):
                t=perf_counter();out=batch(prepared);times[i].append(perf_counter()-t)
                if i==0:ref=out
                else:
                    for (r,x),(s,y) in zip(ref,out):
                        assert r==s and ((x is None and y is None) or (x is not None and y is not None and np.array_equal(x,y)))
        ret=ref;return dict(total=len(words),qualified=sum(r is not None for r,z in ret),exact=len(words),canonical_seconds=float(np.median(times[0])),prepared_seconds=float(np.median(times[1])),speedup=float(np.median(times[0])/np.median(times[1]))),reference
    w0,old_words=word_audit(p)
    # Cold phrase composer copies on same source owner (word cache already
    # warmed) compare exact proof + numerical field, not cache identity.
    t=perf_counter();canonical=ContextComposer(bank,comp._weights,prepared=False);c0={k:canonical.compose(v,expected_pin=p) for k,v in cues.items()};ct=perf_counter()-t
    t=perf_counter();prepared=ContextComposer(bank,comp._weights,prepared=True);c1={k:prepared.compose(v,expected_pin=p) for k,v in cues.items()};pt=perf_counter()-t
    for k in c0:
        a,b=c0[k],c1[k]
        if a is None or b is None:assert a is None and b is None
        else:assert a[0]==b[0] and np.array_equal(a[1],b[1])
    cache,users=read_cache(assets/'wisdm'/'views.npz');data=[];panels=[]
    for seed in (128101,128111,128121):
        au,da,cal,held,obs,teacher=physical(seed,cache,users,prepared,cues,native64);pol=policy(au,cues);data.append((seed,au,da,held,obs,pol))
    def cases(au,da,held,pol):
        pin0=au.pin();ret=[]
        for row in held:
            r=da.admit(row['x'],row['y'],expected_pin=da.pin());q=au.query(row['word_cues'],expected_pin=pin0,**pol) if pol is not None else None
            if r is not None and q is not None:ret.append((row,q,r))
        return ret
    def qualify_audit(au,cs):
        times=[[],[]];pin0=au.pin();exact=neg=0
        for _ in range(5):
            vals=[]
            for i,f in enumerate((au.qualify,au.qualify_prepared)):
                t=perf_counter();z=[f(q,row['word_cues'],r,row['x'],row['y'],expected_pin=pin0) for row,q,r in cs];times[i].append(perf_counter()-t);vals.append(z)
            assert vals[0]==vals[1]
        for row,q,r in cs[:32]:
            a=np.asarray(row['word_cues']).copy();a[0,0]+=.01
            assert au.qualify_prepared(q,a,r,row['x'],row['y'],expected_pin=pin0) is None
            x=row['x'].copy();x[0]+=.01
            assert au.qualify_prepared(q,row['word_cues'],r,x,row['y'],expected_pin=pin0) is None
            assert au.qualify_prepared(replace(q,support=q.support/2),row['word_cues'],r,row['x'],row['y'],expected_pin=pin0) is None;neg+=3
        return dict(total=len(cs),qualified=sum(x is not None for x in vals[0]),exact=len(cs),altered_refused=neg,canonical_seconds=float(np.median(times[0])),prepared_seconds=float(np.median(times[1])),speedup=float(np.median(times[0])/np.median(times[1])) if cs else None)
    all_before={}
    for seed,au,da,held,obs,pol in data:
        cs=cases(au,da,held,pol);all_before[seed]=(cs,qualify_audit(au,cs));print(seed,'before',all_before[seed][1],flush=True)
    bank.replace(old.source,new,expected_pin=p,expected_old=old.pin);p1=bank.pin()
    assert all(bank.resolve_prefix_prepared(r,w,256,expected_pin=p1) is None for r,w in old_words if r is not None)
    w1,_=word_audit(p1)
    for seed,au,da,held,obs,pol in data:
        cs,prior=all_before[seed]
        for row,q,r in cs:assert au.qualify_prepared(q,row['word_cues'],r,row['x'],row['y'],expected_pin=q.pin) is None
        au.refresh(expected_pin=au.pin());fresh=cases(au,da,held,pol);a1=qualify_audit(au,fresh)
        da.revoke(obs[0][0],expected_pin=da.pin())
        for row,q,r in fresh:assert au.qualify_prepared(q,row['word_cues'],r,row['x'],row['y'],expected_pin=q.pin) is None
        au.refresh(expected_pin=au.pin());last=cases(au,da,held,pol);a2=qualify_audit(au,last)
        panels.append(dict(seed=seed,before=prior,after_corpus=a1,after_physical=a2,stale_corpus=len(cs),stale_physical=len(fresh)))
        print(seed,'after',panels[-1],flush=True)
    return dict(scope='prepared process-local exact cue/candidate cache, independent current pair verification, bounded CPU repeat comparisons',sources=[WIKI_URL,'https://doi.org/10.24432/C5HK59'],wiki_sha=WIKI_SHA,wisdm_sha=WISDM_SHA,assets=ASSETS,word_before=w0,word_after=w1,phrase_cold=dict(exact=len(c0),canonical_seconds=ct,prepared_seconds=pt,speedup=ct/pt),panels=panels,complete=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();z=run(a.assets);a.out.write_text(json.dumps(z,indent=2,sort_keys=True)+'\n')
