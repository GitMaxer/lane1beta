"""G32 exact context product with caller-bounded per-query candidate scopes."""
import json
from time import perf_counter
from statistics import median
import numpy as np
from .test_context_product_atlas import product_world
from .context_product_atlas import rank_context_product

def run():
    rows=[]
    for seed in (5779,5783,5791,5801,5821,5839):
        b,f,h,q=product_world(seed,nh=48)
        sets=tuple(tuple(np.random.default_rng(seed+i).choice(h,12,replace=False).tolist())for i in range(len(q)));union=tuple(dict.fromkeys(k for p in sets for k in p))
        s=np.array([[1.,0.],[0.,1.],[.3,.7],[1.,0.],[0.,1.],[.7,.3]])
        before=b.dumps();start=perf_counter();r=rank_context_product(b,f,union,q,s,candidate_sets=sets);batch_ms=1000*(perf_counter()-start)
        start=perf_counter();serial=[rank_context_product(b,f,p,q[i:i+1],s[i:i+1])for i,p in enumerate(sets)];serial_ms=1000*(perf_counter()-start)
        assert all(x==y.results[0]for x,y in zip(r.results,serial,strict=True))
        start=perf_counter();eager=rank_context_product(b,f,union,q,s);eager_ms=1000*(perf_counter()-start)
        for out,whole,allowed in zip(r.results,eager.results,sets,strict=True):
            assert out.candidates==tuple(x for x in whole.candidates if x.anchor in set(allowed))
        rows.append(dict(seed=seed,queries=len(q),union=len(union),exact_rows=sum(len(v.candidates)for v in r.results),batch_calls=r.hkb_calls,serial_calls=sum(x.hkb_calls for x in serial),eager_calls=eager.hkb_calls,batch_ms=batch_ms,serial_ms=serial_ms,eager_ms=eager_ms,scoped_factor_rows=sum(len(x.factors)for z in r.results for x in z.candidates),eager_factor_rows=sum(len(x.factors)for z in eager.results for x in z.candidates)))
        assert b.dumps()==before
    return dict(caveat='Actual HKB controlled fixture, explicit caller per-query scope, exact rank/lineage parity and no scope widening. Shared full factor-map qualification retained; no persistent source cache.',summary=dict(panels=len(rows),exact_rows=sum(r['exact_rows']for r in rows),batch_calls=sum(r['batch_calls']for r in rows),serial_calls=sum(r['serial_calls']for r in rows),eager_calls=sum(r['eager_calls']for r in rows),scoped_factor_rows=sum(r['scoped_factor_rows']for r in rows),eager_factor_rows=sum(r['eager_factor_rows']for r in rows),median_serial_speed=median(r['serial_ms']/r['batch_ms']for r in rows),median_eager_speed=median(r['eager_ms']/r['batch_ms']for r in rows)),rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
