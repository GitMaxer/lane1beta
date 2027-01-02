"""G29 exact lazy contextual product versus eager separate HKB factors."""
import json
from time import perf_counter
from statistics import median
import numpy as np
from .test_context_product_atlas import product_world
from .context_product_atlas import rank_context_product,FactorContribution,ProductCandidate
from .atlas_query import rank_atlas_batch

def run():
    rows=[]
    for seed in (5297,5303,5333,5351,5377,5393):
        b,f,h,q=product_world(seed,nh=24);before=b.dumps()
        for policy,shares in (('one_hot',np.tile([1.,0.],(len(q),1))),('alternating',np.eye(2)[np.arange(len(q))%2]),('mixed',np.tile([.3,.7],(len(q),1)))):
            start=perf_counter();r=rank_context_product(b,f,h,q,shares);lazy_ms=1000*(perf_counter()-start)
            start=perf_counter();eager=[rank_atlas_batch(b,x.atlas,x.transform,h,q)for x in f]
            eager_rows=[];cells=0
            for j in range(len(q)):
                tables=[{x.anchor:x for x in z.results[j].candidates}for z in eager];truth=[]
                for k in h:
                    values=tuple(FactorContribution(v.name,v.transform.digest,float(shares[j,i]),v.scale,tables[i][k].squared_distance,tables[i][k].coordinate,tables[i][k].pins,tables[i][k].roles)for i,v in enumerate(f)if shares[j,i]>0)
                    ds=float(sum(v.share*v.raw_squared_distance/(v.scale*v.scale)for v in values))
                    truth.append(ProductCandidate(tables[int(np.argmax(shares[j]))][k].identity,k,ds,values));cells+=len(values)
                eager_rows.append(tuple(sorted(truth,key=lambda x:(x.squared_distance,x.anchor))))
            eager_ms=1000*(perf_counter()-start)
            exact=0
            for row,truth in zip(r.results,eager_rows,strict=True):
                assert row.status=='candidate_only' and row.candidates==truth
                exact+=len(truth)
            rows.append(dict(seed=seed,policy=policy,exact_rows=exact,exact_factor_rows=cells,eager_factor_rows=len(q)*len(h)*len(f),lazy_calls=r.hkb_calls,eager_calls=sum(x.hkb_calls for x in eager),lazy_ms=lazy_ms,eager_ms=eager_ms))
            assert b.dumps()==before
    summary={}
    for policy in ('one_hot','alternating','mixed'):
        rr=[r for r in rows if r['policy']==policy];summary[policy]=dict(exact_rows=sum(r['exact_rows']for r in rr),exact_factor_rows=sum(r['exact_factor_rows']for r in rr),eager_factor_rows=sum(r['eager_factor_rows']for r in rr),lazy_calls=sum(r['lazy_calls']for r in rr),eager_calls=sum(r['eager_calls']for r in rr),median_speed=median(r['eager_ms']/r['lazy_ms']for r in rr))
    return dict(caveat='Actual HKB controlled fixture two chart dimensions. Context product equivalent scaled concatenated Euclidean distance, no quality advantage claimed. Source current, positive-share factors required, zero-share factors never read. Cost comparison eager builds identical typed product candidates, no persistent source cache.',summary=summary,rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
