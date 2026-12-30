"""Local cache vs exhaustive owner digests; no end-to-end speed claim."""
import time
import json
import numpy as np
from .residual_operator import Memory, learn_theta
from .benchmark import orthogonal, sample, pairs
from .test_cache import ExhaustiveReference


def evaluate(width=256,seed=814113):
    rng=np.random.default_rng(seed+width);u=np.linalg.qr(rng.normal(size=(width,8)))[0]
    m=orthogonal(rng,8);theta=learn_theta(width,8,pairs(rng,u,m,'a','b','basis',40))
    a,b=Memory(theta),ExhaustiveReference(theta)
    keys=[(f'c{i}',r) for i in range(4) for r in ('A','B')]
    for k in keys:
        for p in pairs(rng,u,m,*k,'fit-'+''.join(k),64):
            assert a.acquire(p)==b.acquire(p)
        v=pairs(rng,u,m,*k,'val-'+''.join(k),24)
        assert a.certify(*k,v).passed and b.certify(*k,v).passed
    panel=[(sample(rng,u),keys[i%len(keys)]) for i in range(512)]
    for q,k in panel:
        x,y=a.read(q,*k),b.read(q,*k)
        assert (x.status,x.memory_pin,x.support)==(y.status,y.memory_pin,y.support)
        assert np.array_equal(x.vector,y.vector)
    times={'cached':[],'exhaustive':[]}
    for i in range(3):
        models=(('cached',a),('exhaustive',b)) if i%2==0 else (('exhaustive',b),('cached',a))
        for name,model in models:
            t=time.perf_counter()
            for q,k in panel:model.read(q,*k)
            times[name].append(time.perf_counter()-t)
    return {'width':width,'seed':seed,'active_rows':512,'queries_per_round':512,
            'exact_reads':512,'times':times,
            'median_ratio':float(np.median(times['exhaustive'])/np.median(times['cached']))}


if __name__=='__main__':
    print(json.dumps({'scope':'one local detached cache/digest benchmark',
        'rows':[evaluate(w) for w in (256,512)]},indent=2))
