import time,json,sys,itertools,statistics
from pathlib import Path
import numpy as np
from balanced_scalar_hdc import ScalarPairCode
from stateless_scalar_hdc import StatelessScalarCode,ScalarState

def run(seed,d,q):
    rng=np.random.default_rng(seed);levels=np.clip(np.cumsum(rng.integers(-3,4,512))+q//2,0,q).tolist()
    results={}
    for mode,c in [('stored',ScalarPairCode(d,q,seed)),('stateless',StatelessScalarCode(d,q,seed))]:
        cold=[];local=[];s=ScalarState(c,q//2)
        for i,k in enumerate(levels,1):
            t=time.perf_counter();v=s.advance(i,k,s.pin);local.append(time.perf_counter()-t)
            t=time.perf_counter();ref=c.packed(k);cold.append(time.perf_counter()-t);assert np.array_equal(v,ref)
        results[mode]=dict(transitions=len(levels),exact=True,encode_median_s=statistics.median(cold),increment_median_s=statistics.median(local),
                           persistent_bytes=c.logical_bytes if mode=='stored'else c.persistent_bytes)
    return dict(seed=seed,d=d,q=q,result=results)
def correlations(d,q,mode):
    for level in(0,q//4,q//2,q):
        rows=np.stack([(ScalarPairCode(d,q,seed)if mode=='stored'else StatelessScalarCode(d,q,seed)).encode(level)for seed in range(11900,11964)]).astype(np.int32)
        assert np.all(rows.sum(1)==0)
        i,j=np.triu_indices(len(rows),1);v=abs((rows@rows.T)[i,j]/d)
        yield dict(d=d,q=q,level=level,mode=mode,mean_abs=float(v.mean()),p95=float(np.quantile(v,.95)),max_abs=float(v.max()))
if __name__=='__main__':
    out=[run(s,d,q)for s,d,q in itertools.product((11901,11903,11907,11909),(64,516,4096),(64,256))]
    cr=[r for d in(64,516,4096)for m in('stored','stateless')for r in correlations(d,64,m)]
    Path(sys.argv[1]).write_text(json.dumps(dict(status='complete',rows=out,correlations=cr),indent=2)+'\n')
