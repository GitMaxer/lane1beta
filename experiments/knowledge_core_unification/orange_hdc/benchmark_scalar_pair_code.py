import json,sys,time,itertools
from pathlib import Path
import numpy as np
from balanced_scalar_hdc import ScalarPairCode,random_endpoints

def score(x,q):
    d=x.shape[1];y=x.astype(np.int32);g=(y@y.T)/d
    i,j=np.triu_indices(len(y),1);ideal=1-abs(i-j)/q;delta=g[i,j]-ideal
    return dict(pairs=len(i),rmse=float(np.sqrt(np.mean(delta**2))),max_error=float(np.max(abs(delta))),duplicates=int(np.count_nonzero(g[i,j]==1)),balance_max=int(np.max(abs(y.sum(1)))))
if __name__=='__main__':
    out=[]
    for seed,d,q in itertools.product((11701,11703,11707,11709),(64,256,516,4096),(16,64,256)):
        t=ScalarPairCode(d,q,seed);x=np.stack([t.encode(k)for k in range(q+1)])
        a=score(x,q);b=score(random_endpoints(d,q,seed),q)
        assert a['max_error']<4/d+1e-12 and a['balance_max']==0
        out.append(dict(seed=seed,d=d,q=q,pair=a,random=b,compact_bytes=t.logical_bytes,parameter_bytes=t.generating_parameters_bytes,full_packed_book_bytes=(q+1)*((d+7)//8)))
    Path(sys.argv[1]).write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')
