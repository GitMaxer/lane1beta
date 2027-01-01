import sys,json
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import legvander
from legendre_context import matrices,exponentials,batch_state
from affine_legendre_context import batch_steady,dc_decoder
from benchmark_physiology_context import parse
from benchmark_legendre_context import metrics
from benchmark_affine_context import names,pred

def run(meta,x):
    rows=[];order=4;w=8
    for perm in(False,True):
        y=x if not perm else x[np.random.default_rng(meta['seed']+9791).permutation(len(x))]
        idx=np.arange(w-1,len(y))
        if not len(idx):continue
        a,b=matrices(order,w);ae,be=exponentials(order,w)
        lm=batch_state(y,a,b);ls=batch_steady(y,a,b);es=batch_steady(y,ae,be)
        for lag in(4,6):
            t=y[idx-lag];pw=legvander(2*(lag+.5)/w-1,order-1).reshape(order)
            p={'zero_poly':pred(lm[idx],pw),'steady_poly':pred(ls[idx],pw),
               'steady_exp_dc':pred(es[idx],dc_decoder(ae,be,w,lag)),
               'prefix_mean':np.cumsum(y,axis=0)[idx]/(idx[:,None]+1)}
            chans={}
            for j,name in enumerate(names):
                truth=t[:,j:j+1];var=np.var(truth);energy=np.mean(truth**2)
                chans[name]=dict(near_constant=bool(var<1e-12*max(energy,1e-30)),metrics={k:metrics(truth,v[:,j:j+1])for k,v in p.items()})
            rows.append(dict(order=order,window=w,lag=lag,permuted=perm,channels=chans))
    return dict(meta=meta,observations=len(x),rows=rows)
if __name__=='__main__':
    dest=Path(sys.argv[1]);out=[run(m,x)for p in sys.argv[2:]for m,x in parse(Path(p))]
    dest.write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')
