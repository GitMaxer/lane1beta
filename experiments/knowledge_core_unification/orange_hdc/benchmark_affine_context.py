import json,sys
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import legvander
from legendre_context import matrices,exponentials,impulse_decoder,batch_state
from affine_legendre_context import batch_steady,dc_decoder
from benchmark_physiology_context import parse
from benchmark_legendre_context import metrics

names=['nmda_mean','da_per_reported_tick','temporal_rate_norm','feature_norm','mesh_winners','afferent_norm','history_norm','transition_norm','population_norm']
def pred(m,w):return np.einsum('tij,i->tj',m,w)
def run(meta,x):
    rows=[]
    for order in (8,16):
        for perm in (False,True):
            y=x if not perm else x[np.random.default_rng(meta['seed']+9711).permutation(len(x))]
            w=32;idx=np.arange(w-1,len(y))
            if not len(idx):continue
            a,b=matrices(order,w);ae,be=exponentials(order,w);aa,ab=matrices(order-1,w)
            lm=batch_state(y,a,b);ls=batch_steady(y,a,b);es=batch_steady(y,ae,be)
            anchor=y[0].copy();la=batch_state(y-anchor,aa,ab)
            for lag in (1,4,8,16,24):
                t=y[idx-lag];pw=legvander(2*(lag+.5)/w-1,order-1).reshape(order);aw=legvander(2*(lag+.5)/w-1,order-2).reshape(order-1)
                p={'zero_poly':pred(lm[idx],pw),'zero_impulse':pred(lm[idx],impulse_decoder(a,b,w,lag)),
                   'steady_poly':pred(ls[idx],pw),'steady_dc':pred(ls[idx],dc_decoder(a,b,w,lag)),
                   'anchor_poly':pred(la[idx],aw)+anchor,'steady_exp_dc':pred(es[idx],dc_decoder(ae,be,w,lag)),
                   'prefix_mean':np.cumsum(y,axis=0)[idx]/(idx[:,None]+1),'persist':y[idx]}
                chans={}
                for j,name in enumerate(names):
                    truth=t[:,j:j+1];var=np.var(truth);energy=np.mean(truth**2)
                    chans[name]=dict(near_constant=bool(var<1e-12*max(energy,1e-30)),metrics={k:metrics(truth,v[:,j:j+1])for k,v in p.items()})
                rows.append(dict(order=order,permuted=perm,lag=lag,channels=chans))
    return dict(meta=meta,observations=len(x),rows=rows)
if __name__=='__main__':
    dest=Path(sys.argv[1]);out=[run(m,x)for p in sys.argv[2:]for m,x in parse(Path(p))]
    dest.write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')
