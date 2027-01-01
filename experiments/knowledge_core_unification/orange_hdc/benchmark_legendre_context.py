import hashlib,json,sys,time,itertools
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from numpy.polynomial.legendre import legvander
from legendre_context import matrices,impulse_decoder,exponentials,batch_state
from audit_feature_blocks import raw_feature

def streams(paths):
    for seed in (9611,9613):
        rng=np.random.default_rng(seed);white=rng.standard_normal((2048,8))
        yield dict(kind='white',seed=seed),white
        smooth=gaussian_filter1d(white,12,axis=0)
        yield dict(kind='smooth',seed=seed),smooth/smooth.std(axis=0)
        step=np.repeat(rng.standard_normal((128,8)),16,axis=0)
        yield dict(kind='step',seed=seed),step
    proj=np.linalg.qr(np.random.default_rng(9631).standard_normal((516,8)))[0]
    for path in paths:
        raw=path.read_bytes();doc=json.loads(raw);assert doc['status']=='complete'
        for arm,a in doc['arms'].items():
            f=[raw_feature(c['local']) for l in a['lessons'] for c in l['credit']
               if c.get('local')is not None and c.get('native_updated')]
            yield dict(kind='actual_recorded_ordinal',seed=doc['seed'],arm=arm,source=path.name,sha=hashlib.sha256(raw).hexdigest()),np.stack(f)@proj

def metrics(y,p):
    delta=p-y
    mse=float(np.mean(delta**2));energy=float(np.mean(y**2));var=float(np.mean((y-y.mean(axis=0))**2))
    return dict(n=len(y),mse=mse,nrmse=np.sqrt(mse/max(energy,1e-30)),centered_nrmse=np.sqrt(mse/max(var,1e-30)),target_variance=var)

def run(meta,x):
    rows=[]
    for order,window in itertools.product((8,16,32),(32,64,128)):
        if len(x)<=window or order>window:continue
        a,b=matrices(order,window);ae,be=exponentials(order,window)
        t=time.perf_counter();m=batch_state(x,a,b);lm_s=time.perf_counter()-t
        t=time.perf_counter();e=batch_state(x,ae,be);exp_s=time.perf_counter()-t
        start=window-1;idx=np.arange(start,len(x));rs=[]
        for lag in (1,4,8,16,32,64,96):
            if lag>=window:continue
            y=x[idx-lag]
            # Exact smaller ring has no answer beyond its retained window.
            pred={'legendre_polynomial':np.einsum('tij,i->tj',m[idx],legvander(2*(lag+.5)/window-1,order-1).reshape(order)),
                  'legendre_impulse':np.einsum('tij,i->tj',m[idx],impulse_decoder(a,b,window,lag)),
                  'exponential_impulse':np.einsum('tij,i->tj',e[idx],impulse_decoder(ae,be,window,lag)),
                  'persistence':x[idx],
                  'causal_prefix_mean':np.cumsum(x,axis=0)[idx]/(idx[:,None]+1),
                  'exact_full_ring':y}
            if lag<order:pred['small_exact_ring']=y
            vals={k:metrics(y,p)for k,p in pred.items()}
            if lag>=order:vals['small_exact_ring']=dict(n=0,unavailable=len(y))
            rs.append(dict(lag=lag,metrics=vals))
        rows.append(dict(order=order,window=window,rows=rs,state_bytes=order*x.shape[1]*8,full_ring_bytes=window*x.shape[1]*8,
                         legendre_matrix_bytes=a.nbytes+b.nbytes,exponential_diag_bytes=2*order*8,legendre_recurrence_s=lm_s,exponential_dense_oracle_s=exp_s))
    return dict(meta=meta,observations=len(x),rows=rows)
if __name__=='__main__':
    dest=Path(sys.argv[1]);out=[run(m,x)for m,x in streams([Path(p)for p in sys.argv[2:]])]
    dest.write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')
