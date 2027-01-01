import hashlib,json,sys
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import legvander
from legendre_context import matrices,exponentials,impulse_decoder,batch_state
from audit_feature_blocks import raw_feature
from benchmark_legendre_context import metrics

def parse(path):
    raw=path.read_bytes();doc=json.loads(raw);assert doc['status']=='complete'
    for mode,a in doc['arms'].items():
        ys=[];skipped=0
        for l in a['lessons']:
            for c in l['credit']:
                z=c.get('local');n=c.get('native')
                if z is None or not c.get('native_updated'):continue
                if n is None or any(k not in n for k in ('mesh_recurrent_nmda_gain_mean','mesh_da_phasic_sum','mesh_da_phasic_ticks','temporal_rate_profile_norm','feature_norm','mesh_winner_count')) or not n['mesh_da_phasic_ticks']:
                    skipped+=1;continue
                f=raw_feature(z)
                ys.append([n['mesh_recurrent_nmda_gain_mean'],n['mesh_da_phasic_sum']/n['mesh_da_phasic_ticks'],n['temporal_rate_profile_norm'],n['feature_norm'],n['mesh_winner_count'],
                           *[float(np.linalg.norm(f[b:e]))for b,e in ((0,64),(64,128),(128,384),(384,512))]])
        yield dict(seed=doc['seed'],arm=mode,sha=hashlib.sha256(raw).hexdigest(),source=path.name,skipped=skipped),np.array(ys,dtype=np.float64)

def dec(m,a,b,w,lag,mode):
    v=legvander(2*(lag+.5)/w-1,len(b)-1).reshape(len(b))if mode=='poly'else impulse_decoder(a,b,w,lag)
    return np.einsum('tij,i->tj',m,v)

def run(meta,x):
    rows=[];names=['nmda_mean','da_per_reported_tick','temporal_rate_norm','feature_norm','mesh_winners','afferent_norm','history_norm','transition_norm','population_norm']
    for order in (8,16):
        for perm in (False,True):
            y=x if not perm else x[np.random.default_rng(meta['seed']+9711).permutation(len(x))]
            w=32;r=order//2
            idx=np.arange(w-1,len(y))
            if not len(idx):continue
            a,b=matrices(order,w);ae,be=exponentials(order,w)
            l=batch_state(y,a,b);e=batch_state(y,ae,be)
            old=y[:-r];ha,hb=matrices(order-r,w-r);hea,heb=exponentials(order-r,w-r)
            hl=batch_state(old,ha,hb);he=batch_state(old,hea,heb)
            for lag in (1,4,8,16,24):
                target=y[idx-lag]
                p={'legendre_polynomial':dec(l[idx],a,b,w,lag,'poly'),'legendre_impulse':dec(l[idx],a,b,w,lag,'impulse'),
                   'exponential_impulse':dec(e[idx],ae,be,w,lag,'impulse'),'prefix_mean':np.cumsum(y,axis=0)[idx]/(idx[:,None]+1),'persist':y[idx]}
                if lag<r:p.update(hybrid_legendre=target,hybrid_exponential=target)
                else:p.update(hybrid_legendre=dec(hl[idx-r],ha,hb,w-r,lag-r,'poly'),hybrid_exponential=dec(he[idx-r],hea,heb,w-r,lag-r,'impulse'))
                results={}
                for j,name in enumerate(names):
                    t=target[:,j:j+1]
                    if np.ptp(t)<1e-10:results[name]=dict(status='constant',n=len(t));continue
                    results[name]=dict(status='nonconstant',metrics={k:metrics(t,v[:,j:j+1])for k,v in p.items()})
                rows.append(dict(order=order,ring=r,window=w,permuted=perm,lag=lag,channels=results))
    return dict(meta=meta,observations=len(x),rows=rows)
if __name__=='__main__':
    dest=Path(sys.argv[1]);out=[run(m,x)for p in sys.argv[2:]for m,x in parse(Path(p))]
    dest.write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')
