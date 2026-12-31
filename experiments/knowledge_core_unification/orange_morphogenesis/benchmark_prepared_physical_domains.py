"""M132 exact prepared source domain authority, real WISDM pairs."""
import argparse,json,time
from pathlib import Path
from hashlib import sha256
import numpy as np
from .wisdm_sensor_geometry import PHRASES,WISDM_SHA
from .benchmark_wisdm_physical_views import read_cache
from .paired_physical_embedding import fit_embedding,choose_clusters,mismatch
from .physical_domain_inventory import build_geometry,empty,add,revoke,admit,resolve
from .prepared_physical_domains import DomainAuthority

def run(seed,cache,users):
    rng=np.random.default_rng(seed);u=list(map(int,rng.permutation(users)));parts={'fit':u[:16],'cal':u[16:26],'support':u[26:34],'held':u[34:]}
    def pack(part):
        rows=[(p,a) for p in parts[part] for a in PHRASES];rng.shuffle(rows);x,y=(np.stack([cache[p,a]['signature'][w] for p,a in rows]) for w in (0,1))
        return x,y,[sha256(f'{WISDM_SHA}:{p}:{a}:paired-window'.encode()).hexdigest() for p,a in rows],[str(p) for p,a in rows]
    x,y,fs,fg=pack('fit');a,b,cs,cg=pack('cal');s,t,ss,sg=pack('support');h,j,hs,hg=pack('held')
    model=fit_embedding(x,y,fg,'pair',seed=seed);_,d,k,c,_,_=choose_clusters(model,x,y,a,b,cg,seed)
    geom=build_geometry(WISDM_SHA,fs,fg,model,d,c,zip(cs,cg,a,b));gp=geom.digest();o=empty(geom,gp)
    for source,participant,x0,y0 in zip(ss,sg,s,t):
        out=add(geom,o,source,participant,x0,y0,expected_geometry=gp,expected_owner=o.digest())
        if out is not None:o=out
    op=o.digest();kw=dict(expected_geometry=gp,expected_owner=op);auth=DomainAuthority(geom,o,**kw);pin=auth.pin();slow=[];fast=[];slow_r=[];fast_r=[];receipts=[];pairs=list(zip(h,j));p=mismatch(hg,seed+20);pairs+=list(zip(h,j[p]))
    for i,(a,b) in enumerate(pairs):
        for mode in ((False,True) if i%2 else (True,False)):
            now=time.perf_counter()
            if mode:q=auth.admit(a,b,expected_pin=pin);fast.append(time.perf_counter()-now)
            else:r=admit(geom,o,a,b,**kw);slow.append(time.perf_counter()-now)
        assert q==r
        if q is not None:
            receipts.append((a,b,q));rp=q.digest()
            for mode in ((False,True) if i%2 else (True,False)):
                now=time.perf_counter()
                if mode:qv=auth.resolve(q,a,b,expected_pin=pin,expected_receipt=rp);fast_r.append(time.perf_counter()-now)
                else:rv=resolve(geom,o,q,a,b,**kw,expected_receipt=rp);slow_r.append(time.perf_counter()-now)
            assert qv==rv==q.field
    source=o.observations[0].source;rev=revoke(geom,o,source,**kw);p1=auth.revoke(source,expected_pin=pin);assert p1.inventory==rev.digest()
    nk=dict(expected_geometry=gp,expected_owner=rev.digest());stale=0;current=0
    for a,b,q in receipts:
        stale+=int(auth.resolve(q,a,b,expected_pin=pin,expected_receipt=q.digest()) is None)
        assert admit(geom,rev,a,b,**nk)==auth.admit(a,b,expected_pin=p1);current+=1
    return dict(seed=seed,dim=d,k=k,queries=len(pairs),accepted=len(receipts),exact=len(pairs),resolve_exact=len(receipts),stale_rejected=stale,current_exact=current,admit_median_full_s=float(np.median(slow)),admit_median_prepared_s=float(np.median(fast)),admit_speedup=float(np.median(slow)/np.median(fast)),resolve_speedup=float(np.median(slow_r)/np.median(fast_r)) if fast_r else None)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();cache,users=read_cache(a.assets/'wisdm'/'views.npz');out=[]
    for seed in (128101,128111,128121):
        z=run(seed,cache,users);out.append(z);print(z,flush=True)
        a.out.write_text(json.dumps(dict(scope='exact prepared physical domain receipt authority and revocation, actual WISDM source-pair queries',source='https://doi.org/10.24432/C5HK59',archive_sha=WISDM_SHA,panels=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
