import json,sys,time,statistics
from pathlib import Path
import numpy as np
from rs_histogram import RSHistogram,Q

def direct_encode(items):
    data=np.array([(k&65535,k>>16,v)for k,v in sorted(items.items())],dtype=np.uint16).ravel()
    rep=4096//len(data)
    z=np.zeros(4096,np.uint16);z[:rep*len(data)]=np.tile(data,rep)
    return z,rep

def decode(z,u,count,rep):
    # Median per field of repeated whole roster; exact for a strict majority.
    r=z[:rep*u*3].reshape(rep,u*3);mid=(rep-1)//2
    v=np.partition(r,mid,axis=0)[mid].reshape(u,3)
    ids=v[:,0].astype(np.int64)|(v[:,1].astype(np.int64)<<16)
    counts=v[:,2].astype(np.int64)
    if np.any(ids>=50257) or len(set(ids))!=u or np.any(counts<=0) or int(counts.sum())!=count:return None
    return dict(zip(map(int,ids),map(int,counts)))

def run(r,book):
    seed,u,s,rep=[r[k]for k in('seed','u','s','rep')];g=np.random.default_rng(np.random.SeedSequence([seed,u,s,rep]))
    ids=g.choice(book.vocab,u,replace=False);items={int(i):int(g.integers(1,5))for i in ids};total=sum(items.values())
    err=g.choice(Q,s,replace=False)
    for row in err:g.multinomial(total,np.full(Q,1/Q))
    avail=np.setdiff1d(np.arange(Q),err);erasures=g.choice(avail,r['erased'],replace=False)
    t=time.perf_counter();z,nrep=direct_encode(items);write=time.perf_counter()-t
    dirty=z.copy().reshape(Q,Q);rng=np.random.default_rng(np.random.SeedSequence([seed,u,s,rep,97]))
    for row in err:dirty[row]=rng.integers(0,65536,Q,dtype=np.uint16)
    for row in erasures:dirty[row,0]^=1
    t=time.perf_counter();v=decode(dirty.ravel(),u,total,nrep);read=time.perf_counter()-t
    t=time.perf_counter();bare=dict(items);bare_s=time.perf_counter()-t
    assert decode(z,u,total,nrep)==bare
    return dict(seed=seed,u=u,s=s,rep=rep,rs_exact=r.get('exact',False),rs_admitted=r['admitted'],direct_exact=v==items,direct_refused=v is None,direct_wrong=v is not None and v!=items,
                repetitions=nrep,corrupt_cells=s*Q+len(erasures),direct_write_s=write,direct_read_s=read,bare_dict_copy_s=bare_s)
if __name__=='__main__':
    a=json.load(open(sys.argv[1]));assert a['status']=='complete';b=RSHistogram()
    out=[run(r,b)for r in a['rows']]
    Path(sys.argv[2]).write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')
