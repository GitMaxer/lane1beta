"""Generated identity-only geometry benchmark, no new physical ticks."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .allocate import Allocator,words
def measure(seed):
    rng=np.random.default_rng(seed);keys=[('generated-role',seed,int(x),'agent','patient') for x in rng.permutation(1024)]
    sizes=(64,256,1024);out={n:{} for n in sizes}
    for mode in ('static','first','occupancy','minimax'):
        a=Allocator(mode);masks=[];elapsed=0.
        for i,k in enumerate(keys,1):
            t=time.perf_counter();x=a.admit(k);elapsed+=time.perf_counter()-t;masks.append(x);assert x.shape==(2,128) and np.all(x.sum(axis=1)==8)
            if i not in sizes:continue
            R=np.asarray([words(x) for x in masks],dtype='<u8');ov=np.bitwise_count(R[:,None,:]&R[None,:,:]).sum(axis=2);v=ov[np.triu_indices(len(R),1)]
            for j in (0,i//2,i-1):np.testing.assert_array_equal(a.admit(keys[j]),masks[j])
            use=np.stack(masks).sum(axis=0)
            out[i][mode]=dict(max_overlap=int(v.max()),mean_overlap=float(v.mean()),p99_overlap=float(np.quantile(v,.99)),max_centered_cosine=float((int(v.max())-1)/15),occupancy_std=float(use.std()),occupancy_max=int(use.max()),exact_collisions=int((v==16).sum()),seconds=elapsed)
        a.revoke(keys[0])
        try:a.admit(keys[0])
        except ValueError:pass
        else:raise AssertionError('tombstone reuse')
    return dict(seed=seed,new_physical_ticks=0,sizes=out)
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[measure(seed) for seed in (34201,34203,34207)]
    for v in res:print(v['seed'],[(n,[(k,m['max_overlap'],round(m['seconds'],3)) for k,m in x.items()]) for n,x in v['sizes'].items()],flush=True)
    gates={}
    for n in (64,256,1024):
        rows=[v['sizes'][n] for v in res];gates[n]=all(x['minimax']['max_overlap']<=min(x['static']['max_overlap'],x['first']['max_overlap']) for x in rows) and sum(x['minimax']['max_overlap']<min(x['static']['max_overlap'],x['first']['max_overlap']) for x in rows)>=2
    a.out.write_text(json.dumps(dict(results=res,gates=gates),indent=2,sort_keys=True,allow_nan=False)+'\n');print(gates)
if __name__=='__main__':main()
