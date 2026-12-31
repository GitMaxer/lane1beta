import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
from ..y383.diagnose import lanes
from ..y387.allocator import optimize
from .fast import fast,adaptive
def evaluate(raw,sha):
    assert hashlib.sha256(raw).hexdigest()==sha
    d=json.loads(raw);rows=d['capture']['arms']['factor']['read'];n=coords=checks=skips=swaps=0;t0=t1=t2=0.;adaptive_skips=0.
    for r in rows:
        if r['mode']!='keyed':continue
        for z in r['rows']:
            a=lanes(z)
            for i in z['active']:
                e=a['eligible'][i];g=a['margin'][i];sp=a['spikes'][i]>0;k=np.full(128,.5);b=a['basal'][i]
                t=time.perf_counter();v=optimize(g,k,e,sp,b);t0+=time.perf_counter()-t
                t=time.perf_counter();q,skip=fast(g,k,e,sp,b);t1+=time.perf_counter()-t
                t=time.perf_counter();w,skip2=adaptive(g,k,e,sp,b);t2+=time.perf_counter()-t
                np.testing.assert_array_equal(v[0],w[0]);assert v[1]==w[1];adaptive_skips+=skip2
                np.testing.assert_array_equal(v[0],q[0]);assert v[1]==q[1];n+=1;coords+=128;checks+=v[1]['checked'];skips+=skip;swaps+=len(v[1]['swaps'])
    return dict(seed=d['capture']['manifest']['seed'],raw_sha256=sha,conditional_slope=.5,new_physical_ticks=0,pools=n,coordinates=coords,checks=checks,skipped_fence_calls=skips,swaps=swaps,direct_seconds=t0,fast_seconds=t1,adaptive_seconds=t2,adaptive_skips=int(adaptive_skips))
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    man={x['seed']:x['local_raw_sha256'] for x in json.loads(a.manifest.read_text())}
    result=[evaluate(f.read_bytes(),man[int(f.stem[4:])]) for f in a.paths];a.out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n');print(result)
if __name__=='__main__':main()
