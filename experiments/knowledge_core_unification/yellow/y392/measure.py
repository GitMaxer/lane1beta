"""Reproduce actual Y387 local actions; test exact fast and minimal-L2 alternatives."""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
from ..y295.native import unpack
from ..y387.allocator import optimize
from ..y389.fast import adaptive
from ..y388.optimal import solve
def evaluate(raw,sha):
    assert hashlib.sha256(raw).hexdigest()==sha
    d=json.loads(raw);ar=d['capture']['arms']['factor'];n=coords=checks=skips=swaps=changed=0;t0=t1=oldcost=newcost=0.;unavail=0
    for r in ar['prototypes']+ar['read']:
        if not r['mode'].startswith('swap_'):continue
        for z in r['rows']:
            for cid in z['active']:
                rec=z['local_receipts'][str(cid)]
                if not rec['admitted']:unavail+=1;continue
                g=unpack(rec['gap']).astype(float);k=unpack(rec['slope']).astype(float);e=unpack(rec['eligible']).astype(bool);sp=unpack(rec['baseline_spikes']).astype(bool);b=unpack(z['lanes']['basal'])[cid].astype(float);actual=unpack(z['lanes']['tonic'])[cid]
                t=time.perf_counter();v=optimize(g,k,e,sp,b,priority_sham=r['mode']=='swap_sham',zone=cid);t0+=time.perf_counter()-t
                t=time.perf_counter();q,skip=adaptive(g,k,e,sp,b,priority_sham=r['mode']=='swap_sham',zone=cid);t1+=time.perf_counter()-t
                np.testing.assert_array_equal(v[0],actual);np.testing.assert_array_equal(v[0],q[0]);assert v[1]==q[1]
                n+=1;coords+=128;checks+=v[1]['checked'];skips+=skip;swaps+=len(v[1]['swaps'])
                desired=e&(g+k*(actual.astype(float)-1.5)>0)
                if v[1]['swaps']:
                    a=solve(g,k,e,desired)
                    assert a is not None
                    old=float(np.sum((actual.astype(float)-1.5)**2));new=float(np.sum((a[0]-1.5)**2));assert new<=old+1e-12
                    changed+=int(new<old-1e-8);oldcost+=old;newcost+=new
    return dict(seed=d['capture']['manifest']['seed'],raw_sha256=sha,new_physical_ticks=0,pools=n,coordinates=coords,checks=checks,skipped_fence_calls=skips,swaps=swaps,unavailable=unavail,old_seconds=t0,adaptive_seconds=t1,strictly_lower_cost=changed,old_squared=oldcost,new_squared=newcost)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    man={x['seed']:x['local_raw_sha256'] for x in json.loads(a.manifest.read_text())}
    result=[evaluate(f.read_bytes(),man[int(f.stem[4:])]) for f in a.paths];a.out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n');print(result)
if __name__=='__main__':main()
