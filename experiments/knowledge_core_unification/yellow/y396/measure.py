"""Wave19 actual Y391 reference trajectory top-cardinality parity."""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
from ..y295.native import unpack
from ..y391.guard import choose
from ..y393.fast import fast
def evaluate(raw,sha):
    assert hashlib.sha256(raw).hexdigest()==sha
    d=json.loads(raw);ar=d['capture']['arms']['factor'];n=coords=mask_equal=current_equal=top=0;maxdiff=0.;t0=t1=0.
    for r in ar['prototypes']+ar['read']:
        if not r['mode'].startswith('ref_'):continue
        for z in r['rows']:
            for i in z['active']:
                rec=z['local_receipts'][str(i)];assert rec['admitted'] and rec['admitted_mask']
                g=unpack(rec['gap']).astype(float);k=unpack(rec['slope']).astype(float);e=unpack(rec['eligible']).astype(bool);p=unpack(z['lanes']['basal'])[i].astype(float);v=unpack(z['lanes']['tonic'])[i]
                if r['mode']=='ref_sham':p=np.roll(p,47+14*i)
                actual=e&(g+k*(v-1.5)>0)
                np.testing.assert_array_equal(actual,unpack(z['lanes']['spikes'])[i]>0)
                t=time.perf_counter();a,s=choose(g,k,e,p,rec['target']);t0+=time.perf_counter()-t
                t=time.perf_counter();b,ss,shortcut=fast(g,k,e,p,rec['target']);t1+=time.perf_counter()-t
                assert s==ss=='optimal' and a is not None and b is not None
                assert int(actual.sum())==rec['target']==int(b[1].sum())
                diff=abs(float(p[actual].sum()-p[b[1]].sum()));assert diff<=1e-7*max(1.,abs(float(p[actual].sum())))
                maxdiff=max(maxdiff,diff);n+=1;coords+=128;mask_equal+=int(np.array_equal(actual,b[1]));current_equal+=int(np.array_equal(v,b[0]));top+=int(shortcut)
    return dict(seed=d['capture']['manifest']['seed'],raw_sha256=sha,new_physical_ticks=0,rows=n,coordinates=coords,mask_equal=mask_equal,current_equal=current_equal,top_shortcut=top,max_objective_delta=maxdiff,direct_seconds=t0,fast_seconds=t1)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    man={x['seed']:x['local_raw_sha256'] for x in json.loads(a.manifest.read_text())}
    result=[evaluate(f.read_bytes(),man[int(f.stem[4:])]) for f in a.paths];a.out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n');print(result)
if __name__=='__main__':main()
