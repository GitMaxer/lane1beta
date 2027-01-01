"""Independent reference MILP comparison on new source-excluded physical receipts."""
from __future__ import annotations
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
from ..y381.receipt import unpack
from ..y391.guard import choose
from ..y393.fast import fast

def evaluate(raw,name,pin):
    if len(raw)!=pin['size'] or hashlib.sha256(raw).hexdigest()!=pin['sha256']:raise ValueError('external raw pin')
    d=json.loads(raw);ar=d['capture']['arms']['factor'];n=coords=mask_equal=current_equal=reference_mask_equal=reference_current_equal=top=0;maxdiff=0.;t0=t1=0.
    for r in ar['prototypes']+ar['read']:
        if not r['mode'].startswith('cal_'):continue
        for z in r['rows']:
            for i in z['active']:
                rec=z['local_receipts'][str(i)];assert rec['admitted'] and rec['admitted_mask']
                g=unpack(rec['gap']).astype(float);k=unpack(rec['slope']).astype(float);e=unpack(rec['eligible']).astype(bool);p=unpack(z['lanes']['basal'])[i].astype(float);v=unpack(z['lanes']['tonic'])[i]
                if r['mode']=='cal_sham':p=np.roll(p,47+14*i)
                actual=e&(g+k*(v-1.5)>0);np.testing.assert_array_equal(actual,unpack(z['lanes']['spikes'])[i]>0)
                t=time.perf_counter();a,s=choose(g,k,e,p,rec['target']);t0+=time.perf_counter()-t
                t=time.perf_counter();b,ss,shortcut=fast(g,k,e,p,rec['target']);t1+=time.perf_counter()-t
                assert s==ss=='optimal' and a is not None and b is not None and int(actual.sum())==rec['target']==int(b[1].sum())==int(a[1].sum())
                diff=abs(float(p[a[1]].sum()-p[b[1]].sum()));assert diff<=1e-7*max(1.,abs(float(p[a[1]].sum())))
                maxdiff=max(maxdiff,diff);n+=1;coords+=128;mask_equal+=int(np.array_equal(actual,b[1]));current_equal+=int(np.array_equal(v,b[0]));reference_mask_equal+=int(np.array_equal(a[1],b[1]));reference_current_equal+=int(np.array_equal(a[0],b[0]));top+=int(shortcut)
    return dict(name=name,seed=d['capture']['manifest']['seed'],raw_sha256=pin['sha256'],new_physical_ticks=0,rows=n,coordinates=coords,mask_equal=mask_equal,current_equal=current_equal,reference_mask_equal=reference_mask_equal,reference_current_equal=reference_current_equal,top_shortcut=top,max_reference_objective_delta=maxdiff,direct_seconds=t0,fast_seconds=t1)
def main():
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--pins',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();pins=json.loads(a.pins.read_text());r=[]
 for f in a.paths:
    name=f'{f.parent.name}/{f.name}';r.append(evaluate(f.read_bytes(),name,pins[name]))
 a.out.write_text(json.dumps(r,sort_keys=True,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
