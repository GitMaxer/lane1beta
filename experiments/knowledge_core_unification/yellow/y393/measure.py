import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
from ..y295.native import unpack
from ..y391.guard import choose
from .fast import fast
def evaluate(raw,sha):
    assert hashlib.sha256(raw).hexdigest()==sha
    d=json.loads(raw);ar=d['capture']['arms']['factor'];rr={(r['source'],r['context'],r['mode']):r for r in ar['read']}
    n=feas=top=unres=0;t0=t1=0.;maxdiff=0.
    for r in ar['read']:
        if not r['mode'].startswith('swap_'):continue
        base=rr[r['source'],r['context'],'keyed']
        for bz,cz in zip(base['rows'],r['rows'],strict=True):
            for z in cz['active']:
                rec=cz['local_receipts'][str(z)]
                if not rec['admitted']:continue
                target=int(unpack(bz['lanes']['spikes'])[z].sum());g=unpack(rec['gap']).astype(float);k=unpack(rec['slope']).astype(float);e=unpack(rec['eligible']).astype(bool);p=unpack(cz['lanes']['basal'])[z].astype(float)
                if r['mode']=='swap_sham':p=np.roll(p,47+14*z)
                t=time.perf_counter();a,s=choose(g,k,e,p,target);t0+=time.perf_counter()-t
                t=time.perf_counter();b,ss,shortcut=fast(g,k,e,p,target);t1+=time.perf_counter()-t
                n+=1;top+=int(shortcut)
                if s!='optimal' or ss!='optimal':
                    unres+=1;continue
                assert a is not None and b is not None
                feas+=1;diff=abs(float(p[a[1]].sum()-p[b[1]].sum()));assert diff<=1e-7*max(1.,abs(float(p[a[1]].sum())));maxdiff=max(maxdiff,diff)
    return dict(seed=d['capture']['manifest']['seed'],raw_sha256=sha,new_physical_ticks=0,rows=n,both_optimal=feas,unresolved_or_infeasible=unres,exact_top_shortcut=top,max_objective_delta=maxdiff,direct_seconds=t0,fast_seconds=t1)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    man={x['seed']:x['local_raw_sha256'] for x in json.loads(a.manifest.read_text())}
    result=[evaluate(f.read_bytes(),man[int(f.stem[4:])]) for f in a.paths];a.out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n');print(result)
if __name__=='__main__':main()
