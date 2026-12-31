import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
from ..y383.diagnose import lanes
from ..y385.budget import fence
from .optimal import solve
def evaluate(raw,sha):
    assert hashlib.sha256(raw).hexdigest()==sha
    d=json.loads(raw);rows=d['capture']['arms']['factor']['read'];n=0;feasible=0;better=0;oldcost=newcost=0.;told=tnew=0.
    for r in rows:
        if r['mode']!='keyed':continue
        z=r['rows'][r['first']];a=lanes(z)
        for i in z['active']:
            e=a['eligible'][i];g=a['margin'][i];sp=a['spikes'][i]>0;k=np.full(128,.5);eligible=np.flatnonzero(e);order=eligible[np.lexsort((eligible,-a['basal'][i][eligible]))]
            for count,desired in (('same_count',order[:int(sp.sum())]),('mask',np.asarray(r['drive'][i],int))):
                s=np.zeros(128,bool);s[desired]=True;s&=e;n+=1
                t=time.perf_counter();v=fence(g,k,e,s);told+=time.perf_counter()-t
                t=time.perf_counter();q=solve(g,k,e,s);tnew+=time.perf_counter()-t
                assert (v is None)==(q is None)
                if v is None:continue
                feasible+=1;c=float(np.sum((v[0]-1.5)**2));d=float(np.sum((q[0]-1.5)**2));assert d<=c+1e-12
                oldcost+=c;newcost+=d;better+=int(d<c-1e-8)
    return dict(seed=dummy_seed(raw),raw_sha256=sha,conditional_slope=.5,new_physical_ticks=0,comparisons=n,feasible=feasible,strictly_lower_cost=better,old_squared=oldcost,new_squared=newcost,old_seconds=told,new_seconds=tnew)
def dummy_seed(raw):return json.loads(raw)['capture']['manifest']['seed']
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    man={x['seed']:x['local_raw_sha256'] for x in json.loads(a.manifest.read_text())}
    result=[evaluate(f.read_bytes(),man[int(f.stem[4:])]) for f in a.paths];a.out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n');print(result)
if __name__=='__main__':main()
