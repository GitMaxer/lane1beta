"""M40 independent exact batch covariance risk-cache experiment."""
from pathlib import Path
import argparse,json
from .benchmark_composition_risk import run
from .benchmark_scope_operator import Native,ASSETS
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed,width in ((40101,256),(40111,512)):
        n=Native(a.assets,seed)
        for shape in ('iso','rank2'):
            r=run(seed,width,n,.30,shape,prepared_mode=True);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='exact batch risk snapshot and covariance pair cache, controlled sources',assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
