"""M36 independent exact proof-bitset benchmark, same snapshots/read workload.
Compare strict reference, M34 prepared, and compact proof-interned variant.
"""
from pathlib import Path
import argparse,json
from .benchmark_prepared_banked_read import run
from .benchmark_scope_operator import Native,ASSETS
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed,width in ((36101,256),(36111,512)):
        n=Native(a.assets,seed)
        for kind in ('local','orthogonal'):
            for count in (96,192):
                r=run(seed,width,count,kind,n,compact_mode=True);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='detached exact current-generation source proof interning; CPU timing',assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
