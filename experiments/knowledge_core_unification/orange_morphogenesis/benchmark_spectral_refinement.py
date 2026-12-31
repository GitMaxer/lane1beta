"""M41 shape-calibrated spectral ratio under isotropic null; same active
selection, evidence budget, independent CAL, mixed raw negative. Fresh seeds.
"""
from pathlib import Path
import argparse,json
from .benchmark_active_refinement import run
from .benchmark_scope_operator import Native,ASSETS
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in (41101,41109,41121,41131,41141,41151):
        n=Native(a.assets,seed)
        for width in (256,512):
            r=run(seed,width,n,size_aware=True);rows.append(r);print(r,flush=True)
        assert n.initial==n.pins()
    a.out.write_text(json.dumps(dict(scope='controlled raw sensor active refinement fixed vs empirical dimension-aware spectral null; mixed negative',assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
