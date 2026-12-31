"""M23 independent panels, same data for M21 and latent subspace.
Fixed before run: spectral ratio 2.2, random-spectrum edge 1.15, CAL bias .12.
"""
from pathlib import Path
import argparse,json
from .benchmark_intervention_calibration import run,MODES
from .intervention_geometry import fit
from .lowrank_intervention import fit as lowrank
from .benchmark_scope_operator import Native,ASSETS
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args()
    results=[];methods={'m20':(fit,MODES['m20']),'coarse_bias':(fit,MODES['coarse_bias']),'lowrank':(lowrank,{})}
    for seed in (23111,23119,23131):
        n=Native(a.assets,seed)
        for width in (256,512):
            for noise in (.12,.30):
                for correlation in (0.,.88,.97):
                    r=run(seed,width,n,noise,correlation,methods=methods);results.append(r);print(r,flush=True)
        assert n.initial==n.pins()
    a.out.write_text(json.dumps(dict(scope='controlled independent artificial sensor lanes, real GPT2 BPE phrases',assets=ASSETS,panels=results),indent=2,sort_keys=True)+'\n')
