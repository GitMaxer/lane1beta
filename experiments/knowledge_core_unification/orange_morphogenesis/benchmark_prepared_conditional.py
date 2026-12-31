"""M46 fresh actual HAPT subject splits, numeric cue and conditional before-state
compiled batch exact parity, strict current receipt. No new semantic accuracy
claim from optimization."""
from pathlib import Path
import argparse,json
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_conditional_hapt import run
from .benchmark_scope_operator import Native,ASSETS
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--hapt',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();events,users=load(a.hapt);rows=[]
    for seed,width in ((46101,256),(46111,512)):
        n=Native(a.assets,seed)
        for mode in ('boundary_state','relative_motion'):
            r=run(seed,width,mode,events,users,n,cue_eval=True,prepared_mode=True);rows.append(r);print(r,flush=True)
        assert n.initial==n.pins()
    a.out.write_text(json.dumps(dict(scope='exact numeric-cue conditional state batch on real HAPT sensor before-state',source='https://doi.org/10.24432/C54G7M',license='CC BY 4.0',archive_sha=HAPT_SHA,assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
