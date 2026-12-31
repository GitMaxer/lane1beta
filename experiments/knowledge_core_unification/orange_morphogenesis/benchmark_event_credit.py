"""M26 independent physical credit experiment; FEP teacher target vs actual
somatic event difference, causal exponential trace lambda=.8. Same budget.
Fixed before run, no model selection on held physical trajectories.
"""
from pathlib import Path
import argparse,json,torch
from .benchmark_local_dendritic_intervention import run
from .benchmark_scope_operator import Native,ASSETS
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
    results=[]
    for seed,width in ((26101,256),(26113,512)):
        n=Native(a.assets,seed)
        for receiver in (26151,26171):
            for centered in (False,True):
                for credit in ('fep','event_trace'):
                    r=run(seed,width,receiver,n,centered,credit=credit);r['credit']=credit;results.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='isolated source-conditioned actual native dendritic teacher/event credit; matched budgets and sham',assets=ASSETS,panels=results),indent=2,sort_keys=True)+'\n')
