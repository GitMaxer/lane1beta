"""M193 expanded observed training sources with identical pilot CAL/HELD
actors, physical basis, galleries, captions and encoder. No held actors
may be added to FIT. Compare 128-prefix training vs 512-source training.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows,encode,run
from .benchmark_scope_operator import Native
def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int,default=512);a=p.parse_args()
    pilot,pm=rows(a.assets,128);full,fm=rows(a.assets,a.limit);idx={r['id']:i for i,r in enumerate(full)}
    assert all(r['id'] in idx and r['pin']==full[idx[r['id']]]['pin'] for r in pilot)
    native=Native(a.assets,186101);cache=encode(native,full,186101);panels=[]
    for seed in (186101,186111,186121,186131,186141,186151):
        groups=sorted({r['group'] for r in pilot});rng=np.random.default_rng(seed);groups=list(rng.permutation(groups));nf=max(1,int(.6*len(groups)));nc=max(1,int(.2*len(groups)))
        fit=set(groups[:nf]);cal=set(groups[nf:nf+nc]);held=set(groups[nf+nc:])
        small={k:[idx[r['id']] for r in pilot if r['group'] in g] for k,g in (('fit',fit),('cal',cal),('held',held))}
        big=dict(small,fit=[i for i,r in enumerate(full) if r['group'] not in cal|held])
        assert set(small['fit'])<=set(big['fit'])
        z1=run(seed,full,cache,split_override=small,physical_fit=small['fit'])
        z2=run(seed,full,cache,split_override=big,physical_fit=small['fit'])
        if z1['qualified'] and z2['qualified']:assert z1['physical_view']==z2['physical_view'] and z1['counts']['held']==z2['counts']['held'] and z1['captions']['held']==z2['captions']['held']
        panels.append(dict(seed=seed,small=z1,large=z2));print(seed,z1.get('selected_held'),z2.get('selected_held'),flush=True)
    a.out.write_text(json.dumps(dict(scope='fixed pilot CAL & HELD groups; nested FIT source acquisition, exact same physical PCA basis and encoder; no subject leakage',source='https://doi.org/10.1089/big.2016.0028',pilot_manifest=pm,full_manifest=fm,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
