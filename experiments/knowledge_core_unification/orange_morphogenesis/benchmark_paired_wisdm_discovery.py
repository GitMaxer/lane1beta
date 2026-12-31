"""M124 paired self-supervised discovery in real WISDM watch windows.
No activity class labels in FIT/CAL or resolution selection. Group
markers only for nuisance centering and recording-mismatch controls.
Held action agreement audited after freezing all models. Not biometric.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .wisdm_sensor_geometry import PHRASES,WISDM_SHA
from .benchmark_wisdm_physical_views import read_cache
from .paired_physical_embedding import fit_embedding,choose_clusters,nearest,mismatch,mutual_information
from .latent_physical_domains import ari

def run(seed,cache,users):
    rng=np.random.default_rng(seed);u=list(map(int,rng.permutation(users)));parts={'fit':u[:16],'cal':u[16:27],'held':u[27:]}
    def pack(part,view):
        pairs=[(p,a) for p in parts[part] for a in PHRASES];rng.shuffle(pairs)
        return tuple(np.stack([cache[p,a][view][j] for p,a in pairs]) for j in (0,1)),np.asarray([p for p,a in pairs]),np.asarray([a for p,a in pairs])
    results={}
    for view in ('signature','temporal'):
        (x,y),gf,_=pack('fit',view);(q,z),gc,_=pack('cal',view);(h,j),gh,labels=pack('held',view)
        for mode in ('pca','pair','within','sham'):
            model=fit_embedding(x,y,gf,mode,seed=seed);score,d,k,c,mi,null=choose_clusters(model,x,y,q,z,gc,seed)
            a=nearest(model.transform(h,d),c);b=nearest(model.transform(j,d),c)
            heldmi=mutual_information(a,b,k);heldnull=float(np.mean([mutual_information(a,b[mismatch(gh,seed+300+i)],k) for i in range(4)]))
            results[view+'_'+mode]=dict(dim=d,k=k,cal_excess_mi=score+.02*k,cal_mi=mi,cal_null=null,held_excess_mi=heldmi-heldnull,held_pair_ari=ari(a,b),held_pair_exact=float(np.mean(a==b)),held_action_ari_window0=ari(a,labels),held_action_ari_window1=ari(b,labels),held_active_clusters=len(np.unique(a)),held_count=len(a),fit_top_eigen=float(model.eigenvalues[0]))
    return dict(seed=seed,participants={k:len(v) for k,v in parts.items()},results=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();cache,users=read_cache(a.assets/'wisdm'/'views.npz');out=[]
    for seed in (124101,124111,124121):
        z=run(seed,cache,users);out.append(z);print(z,flush=True)
        a.out.write_text(json.dumps(dict(scope='paired physically measured WISDM windows, participant-disjoint source nuisance suppression, no action input to FIT/CAL',source='https://doi.org/10.24432/C5HK59',archive_sha=WISDM_SHA,method_sources=['https://proceedings.mlr.press/v139/zbontar21a.html','https://doi.org/10.1162/089976602317318938','https://arxiv.org/abs/1807.06653'],panels=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
