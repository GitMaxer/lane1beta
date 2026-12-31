"""M62 independent real WISDM watch activity geometry; no action label FIT.
Two actual disjoint 10s windows per participant/activity. View and K
selected on separate participant CAL. Held action audit only after fit.
"""
from pathlib import Path
import argparse,json
import numpy as np
from .wisdm_sensor_geometry import WISDM_SHA,PHRASES
from .latent_physical_domains import discover,nearest,ari

def run(seed,cache,users):
    rng=np.random.default_rng(seed);u=list(rng.permutation(users));n=len(u)
    parts={'fit':u[:int(n*.4)],'cal':u[int(n*.4):int(n*.65)],'held':u[int(n*.65):]}
    if min(map(len,parts.values()))<5:raise ValueError('insufficient disjoint participants')
    rows={p:[(int(s),a) for s in ss for a in PHRASES] for p,ss in parts.items()}
    for v in rows.values():rng.shuffle(v)
    def views(part,window):return {name:np.stack([cache[s,a][name][window] for s,a in rows[part]]) for name in ('temporal','signature','orientation')}
    fit,cal,held0,held1=views('fit',0),views('cal',0),views('held',0),views('held',1)
    results={}
    for mode in ('temporal','signature','orientation','selected'):
        f=fit if mode=='selected' else {mode:fit[mode]};c=cal if mode=='selected' else {mode:cal[mode]}
        model,_=discover(f,c,seed);score,view,k,centers,center,scale,sil,st=model
        label=lambda x:nearest((x-center)/scale,centers)
        ca=label(cal[view]);h0=label(held0[view]);h1=label(held1[view]);a=np.asarray([a for s,a in rows['cal']]);ha=np.asarray([a for s,a in rows['held']])
        mapping={i:max(PHRASES,key=lambda q:int(np.sum((ca==i)&(a==q)))) for i in range(k)}
        results[mode]=dict(view=view,k=k,score=score,silhouette=sil,stability=st,pair_same=int(np.sum(h0==h1)),pair_total=len(h0),pair_ari=ari(h0,h1),action_ari0=ari(h0,ha),action_ari1=ari(h1,ha),action_correct0=int(sum(mapping[int(i)]==a for i,a in zip(h0,ha))),action_correct1=int(sum(mapping[int(i)]==a for i,a in zip(h1,ha))))
    return dict(seed=seed,participants={p:len(v) for p,v in parts.items()},results=results)
def read_cache(path):
    z=np.load(path,allow_pickle=False);cache={(int(p),str(a)):{k:z[k][i] for k in ('temporal','signature','orientation')} for i,(p,a) in enumerate(zip(z['persons'],z['actions']))}
    return cache,list(map(int,z['complete']))
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--cache',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args();cache,users=read_cache(a.cache);rows=[]
    for seed in (62101,62111,62121):
        r=run(seed,cache,users);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='independent WISDM physically measured activity descriptors, unsupervised views and K, two disjoint windows; no causal intervention or biometric model',source='https://doi.org/10.24432/C5HK59',archive_sha=WISDM_SHA,complete_participants=len(users),panels=rows),indent=2,sort_keys=True)+'\n')
