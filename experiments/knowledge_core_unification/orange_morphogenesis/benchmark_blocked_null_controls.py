"""M61 matched physically incoherent FIT controls through the same block null.
Numeric cue proposes children; independent measured raw CAL qualifies
physical benefit. Matched shuffled FIT effect pairing is negative control.
Held queries numeric cue only; actual held raw effects never enter routing.
"""
from pathlib import Path
import argparse,json
import numpy as np
from .benchmark_hapt_effects import load,HAPT_SHA,PHRASES,OOD,vector
from .benchmark_sensor_state_geometry import feature as state_feature
from .benchmark_scope_operator import Native,ASSETS,NAMES
from .benchmark_bpe_geometry_acquisition import feature
from .local_dendritic_intervention import unit
from .latent_physical_domains import discover,nearest
from .cue_grounded_refinement import refine,relmse
from .blocked_child_permutation import qualify
def run(seed,events,users,n):
    rng=np.random.default_rng(seed);u=list(rng.permutation(users));parts={'gf':u[:8],'gc':u[8:14],'refcal':u[14:18],'lf':u[18:21],'lc':u[21:24],'held':u[24:]}
    cache={}
    for s in u:
        for a in PHRASES:
            r=events[s,a];b=r['before'];q=r['after'];t=r['motion'];g0=state_feature(b,'gravity_dynamic');g1=state_feature(q,'gravity_dynamic');d=np.asarray(vector(t,b,256,'relative_motion'))-np.asarray(vector(b,b,256,'relative_motion'));delta=np.asarray(vector(q,b,256,'boundary_state'))-np.asarray(vector(b,b,256,'boundary_state'));cache[s,a]=dict(gravity=np.r_[g0,g1],delta=delta,motion=d,joint=np.r_[g0,g1,unit(d)])
    def rows(part):
        z=[(int(s),a) for s in parts[part] for a in PHRASES];rng.shuffle(z);return z
    rs={p:rows(p) for p in parts};views=lambda p:{name:np.stack([cache[s,a][name] for s,a in rs[p]]) for name in ('gravity','delta','motion','joint')}
    model,_=discover(views('gf'),views('gc'),seed);score,view,k,centers,center,scale,sil,st=model
    def root(s,a):return int(nearest(((cache[s,a][view]-center)/scale)[None,:],centers)[0])
    names=[x for x in dict.fromkeys(NAMES.split()) if len(n.ids(x))==1];names=list(rng.permutation(names));pools={s:names[i*20:(i+1)*20] for i,s in enumerate(('gf','refcal','lf','lc','held'))};cues={}
    def cue(words,part):
        key=tuple(n.ids(words))
        if key not in cues:cues[key]=np.asarray(feature(n.views(key),'position_map'))
        a,b=rng.choice(pools[part],size=2,replace=False);nu=np.asarray(feature(n.views(n.ids(a)+n.ids(b)),'position_map'))
        return unit(cues[key]+.25*nu)
    data={p:[(cue(PHRASES[a],p),root(s,a),cache[s,a]['delta'],a,int(s)) for s,a in rs[p]] for p in ('gf','refcal','lf','lc','held')}
    diag=[]
    for i in range(k):
        f=[r for r in data['gf'] if r[1]==i];g=[r for r in data['refcal'] if r[1]==i]
        x=np.stack([r[0] for r in f]);y=np.stack([r[2] for r in f]);q=np.stack([r[0] for r in g]) if g else np.empty((0,x.shape[1]));z=np.stack([r[2] for r in g]) if g else np.empty((0,y.shape[1]))
        persons=np.asarray([r[4] for r in f]);_,ch,_,pv,distinct=qualify(x,y,q,z,persons,seed+i*100)
        control=[]
        for kind in ('global','within_person'):
            for trial in range(3):
                perm=rng.permutation(len(y)) if kind=='global' else np.arange(len(y))
                if kind=='within_person':
                    for person in np.unique(persons):
                        ix=np.flatnonzero(persons==person);perm[ix]=rng.permutation(ix)
                _,pre,_=refine(x,y[perm],q,z,seed+i*100)
                _,post,_,pn,dn=qualify(x,y[perm],q,z,persons,seed+i*100)
                control.append(dict(kind=kind,trial=trial,fraction_changed=float(np.mean(perm!=np.arange(len(y)))),before=pre is not None,after=post is not None,pnull=pn,distinct=dn))
        diag.append(dict(root=i,positive=ch is not None,pnull=pv,distinct=distinct,controls=control))
    assert n.initial==n.pins();return dict(seed=seed,roots=k,diagnostic=diag)
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args();events,users=load(a.assets/'hapt'/'hapt.zip');rows=[]
    for seed in (56101,56111,56121,56131,56141,56151,57101,57111,58101,58111):
        n=Native(a.assets,seed);r=run(seed,events,users,n);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='matched physically mismatched FIT cue-effect pairs before/after identical blocked child null; global and within-participant permutations',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
