"""M28 matched incremental residual subspace vs M22 same observed data.
Acquisition batches are independent raw before/after interactions, each batch
one simulator intervention type but no axis/phrase label in Pair. Near-collinear
new axes are mapped via learned residual, never rotating existing atoms.
"""
from pathlib import Path
import argparse,json
import numpy as np
from .revision_intervention import Owner,Pair
from .orthogonal_revision import OrthogonalOwner
from .intervention_geometry import Observation
from .benchmark_intervention_geometry import PHRASES
from .benchmark_scope_operator import Native,ASSETS


def run(seed,width,n,noise,cosine,include_local=False):
    rng=np.random.default_rng(seed+width);basis=np.linalg.qr(rng.normal(size=(width,6)))[0].T
    basis[3]=cosine*basis[0]+np.sqrt(1-cosine*cosine)*basis[3];basis[4]=cosine*basis[1]+np.sqrt(1-cosine*cosine)*basis[4]
    specs={tuple(n.ids(w)):(i,1 if j<2 else -1,1.+.04*(j%2)) for i,words in enumerate(PHRASES) for j,w in enumerate(words)};counter=0
    def generate(d,key=None):
        nonlocal counter
        counter+=1;b=rng.normal(0,.3,width);eps=rng.normal(0,noise/np.sqrt(width),width);g=f'm:{counter}';before=tuple(map(float,b));after=tuple(map(float,b+d+eps))
        return Pair(g,before,after) if key is None else Observation(g,key,before,after)
    def source(i,count,key=None,s=1,m=1.):return [generate(s*m*basis[i],key) for _ in range(count)]
    owners={'m22':Owner(width),'residual':OrthogonalOwner(width)}
    if include_local:
        from .local_chart_revision import LocalChartOwner
        owners['local']=LocalChartOwner(width)
    old={};flat={};stages={k:[] for k in owners};geometry_groups=[]
    for i in range(6):
        fr=[r for s in (-1,1) for r in source(i,8,s=s)];cr=[r for s in (-1,1) for r in source(i,4,s=s)];rng.shuffle(fr);rng.shuffle(cr);geometry_groups.append(fr[0].group)
        owners={k:o.acquire(fr,cr,expected_digest=o.digest()) for k,o in owners.items()}
        for key,(j,s,m) in specs.items():
            if i!=j:continue
            f=source(i,8,key,s,m);c=source(i,8,key,s,m);flat[key]=np.mean([r.delta() for r in f],axis=0);owners={k:o.bind(key,f,c,expected_digest=o.digest()) for k,o in owners.items()}
        for k,o in owners.items():stages[k].append(len(o.active_atoms() if k=='residual' else o.active_axes()))
        if i==2:old={k:{key:o.predict((key,),expected_digest=o.digest()) for key,(j,s,m) in specs.items() if j<3} for k,o in owners.items()}
    # Same held composition keys in both arms. Expected ground truth only in evaluation.
    cases=list(specs);tests=[(key,) for key in cases]+[tuple(cases[int(k)] for k in rng.choice(len(cases),size=3,replace=False)) for _ in range(96)]
    def truth(ks):return sum((specs[k][1]*specs[k][2]*basis[specs[k][0]] for k in ks),np.zeros(width))
    result={}
    changed=cases[0];j,s,m=specs[changed];corf=source(j,8,changed,-s,m);corc=source(j,8,changed,-s,m)
    if include_local:
        dupf=[r for sgn in (-1,1) for r in source(0,8,s=sgn)];dupc=[r for sgn in (-1,1) for r in source(0,4,s=sgn)]
        mixed=tuple(n.ids('alternate uncertain action'));assert mixed not in specs
        mixf=source(0,4,mixed)+source(3,4,mixed);mixc=source(0,4,mixed)+source(3,4,mixed)
    for mode,o in owners.items():
        pin=o.digest();good=wrong=refused=flatgood=0;single=0;new_close=0;old_exact=0;wrong_max=0.
        for ix,ks in enumerate(tests):
            p=o.predict(ks,expected_digest=pin);expected=truth(ks)
            if p.vector is None:refused+=1;continue
            err=float(np.linalg.norm(np.asarray(p.vector)-expected));ok=err<=.15;good+=int(ok);wrong+=int(not ok);wrong_max=max(wrong_max,err)
            if ix<len(cases):single+=int(ok);new_close+=int(ok and specs[ks[0]][0] in (3,4))
            flatgood+=int(np.linalg.norm(sum((flat[k] for k in ks),np.zeros(width))-expected)<=.15)
        for key,p in old[mode].items():old_exact+=int(p.vector is not None and p==o.predict((key,),expected_digest=pin))
        before={key:o.predict((key,),expected_digest=pin) for key in cases};new=o.bind(changed,corf,corc,expected_digest=pin,correction=True);npin=new.digest();after=new.predict((changed,),expected_digest=npin)
        corrected=after.vector is not None and np.linalg.norm(np.asarray(after.vector)+specs[changed][1]*specs[changed][2]*basis[j])<=.15
        protected=sum(p.vector is not None and p==new.predict((key,),expected_digest=npin) for key,p in before.items() if key!=changed)
        rev=o.revoke(geometry_groups[-1],expected_digest=pin);rpin=rev.digest();last_missing=sum(before[key].vector is not None and rev.predict((key,),expected_digest=rpin).vector is None for key,(ix,_,_) in specs.items() if ix==5)
        late_protected=sum(p.vector is not None and p==rev.predict((key,),expected_digest=rpin) for key,p in before.items() if specs[key][0]!=5)
        early=o.revoke(geometry_groups[0],expected_digest=pin);epin=early.digest();early_loss=sum(p.vector is not None and early.predict((key,),expected_digest=epin).vector is None for key,p in before.items())
        extra={}
        if include_local:
            du=o.acquire(dupf,dupc,expected_digest=pin);old_count=len(o.active_atoms() if mode=='residual' else o.active_axes());new_count=len(du.active_atoms() if mode=='residual' else du.active_axes());mu=o.bind(mixed,mixf,mixc,expected_digest=pin)
            extra=dict(duplicate_birth=new_count-old_count,mixed_false_accept=mu.predict((mixed,),expected_digest=mu.digest()).vector is not None,duplicate_protected_exact=sum(p.vector is not None and p==du.predict((k,),expected_digest=du.digest()) for k,p in before.items()))
        result[mode]=dict(**extra,stages=stages[mode],good=good,wrong=wrong,refused=refused,single=single,close_new_correct=new_close,old_exact=old_exact,correction_correct=bool(corrected),protected_exact=protected,last_missing=last_missing,last_protected=late_protected,early_conservative_loss=early_loss,flat_same_gate_good=flatgood,max_error=wrong_max)
    return dict(seed=seed,width=width,noise=noise,cosine=cosine,held=len(tests),modes=result)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in (28101,28109,28121):
        n=Native(a.assets,seed)
        for width in (256,512):
            for noise in (.03,.12,.30):
                for cosine in (.88,.97):
                    r=run(seed,width,n,noise,cosine);rows.append(r);print(r,flush=True)
        assert n.initial==n.pins()
    a.out.write_text(json.dumps(dict(scope='controlled raw unlabeled intervention source-sequential residual subspace and exact local revision, real BPE',assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
