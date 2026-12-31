"""M22 source separated geometry acquisition, exact protected local revision.
Controlled artificial sensor world, native GPT2 phrase IDs, no Flat/physiology.
"""
from pathlib import Path
import argparse,json
import numpy as np
from .revision_intervention import Owner,Pair
from .intervention_geometry import Observation
from .benchmark_intervention_geometry import PHRASES,UNKNOWN
from .benchmark_scope_operator import Native,ASSETS

def run(seed,width,n,noise):
    rng=np.random.default_rng(seed+width);basis=np.linalg.qr(rng.normal(size=(width,len(PHRASES))))[0].T
    specs={tuple(n.ids(w)):(i,1 if j<2 else -1,1.+.04*(j%2)) for i,words in enumerate(PHRASES) for j,w in enumerate(words)}
    c=0
    def generate(d,key=None):
        nonlocal c
        c+=1;b=rng.normal(0,.3,width);eps=rng.normal(0,noise/np.sqrt(width),width);g=f'{seed}:{width}:{c}';before=tuple(map(float,b));after=tuple(map(float,b+d+eps))
        return Pair(g,before,after) if key is None else Observation(g,key,before,after)
    def group(axis,count,key=None,sign=1,mag=1.):return [generate(sign*mag*basis[axis],key) for _ in range(count)]
    def acquire(o,ii):
        fr=[r for i in ii for s in (-1,1) for r in group(i,4,sign=s)];cr=[r for i in ii for s in (-1,1) for r in group(i,3,sign=s)]
        rng.shuffle(fr);rng.shuffle(cr);return o.acquire(fr,cr,expected_digest=o.digest())
    def bind(o,k,i,s,m,correction=False):return o.bind(k,group(i,4,k,s,m),group(i,4,k,s,m),expected_digest=o.digest(),correction=correction)
    def predictions(o,ks):
        pin=o.digest();return {k:o.predict((k,),expected_digest=pin) for k in ks}
    oldkeys=[k for k,(i,s,m) in specs.items() if i<4];newkeys=[k for k in specs if k not in oldkeys]
    o=acquire(Owner(width),range(4));initial_axes=len(o.active_axes())
    for k in oldkeys:o=bind(o,k,*specs[k])
    old=predictions(o,oldkeys);stale=o.digest()
    u=acquire(o,range(4,6));new_before=predictions(u,newkeys)
    for k in newkeys:u=bind(u,k,*specs[k])
    after=predictions(u,oldkeys+newkeys)
    old_exact=sum(old[k]==after[k] and old[k].vector is not None for k in oldkeys)
    before_correct=sum(after[k].vector is not None and np.linalg.norm(np.asarray(after[k].vector)-specs[k][1]*specs[k][2]*basis[specs[k][0]])<=.15 for k in specs)
    changed=oldkeys[0];i,s,m=specs[changed];w=bind(u,changed,i,-s,m,correction=True)
    after_correction=predictions(w,oldkeys+newkeys)
    correction_exact=sum(after[k]==after_correction[k] and after[k].vector is not None for k in specs if k!=changed)
    corr_vector=after_correction[changed].vector;corr_error=float(np.linalg.norm(np.asarray(corr_vector)+s*m*basis[i])) if corr_vector is not None else None
    # Revoke an actual geometry receipt. Exact reverse dependency expectation
    # is calculated from pre-revoke alias/axis pins, not oracle labels.
    a=w.active_axes()[0];dead=a.evidence[0];g=next(g for g,p in w.inventory if p==dead);dependent={al.key for al in w.active_aliases() if al.axis==a.identity}
    post=w.revoke(g,expected_digest=w.digest());after_revoke=predictions(post,oldkeys+newkeys)
    revoked=sum(after_revoke[k].status=='unknown' for k in dependent)
    protected=sum(after_revoke[k]==after_correction[k] and after_correction[k].vector is not None for k in specs if k not in dependent)
    unknown=[tuple(n.ids(x)) for x in UNKNOWN];pin=post.digest();false_ood=sum(post.predict((k,),expected_digest=pin).vector is not None for k in unknown)
    return dict(seed=seed,width=width,noise=noise,initial_axes=initial_axes,total_axes=len(u.active_axes()),new_before_unknown=sum(p.status=='unknown' for p in new_before.values()),
        learned_correct=int(before_correct),old_exact=old_exact,correction_error=corr_error,correction_protected_exact=correction_exact,
        revoked=revoked,dependent=len(dependent),revocation_protected_exact=protected,unrelated_expected=len(specs)-len(dependent),
        false_ood=false_ood,ood=len(unknown),stale_refused=post.predict((changed,),expected_digest=stale).status=='foreign_generation',inventory=len(post.inventory),epoch=post.epoch)

if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args()
    results=[]
    for seed in (22111,22123,22129):
        n=Native(a.assets,seed)
        for width in (256,512):
            for noise in (.03,.12):
                r=run(seed,width,n,noise);results.append(r);print(r,flush=True)
        assert n.initial==n.pins()
    a.out.write_text(json.dumps(dict(scope='controlled source-disjoint geometry/alias acquisition, exact COW retention',assets=ASSETS,panels=results),indent=2,sort_keys=True)+'\n')
