"""M21 independent replication: coarse direction proposal, strict CAL gate.
Predeclared coarse=.80, match=.93, margin=.10, noise-corrected bias=.12.
Compare shared M20 gate, coarse gate alone, and coarse+CAL on identical panels.
"""
from pathlib import Path
import argparse,json
from collections import defaultdict
import numpy as np
from .intervention_geometry import Observation,fit
from .benchmark_intervention_geometry import PHRASES,UNKNOWN
from .benchmark_scope_operator import Native,ASSETS

MODES={'m20':{},'coarse':{'cluster_threshold':.8},'coarse_bias':{'cluster_threshold':.8,'cal_bias_limit':.12}}
def run(seed,width,n,noise,correlation,methods=None):
    rng=np.random.default_rng(seed+width);basis=np.linalg.qr(rng.normal(size=(width,len(PHRASES))))[0].T
    basis[1]=correlation*basis[0]+np.sqrt(1-correlation**2)*basis[1]
    specs={tuple(n.ids(w)):(i,1 if j<2 else -1,1.+.04*(j%2)) for i,words in enumerate(PHRASES) for j,w in enumerate(words)}
    keys=list(specs);unknown=[tuple(n.ids(w)) for w in UNKNOWN];ambiguous=tuple(n.ids('adjust'))
    counter=0
    def generate(key,d):
        nonlocal counter
        counter+=1;b=rng.normal(0,.3,width);eps=rng.normal(0,noise/np.sqrt(width),width)
        return Observation(f'{seed}:{width}:{counter}',key,tuple(map(float,b)),tuple(map(float,b+d+eps)))
    fr=[];cr=[]
    for k,(i,s,m) in specs.items():
        fr.extend(generate(k,s*m*basis[i]) for _ in range(4));cr.extend(generate(k,s*m*basis[i]) for _ in range(4))
    fr.extend(generate(ambiguous,basis[j%2]) for j in range(4));cr.extend(generate(ambiguous,basis[j%2]) for j in range(4))
    fr.extend(generate(unknown[0],np.zeros(width)) for _ in range(4));cr.extend(generate(unknown[0],np.zeros(width)) for _ in range(4))
    rng.shuffle(fr);rng.shuffle(cr)
    expected=lambda ks:sum((specs[k][1]*specs[k][2]*basis[specs[k][0]] for k in ks),np.zeros(width))
    tests=[(k,) for k in keys]+[tuple(keys[int(i)] for i in rng.choice(len(keys),size=j,replace=False)) for j in (2,3,4) for _ in range(48)]
    bad=[(k,) for k in unknown+[ambiguous]]+[(keys[j],unknown[j%len(unknown)]) for j in range(24)]
    rows=defaultdict(list)
    for r in fr:rows[r.key].append(r.delta())
    stats={}
    methods={name:(fit,args) for name,args in MODES.items()} if methods is None else methods
    for name,(method,args) in methods.items():
        model=method(fr,cr,**args);pin=model.digest();err=[];flat=[];good=0;refused=0;bad_accept=0
        m={k:np.mean(v,axis=0) for k,v in rows.items()}
        for ks in tests:
            t=expected(ks);p=model.predict(ks,expected_digest=pin)
            if p.vector is None:refused+=1;continue
            e=float(np.linalg.norm(np.asarray(p.vector)-t));err.append(e);good+=int(e<=.15)
            flat.append(float(np.linalg.norm(sum((m[k] for k in ks),np.zeros(width))-t)))
        for ks in bad:bad_accept+=int(model.predict(ks,expected_digest=pin).vector is not None)
        stats[name]=dict(axes=len(model.axes if hasattr(model,"axes") else model.basis),aliases=len(model.rows if hasattr(model,"rows") else model.aliases),held=len(tests),good=good,wrong=len(err)-good,refused=refused,ood=len(bad),ood_accept=bad_accept,
            median_error=float(np.median(err)) if err else None,flat_same_gate_good=sum(x<=.15 for x in flat))
    return dict(seed=seed,width=width,noise=noise,correlation=correlation,stats=stats)

if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args()
    results=[]
    for seed in (21101,21109,21121):
        n=Native(a.assets,seed)
        for width in (256,512):
            for noise in (.12,.30):
                for correlation in (0.,.88,.97):
                    r=run(seed,width,n,noise,correlation);results.append(r);print(r,flush=True)
        assert n.initial==n.pins()
    a.out.write_text(json.dumps(dict(scope='controlled independent artificial sensor lanes, real GPT2 BPE phrases',assets=ASSETS,panels=results),indent=2,sort_keys=True)+'\n')
