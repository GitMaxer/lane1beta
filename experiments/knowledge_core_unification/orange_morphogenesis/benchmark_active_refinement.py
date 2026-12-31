"""M38 budgeted active source acquisition: use independent risk ledger to pick
2 uncertain local charts; compare random allocation and oracle noise ranking
(diagnostic only), all arms same observation budget; raw refinement atomic.
Simulator provides fresh before/after evidence for selected known action, not
answer labels. Held metric only evaluator, not used to select or accept.
"""
from pathlib import Path
import argparse,json
from collections import defaultdict
import numpy as np
from .local_chart_revision import LocalChartOwner
from .revision_intervention import Pair
from .intervention_geometry import Observation
from .composition_risk import RiskLedger
from .refine_local_chart import refine
from .benchmark_intervention_geometry import PHRASES
from .benchmark_scope_operator import Native,ASSETS

def run(seed,width,n,size_aware=False):
    rng=np.random.default_rng(seed+width);qrng=np.random.default_rng(seed+width+38001);basis=np.linalg.qr(rng.normal(size=(width,6)))[0].T;basis[3]=.97*basis[0]+np.sqrt(1-.97**2)*basis[3];basis[4]=.88*basis[1]+np.sqrt(1-.88**2)*basis[4]
    noises=np.array([.05,.12,.30,.30,.10,.20]);rng.shuffle(noises);specs={tuple(n.ids(w)):(i,1 if j<2 else -1,1.+.04*(j%2)) for i,words in enumerate(PHRASES) for j,w in enumerate(words)};counter=0
    def generate(i,d,key=None,kind='m'):
        nonlocal counter
        counter+=1;b=rng.normal(0,.3,width);eps=rng.normal(0,noises[i]/np.sqrt(width),width);g=f'{kind}:{counter}';before=tuple(map(float,b));after=tuple(map(float,b+d+eps));return Pair(g,before,after) if key is None else Observation(g,key,before,after)
    def source(i,count,key=None,s=1,m=1.,kind='m'):return [generate(i,s*m*basis[i],key,kind) for _ in range(count)]
    owner=LocalChartOwner(width)
    for i in range(6):
        f=[r for s in (-1,1) for r in source(i,8,s=s)];c=[r for s in (-1,1) for r in source(i,4,s=s)];rng.shuffle(f);rng.shuffle(c);owner=owner.acquire(f,c,expected_digest=owner.digest())
        for k,(j,s,m) in specs.items():
            if i==j:owner=owner.bind(k,source(i,8,k,s,m),source(i,8,k,s,m),expected_digest=owner.digest())
    # Match exact acquisition budget only for panels with full initial source
    # qualification. Refusals retained as separate negative outcomes.
    if len(owner.active_aliases())!=24 or len(owner.active_axes())!=6:return dict(seed=seed,width=width,qualified=False,aliases=len(owner.active_aliases()),axes=len(owner.active_axes()))
    pin=owner.digest();ledger=RiskLedger.start(owner,expected_owner=pin);keys=list(specs)
    for k,(i,s,m) in specs.items():ledger=ledger.add(owner,k,source(i,16,k,s,m,kind='uq'),expected_owner=pin,expected_ledger=ledger.digest())
    aid_by_key={a.key:a.axis for a in owner.active_aliases()};axis_groups=defaultdict(list)
    for k,a in aid_by_key.items():axis_groups[a].append(k)
    assert all(len(v)==4 for v in axis_groups.values());axis_ids=list(axis_groups)
    risks={a:float(np.mean([ledger.measure(owner,(k,),expected_owner=pin,expected_ledger=ledger.digest())['pair'] for k in ks])) for a,ks in axis_groups.items()}
    active=sorted(axis_ids,key=lambda a:-risks[a])[:2];random=[axis_ids[int(i)] for i in qrng.choice(len(axis_ids),2,replace=False)];oracle=sorted(axis_ids,key=lambda a:-noises[specs[axis_groups[a][0]][0]])[:2]
    # Potential additional sensor observations generated independently per axis.
    # Neither candidate ranking nor refinement sees unselected groups or held
    # expected directions. Identical budget per attempted selected chart.
    proposal={}
    for a,ks in axis_groups.items():
        i=specs[ks[0]][0];f=[r for s in (-1,1) for r in source(i,32,s=s,kind='extra')];c=[r for s in (-1,1) for r in source(i,16,s=s,kind='extra')];rng.shuffle(f);rng.shuffle(c);b=tuple((k,tuple(source(i,16,k,s,m,kind='extra')),tuple(source(i,16,k,s,m,kind='extra'))) for k in ks for j,s,m in (specs[k],));proposal[a]=(f,c,b)
    queries=[(k,) for k in keys]+[tuple(keys[int(i)] for i in qrng.integers(len(keys),size=j)) for j in (2,3,8) for _ in range(40)]
    def evaluate(o):
        p=o.digest();good=wrong=refused=0;err=[]
        for ks in queries:
            r=o.predict(ks,expected_digest=p);truth=sum((specs[k][1]*specs[k][2]*basis[specs[k][0]] for k in ks),np.zeros(width))
            if r.vector is None:refused+=1;continue
            v=float(np.linalg.norm(np.asarray(r.vector)-truth));err.append(v);good+=int(v<=.15);wrong+=int(v>.15)
        return dict(good=good,wrong=wrong,refused=refused,mean_error=float(np.mean(err)),max_error=max(err))
    result={'baseline':evaluate(owner)}
    modes=(('active',active),('random',random),('oracle_noise',oracle))+((('active_size',active),) if size_aware else ())
    for mode,selected in modes:
        o=owner;updated=[];status=[]
        for a in selected:
            f,c,b=proposal[a];o,reason=refine(o,a,f,c,b,expected_digest=o.digest(),spectral_mode="size_aware" if mode=="active_size" else "fixed");status.append(reason)
            if reason=='refined':updated.extend(axis_groups[a])
        p=o.digest();protected=sum(owner.predict((k,),expected_digest=pin)==o.predict((k,),expected_digest=p) for k in keys if k not in updated)
        newledger=ledger.refresh(owner,o,expected_old=pin,expected_new=p,expected_ledger=ledger.digest());assert len(newledger.records)==24-len(updated)
        result[mode]=dict(**evaluate(o),attempted=2,used_observations=2*(64+32+4*32),accepted=len(updated)//4,protected_exact=protected,cal_protected=len(newledger.records),selected_noise=[float(noises[specs[axis_groups[a][0]][0]]) for a in selected],selected_risk=[risks[a] for a in selected],reasons=status)
    extra={}
    if size_aware:
        from .refine_local_chart import spectral_limit
        a=aid_by_key[keys[0]];ks=axis_groups[a];i=specs[ks[0]][0];other=3 if i==0 else 0
        mf=[r for j in (i,other) for s in (-1,1) for r in source(j,16,s=s,kind='mixed')];mc=[r for j in (i,other) for s in (-1,1) for r in source(j,8,s=s,kind='mixed')]
        b=tuple((k,tuple(source(i,16,k,s,m,kind='mixed-alias')),tuple(source(i,16,k,s,m,kind='mixed-alias'))) for k in ks for j,s,m in (specs[k],));negative={}
        for mode in ('fixed','size_aware'):
            bad,reason=refine(owner,a,mf,mc,b,expected_digest=pin,spectral_mode=mode);negative[mode]=dict(accepted=reason=='refined',reason=reason,unchanged=bad.digest()==pin)
        extra=dict(mixed_negative=negative,spectral_limit64=spectral_limit(64,width),spectral_limit32=spectral_limit(32,width))
    return dict(seed=seed,width=width,qualified=True,noises=list(map(float,noises)),held=len(queries),modes=result,**extra)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in (38101,38109,38121,38131,38141,38151):
        n=Native(a.assets,seed)
        for width in (256,512):
            r=run(seed,width,n);rows.append(r);print(r,flush=True)
        assert n.initial==n.pins()
    a.out.write_text(json.dumps(dict(scope='controlled raw sensor active acquisition two local charts, same budget, ordinal risk and atomic requalification',assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
