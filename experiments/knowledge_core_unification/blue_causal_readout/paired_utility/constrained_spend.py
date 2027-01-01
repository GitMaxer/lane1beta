"""Safety-minded detached extension: CAL gate preserves simple answers.

Unlike exact-quota allocation, budget is a ceiling; never force low utility.
Fixed-depth control uses same operator and exactly the realized extra budget
on randomized precommitted query order (matching cost, not hidden outcomes).
"""
import json
import numpy as np
from paired_utility import ACTS,COST,case,fit,training,evaluate,stats,outcome,step,observed,ensure_disjoint

def panel(model,cases,threshold,margin_floor,*,fixed_extra=None,seed=19):
    ensure_disjoint(model.fit_sources,{str(c[0]) for c in cases})
    remain=len(cases)
    fixed = None if fixed_extra is None else set(np.random.default_rng(seed).permutation(len(cases))[:fixed_extra])
    rows=[]
    for i,c in enumerate(cases):
        z=c[7].copy();hist=[];a0=outcome(c,z,1)
        for depth in (1,2):
            if remain<=0:break
            x=observed(c,z,tuple(hist))
            a,p,qualified=model.choose(x,depth)
            confidence=float(min(x[7:10]))
            if fixed is not None:
                if i not in fixed or depth!=1:break
            else:
                if not qualified or p<=threshold or confidence>=margin_floor:break
            z=step(c,z,a,depth);hist.append(a);remain-=1
        o=outcome(c,z,len(hist)+1)
        rows.append(dict(complete=int(o.complete),eos=int(o.eos),ticks=o.ticks,cost=o.work,
                         quality=o.quality,net=o.quality-COST*(o.work-1),complex=c[5],refused_choice=0,forced=0))
    return stats(rows)

def calibrate(model,groups):
    candidates=[]
    base=[stats(evaluate(model,g,'single')) for g in groups]
    for threshold in (.0,.05,.1,.15,.2,.3,.4):
        for floor in (.6,1.,1.4,1.8,2.4,3.2,10.):
            a=[panel(model,g,threshold,floor) for g in groups]
            fixed=[panel(model,g,threshold,floor,fixed_extra=x['cost']-len(g),seed=71+j)
                   for j,(g,x) in enumerate(zip(groups,a))]
            if all(x['cost']==f['cost'] and x['simple'][0]>=b['simple'][0]
                   and x['complex'][0]>f['complex'][0] and x['net']>f['net'] and x['complete']>b['complete']
                   for x,f,b in zip(a,fixed,base)):
                candidates.append((sum(x['net']-f['net'] for x,f in zip(a,fixed)),threshold,floor))
    if not candidates:return dict(enabled=False,qualified=0)
    candidates.sort(reverse=True)
    return dict(enabled=True,qualified=len(candidates),threshold=candidates[0][1],floor=candidates[0][2])

def main():
    out=[]
    for w in range(8):
        s=18500+10*w
        ft=[case(s+j,i,'fit') for j in (0,1) for i in range(100)]
        model=fit(list(training(ft)))
        cal=[[case(s+j,i,'cal') for i in range(64)] for j in (2,3)]
        held=[[case(s+j,i,'shift' if i%2 else 'held') for i in range(96)] for j in (4,5)]
        ensure_disjoint({str(c[0]) for g in cal for c in g},{str(c[0]) for g in held for c in g})
        gate=calibrate(model,cal)
        hs=[]
        for j,g in enumerate(held):
            b=stats(evaluate(model,g,'single'))
            a=panel(model,g,gate['threshold'],gate['floor']) if gate['enabled'] else b
            f=panel(model,g,0,0,fixed_extra=a['cost']-len(g),seed=91+j)
            assert a['cost']==f['cost']
            hs.append(dict(single=b,adaptive=a,matched_fixed=f))
        out.append(dict(world=w,gate=gate,held=hs))
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
