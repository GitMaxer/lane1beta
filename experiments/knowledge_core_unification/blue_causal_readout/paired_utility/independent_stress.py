"""Fresh detached panel: fixed-depth random action and diagnostic shift."""
import json
import numpy as np
from paired_utility import ACTS,COST,case,fit,training,calibrate,evaluate,stats,outcome,step,ensure_disjoint

def random_fixed(cases):
    out=[]
    for c in cases:
        act=int(np.random.default_rng(c[0]*100000+c[1]).integers(len(ACTS)))
        o=outcome(c,step(c,c[7],act,1),2)
        out.append(dict(complete=int(o.complete),eos=int(o.eos),cost=2,ticks=2,
                        quality=o.quality,net=o.quality-COST,complex=c[5],refused_choice=0,forced=0))
    return stats(out)

def rotated(c):
    # Shift observables only, not the physical truth or available action effects.
    return (*c[:6], np.roll(c[6],3), c[7])

def run():
    result=[]
    for world in range(8):
        s=18300+10*world
        model=fit(list(training([case(s+j,i,'fit') for j in (0,1) for i in range(100)])))
        cal=[[case(s+j,i,'cal') for i in range(64)] for j in (2,3)]
        gate=calibrate(model,cal)
        held=[[case(s+j,i,'shift' if i%2 else 'held') for i in range(96)] for j in (4,5)]
        ensure_disjoint(gate['cal_sources'],{str(c[0]) for g in held for c in g})
        def panel(groups):
            return {a:stats([x for g in groups for x in evaluate(model,g,a,gate['threshold'] if gate['enabled'] else .1)])
                    for a in ('single','reread','fixed','adaptive','sham')}
        nominal=panel(held)
        shifted=panel([[rotated(c) for c in g] for g in held])
        random=random_fixed([c for g in held for c in g])
        result.append(dict(world=world,gate=gate,nominal=nominal,rotated_observables=shifted,random_fixed2=random))
    return result
if __name__=='__main__':print(json.dumps(run(),indent=2))
