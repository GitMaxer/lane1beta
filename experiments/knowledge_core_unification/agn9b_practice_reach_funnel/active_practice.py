"""FIT-only phase scheduling from witnessed, physically consistent role events.
No future noise, labels, CAL/HELD samples, or changes to physiological state.
A mandatory final phase matches actual history cost; practice uses new fields.
"""
import numpy as np
from pair_local import observed

def phase_evidence(pairs, phases):
    result={int(p):{} for p in phases}
    for pair in pairs:
        ph=int(pair['phase'])
        if ph not in result:raise ValueError('not a FIT phase')
        for z,(a,b) in pair['zones'].items():
            teacher,_,_=observed(a,b)
            for cell in np.flatnonzero(teacher):
                key=(int(z),int(cell),int(np.sign(teacher[cell])))
                result[ph][key]=result[ph].get(key,0)+1
    return result

def choose(evidence,k,seed):
    phases=sorted(evidence)
    if not 1<=k<=len(phases):raise ValueError('budget')
    last=phases[-1];chosen=[last];covered=set(evidence[last])
    while len(chosen)<k:
        def score(p):
            x=evidence[p]
            return len(set(x)-covered),sum(x.values()),-p
        p=max((p for p in phases if p not in chosen),key=score)
        chosen.append(p);covered.update(evidence[p])
    rng=np.random.default_rng(seed)
    fixed=[phases[i] for i in np.linspace(0,len(phases)-1,k,dtype=int)]
    if k==1:fixed=[last]
    random=sorted(rng.choice(phases[:-1],k-1,replace=False).tolist()+[last])
    return dict(active=tuple(sorted(chosen)),fixed=tuple(fixed),random=tuple(random))

def report(evidence):
    return {str(p):dict(events=sum(x.values()),unique=len(x),zones=len({k[0] for k in x})) for p,x in evidence.items()}
