"""Wave18F2: evidence-weighted conditional factor mixing, bounded candidate.

A predictive mixture, not a fractional observation or a new factual owner.
Within each learned chart, independently witnessed TUNE chooses continuous
weights over local, pool and fixed-shrink conditional distributions. Weights
are part of the issued model digest; exact source support remains local. The
GUARD, HELD split and strict qualification are unchanged.
"""
from dataclasses import dataclass
import numpy as np
from . import charts
from .charts import Factor,MODES,_factors,_log,require
@dataclass(frozen=True)
class Mix(Factor):
    # mode is an immutable tuple, serialized by Model.digest, not hidden state.
    def conditional(self,alpha=1.):
        require(type(self.mode)is tuple and self.mode[0]=='evidence_mixture'and len(self.mode)==4,'sealed mixture weights')
        w=np.asarray(self.mode[1:],float);require(np.isfinite(w).all()and np.min(w)>=0 and abs(w.sum()-1)<1e-10,'normalized evidence weights')
        return sum(float(a)*Factor(self.axes,self.separator,self.pool,self.local,m).conditional(alpha)for a,m in zip(w,MODES))

def mixture(x,pool,st,tune,*,temperature=4.):
    require(temperature in (1.,4.),'predeclared mode temperature')
    opts={m:_factors(x,pool,st,m)for m in MODES};out=[]
    for j in range(len(st)):
        logw=np.asarray([float(_log(opts[m][j],tune).sum())/temperature for m in MODES]);w=np.exp(logw-logw.max());w/=w.sum()
        f=opts['local'][j];out.append(Mix(f.axes,f.separator,f.pool,f.local,('evidence_mixture',*map(float,w))))
    return tuple(out)

def run(seed,kind,temperature):
    from .benchmark import run as experiment
    old=charts._adaptive
    charts._adaptive=lambda x,pool,st,tune:mixture(x,pool,st,tune,temperature=temperature)
    try:r=experiment(seed,kind);r['mixture_temperature']=temperature;return r
    finally:charts._adaptive=old

if __name__=='__main__':
    import argparse,json
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    # Fresh independent panel; no repetition of Wave18F selection seeds.
    for seed in (15149,15161,15173,15187,15193,15217):
        for kind in ('shared','shift','partial','null'):
            for temp in (1.,4.):
                r=run(seed,kind,temp);rows.append(r);a.out.write_text(json.dumps(rows,indent=2));print(seed,kind,temp,r['charts_qualified'],r['held_diagnostic']['adaptive']['nll'],flush=True)
