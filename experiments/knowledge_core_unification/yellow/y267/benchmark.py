import json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import sample
from ..y266.test_gain import fixture
from .controller import choose

def run():
    rows=[]
    for seed in (21591,21593,21597):
        for width in (256,512):
            for curve in (0.,.025,.075):
                rng,u,m,p,cal,act=fixture(seed,width,curve)
                cases=[]
                for i in range(96):
                    q=sample(rng,u);g=tuple(map(float,rng.uniform(.01,.99,8)))
                    a=q.copy();b=q.copy();d=q.copy();desired=q.copy();realized=q.copy();adjust=[];ar=br=dr=False
                    for j,t in enumerate(g):
                        desired=act(desired,t);ng=g[j+1] if j+1<len(g) else None
                        if not ar:
                            _,v=p.read(a,t)
                            if v is None:ar=True
                            else:a=v
                        if not br:
                            r=choose(p,b,t,next_plan=p if ng is not None else None,next_gain=ng,max_deviation=.15)
                            if r.vector is None:br=True
                            else:
                                b=r.vector;realized=act(realized,r.chosen);adjust.append(r.distance)
                        if not dr:
                            # Strong simple comparator: try original then a fixed lower or higher dose.
                            choices=(t,max(0.,t-.15),min(1.,t+.15));v=None
                            for gg in choices:
                                _,yy=p.read(d,gg)
                                if yy is not None and (ng is None or p.read(yy,ng)[1] is not None):v=yy;break
                            if v is None:dr=True
                            else:d=v
                    cases.append(dict(original_completed=not ar,controller_completed=not br,simple_completed=not dr,
                        adjustments=sum(x>1e-10 for x in adjust),max_deviation=max(adjust,default=0.),
                        original_error=None if ar else float(np.linalg.norm(a-desired)),
                        controller_requested_error=None if br else float(np.linalg.norm(b-desired)),
                        controller_realized_error=None if br else float(np.linalg.norm(b-realized)),
                        simple_requested_error=None if dr else float(np.linalg.norm(d-desired))))
                rows.append(dict(seed=seed,width=width,curve=curve,qualified=p.qualified,cases=cases));print(seed,width,curve,flush=True)
    return dict(scope='actual stock anchored M support with explicit alternate programmed gains, synthetic 8-hop trajectories; no native authority',rows=rows)
if __name__=='__main__':
    import sys
    Path(sys.argv[1]).write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
