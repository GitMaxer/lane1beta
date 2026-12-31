import json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import sample
from .test_gain import fixture
def run():
    rows=[]
    for seed in (21571,21573,21577):
        for width in (256,512):
            for curve in (0.,.025,.075,.8):
                rng,u,m,p,cal,act=fixture(seed,width,curve)
                results=[]
                for i in range(64):
                    q=sample(rng,u);g=tuple(map(float,rng.uniform(.01,.99,8)))
                    a=q.copy();b=q.copy();z=q.copy();o=q.copy();r0=r1=r2=False
                    for t in g:
                        z=act(z,t)
                        if not r0:
                            _,v=p.read(a,t)
                            if v is None:r0=True
                            else:a=v
                        if not r1:
                            k=min(p.knots,key=lambda x:abs(x[0]-t))[1]
                            rr=m.read(b,'ctx',k)
                            if rr.vector is None:r1=True
                            else:b=rr.vector
                        if not r2:
                            _,v=p._predict(o,t)
                            if v is None:r2=True
                            else:o=v
                    results.append(dict(gains=g,candidate=None if r0 else float(np.linalg.norm(a-z)),
                                        nearest=None if r1 else float(np.linalg.norm(b-z)),
                                        ungated=None if r2 else float(np.linalg.norm(o-z))))
                rows.append(dict(seed=seed,width=width,curve=curve,qualified=p.qualified,metrics=p.metrics,results=results))
                print(seed,width,curve,p.qualified,flush=True)
    return dict(scope='actual stock residual M anchored gain roles; fixed Theta synthetic controlled dynamic 8-hop law, no native authority',rows=rows)
if __name__=='__main__':
    import sys
    Path(sys.argv[1]).write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
