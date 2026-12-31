"""Actual same-owner target-regime co-observation calibration and withheld patterns."""
import json
from pathlib import Path
import numpy as np
from ..y255.transport import propose
from .qualify import Calibrated
from .test_qualify import fixture
def run():
    rows=[]
    for seed in (21361,21363,21367):
        for width in (256,512):
            for mode in ('stable','shifted','mixed'):
                body,base,regimes,held,truths=fixture(seed,width,mode)
                assert base is not None and base.qualified
                c=Calibrated.compile(base,regimes);assert c is not None
                cases=[]
                for key,(p,q,true,adverse) in zip(held,truths,strict=True):
                    raw=propose(base,key,assume_invariant_association=True);r=c.predict(key);ind=np.outer(p,q)
                    assert raw.distribution is not None
                    x=np.array(raw.distribution)
                    target=adverse if mode=='shifted' or (mode=='mixed' and len(cases)%2==1) else true
                    out=dict(status=r.status,raw_tv=float(np.abs(x-target).sum()/2),ind_tv=float(np.abs(ind-target).sum()/2),
                             invariant_tv=float(np.abs(x-true).sum()/2),adverse_tv=float(np.abs(x-adverse).sum()/2))
                    if r.distribution is not None:
                        a=np.array(r.distribution);np.testing.assert_allclose(a,x,atol=1e-14,rtol=0.)
                        out['calibrated_tv']=float(np.abs(a-target).sum()/2)
                        out['undetected_hidden_shift_tv']=float(np.abs(a-adverse).sum()/2)
                    cases.append(out)
                rows.append(dict(seed=seed,width=width,mode=mode,qualified=c.qualified,mean_gain=c.mean,regime_gains=c.means,
                                 sign_p=c.sign_p,cal_entities=c.n,source_pins=sum(len(v) for _,v in c.witnesses),cases=cases))
                print(seed,width,mode,c.qualified,flush=True)
    return dict(scope='actual typed source calibration; synthetic association regimes; no factual or native authority',rows=rows)
if __name__=='__main__':
    import sys
    Path(sys.argv[1]).write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
