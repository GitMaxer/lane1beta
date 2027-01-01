"""Declared sensor uncertainty from independent reference-only measurements.
No source database, candidate identities, true cue answers or held outcomes.
"""
import json
from pathlib import Path
import numpy as np
from .world import references
def measure():
    rng=np.random.default_rng(23519);out={}
    for shift,label in ((False,'ordinary'),(True,'shifted')):
        samples=[];scatter=[]
        for j in range(64):
            dl=int(rng.integers(-14,15));dp=rng.normal(0,.045,3);dp-=dp.mean()
            r=references(rng,dl,dp,'good',shift);samples.append(r)
            a=np.asarray(r);d=a[:,1]-a[:,0];scatter.append(float(np.max(np.median(np.abs(d-np.median(d,axis=0)),axis=0))))
        # Conservative percentile of measured reference repeatability, scaled
        # by two to reflect repeat-to-query transfer. Not a calibrated
        # probability of geometry error or statistical correctness.
        out[label]=dict(samples=samples,scatter=scatter,uncertainty=float(min(.2,2*np.percentile(scatter,90))))
    return out
if __name__=='__main__':Path(__file__).with_name('width_uncertainty.json').write_text(json.dumps(measure(),indent=2)+'\n')
