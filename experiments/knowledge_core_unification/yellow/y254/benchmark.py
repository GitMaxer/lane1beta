"""Fresh actual HKB evidence cohorts, unseen source groups and distribution shift."""
import json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import LABELS
from .cohort import Coupling
from .test_cohort import fixture,draw,law,AXES
def run():
    rows=[]
    for seed in (21311,21313,21317):
        for width in (256,512):
            for n in (64,128):
                for label,strength,shift in (('independent',0.,0),('correlated',.85,0),('shifted_correlation',.85,1)):
                    rng,b,m,fit,cal,sample,pins=fixture(seed,width,n,strength,shift)
                    c=Coupling.compile(m,fit,cal,*map(LABELS.__getitem__,AXES));assert c is not None
                    count=np.zeros((3,3),int)
                    for x,y in sample[:n]:count[x,y]+=1
                    np.testing.assert_array_equal(c.counts,count)
                    # All held sources are external to M and generated only after certificate issuance.
                    truth=law(strength,shift);held=draw(rng,512,truth);shift_truth=law(strength,(shift+1)%3);ood=draw(rng,512,shift_truth)
                    j=np.array(c.joint);i=np.array(c.independent)
                    def loss(p,s):return float(-np.log(p[s[:,0],s[:,1]]).mean())
                    rows.append(dict(seed=seed,width=width,n=n,condition=label,qualified=c.qualified,
                        fit_count=int(count.sum()),cal_count=c.val_count,held_count=len(held),val_gain=c.val_mean_gain,sign_p=c.sign_p,
                        true_tv_joint=float(np.abs(j-truth).sum()/2),true_tv_independent=float(np.abs(i-truth).sum()/2),
                        held_nll_joint=loss(j,held),held_nll_independent=loss(i,held),
                        shifted_nll_joint=loss(j,ood),shifted_nll_independent=loss(i,ood),
                        withheld_if_unqualified=c.inferred_distribution() is None if not c.qualified else False,
                        memory_generation=m.generation,summary_seal=c._seal,source_pins=sum(len(pins) for _,pins in c.witnesses)))
                    print(seed,width,n,label,c.qualified,flush=True)
    return dict(scope='actual HKB recovered fields + independently attested categorical co-observations; synthetic population, not factual predictions',rows=rows)
if __name__=='__main__':
    import sys
    Path(sys.argv[1]).write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
