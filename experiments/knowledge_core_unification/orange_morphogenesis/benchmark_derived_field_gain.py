"""M257 source-only bounded packet-derived calibration gain. Does it
actually beat no gain on fresh actual actor partitions? CAL reused for
ridge/rank/gain selection, all held excluded from fit and selection.
Source-current model view, not a fact or physical-energy claim.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import records
from .benchmark_derived_experience_field import actual_packets
from .derived_experience_field import DerivedExperienceField

def run(seed,rs,X,Y,B,G,C):
    owner,r,prior,target,fi,ca,he,packet,qual=actual_packets(seed,rs,X,Y,B,G,C);model=DerivedExperienceField(owner,r,expected_generation=owner.digest(),**qual)
    q=prior[he];z=target[he];p=model.predict(owner,q,expected_generation=owner.digest());g=model.predict_calibrated(owner,q,expected_generation=owner.digest());
    def metric(x):
        E=np.mean((x-z)**2,axis=1);B=np.mean((q-z)**2,axis=1);delta=np.sum((x-q)**2,axis=1)
        return dict(mse=float(E.mean()),harm_count=int((E>B+1e-12).sum()),correction_l2sq=float(delta.mean()),p95_ratio=float(np.quantile(E/np.maximum(B,1e-12),.95)))
    return dict(seed=seed,fit=len(fi),cal=len(ca),held=len(he),gain=model.calibrated_gain,cal_mse=model.cal_loss,cal_gain_mse=model.calibrated_loss,arms=dict(prior=metric(q),full=metric(p),calibrated=metric(g)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);panels=[]
    for seed in range(257101,257192,10):
        q=run(seed,rs,X,Y,B,G,C);panels.append(q);print(q,flush=True)
    a.out.write_text(json.dumps(dict(scope='CAL-only scalar gate on HKB-derived bounded physical correction; actual source actor split, overlap across panels, held excluded from fit, no native physical energy or semantics',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
