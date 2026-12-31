"""Actual KIT HKB source-only crossfit local risk vs global CAL gain.
Ten overlapping source panels, independent FIT/CAL/HELD actors per panel.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import records
from .benchmark_derived_experience_field import actual_packets
from .local_derived_risk import LocalDerivedRisk

def run(seed,rs,X,Y,B,G,C):
    owner,r,prior,target,fi,ca,he,packet,qual=actual_packets(seed,rs,X,Y,B,G,C);m=LocalDerivedRisk(owner,r,expected_generation=owner.digest(),**qual);q=prior[he];z=target[he];base=m.base.predict(owner,q,expected_generation=owner.digest());global_=m.base.predict_calibrated(owner,q,expected_generation=owner.digest());p,a=m.predict(owner,q,expected_generation=owner.digest());s,b=m.predict(owner,q,expected_generation=owner.digest(),sham=True)
    def metric(x):
        E=np.mean((x-z)**2,axis=1);B=np.mean((q-z)**2,axis=1);return dict(mse=float(E.mean()),harm_count=int((E>B+1e-12).sum()),correction_l2sq=float(np.mean(np.sum((x-q)**2,axis=1))),p95_ratio=float(np.quantile(E/np.maximum(B,1e-12),.95)))
    return dict(seed=seed,fit=len(fi),cal=len(ca),held=len(he),k=m.k,sham_k=m.sham_k,mean_alpha=float(a.mean()),sham_alpha=float(b.mean()),cal_loss=m.cal_loss,sham_loss=m.sham_loss,arms=dict(prior=metric(q),full=metric(base),global_gain=metric(global_),local=metric(p),mispaired_risk=metric(s)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);panels=[]
    for seed in range(258101,258192,10):
        q=run(seed,rs,X,Y,B,G,C);panels.append(q);print(q,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual HKB packet-derived source-only LOAO physical correction local risk; CAL choice among baseline, global and local, matched mispaired residual risk; no native semantics or energy claim',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
