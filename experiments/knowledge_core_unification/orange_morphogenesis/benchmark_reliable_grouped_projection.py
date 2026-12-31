"""M273 independent actor HELD tests of CAL-selected reliable projection.
Same grouped HKB receipts, actual forecasts, equal rank PCA/random controls.
CAL rank gate has explicit loss budget, no HELD selection. Numeric evidence
only; no hardware energy or native language claim.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import records
from .benchmark_grouped_derived_field import actual_group_packets
from .grouped_derived_field import GroupedDerivedField
from .reliable_grouped_projection import ReliableGroupedProjection

def run(seed,rs,X,Y,B,G,C):
    owner,mapping,prior,target,fit,cal,held,sets,receipts,qual=actual_group_packets(seed,rs,X,Y,B,G,C);m=GroupedDerivedField(owner,receipts,**qual);p=ReliableGroupedProjection(owner,m,expected_generation=owner.digest());q=prior[held];y=target[held];z=m.predict(owner,q,expected_generation=owner.digest());d=z-q;_,rev,cnt=np.unique(G[held],return_inverse=True,return_counts=True);w=1./cnt[rev];R,_=np.linalg.qr(np.random.default_rng(seed+273000).normal(size=(47,47)))
    def score(v):
        e=np.mean((v-y)**2,axis=1);base=np.mean((q-y)**2,axis=1);return dict(group_mse=float(np.average(e,weights=w)),window_mse=float(e.mean()),harm_count=int((e>base+1e-12).sum()),correction_l2sq=float(np.average(np.sum((v-q)**2,axis=1),weights=w)))
    out=dict(prior=score(q),full=score(z),selected=score(p.predict(owner,q,expected_generation=owner.digest())))
    for k in (4,8,14,24,32):
        out[str(k)]={}
        for name,V in [('reliable',p.basis),('pca',p.pca),('random',R)]:
            u=V[:,:k];out[str(k)][name]=score(np.clip(q+(d@u)@u.T,-1,1))
    return dict(seed=seed,held_windows=len(held),held_groups=len(sets[2]),actual_receipts=len(receipts),selected_rank=p.rank,positive_rank=p.positive_rank,cal_scores=p.cal_scores,arms=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);panels=[]
    for seed in (273101,273111,273121,273131,273141,273151):
        q=run(seed,rs,X,Y,B,G,C);panels.append(q);print(q,flush=True)
    a.out.write_text(json.dumps(dict(scope='grouped HKB source forecast reliable projection derived only from actual CAL packets, held actor independent, CAL rank gate plus equal rank PCA/random; numeric prediction and correction norm only',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
