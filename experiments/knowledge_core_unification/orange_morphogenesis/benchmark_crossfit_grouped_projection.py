"""M275: strict out-of-actor FIT reliability axes; CAL used only rank gate.
Compare CAL-derived axes (double dipping) and FIT crossfit axes on identical
actual grouped HKB data and fixed rank controls. HELD actors disjoint.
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
    owner,mapping,prior,target,fit,cal,held,sets,receipts,qual=actual_group_packets(seed,rs,X,Y,B,G,C);m=GroupedDerivedField(owner,receipts,**qual);p=ReliableGroupedProjection(owner,m,expected_generation=owner.digest(),basis_mode='fit_crossfit');old=ReliableGroupedProjection(owner,m,expected_generation=owner.digest(),basis_mode='cal');q=prior[held];y=target[held];z=m.predict(owner,q,expected_generation=owner.digest());d=z-q;_,rev,cnt=np.unique(G[held],return_inverse=True,return_counts=True);w=1./cnt[rev];R,_=np.linalg.qr(np.random.default_rng(seed+273000).normal(size=(47,47)))
    def score(v):
        e=np.mean((v-y)**2,axis=1);base=np.mean((q-y)**2,axis=1);return dict(group_mse=float(np.average(e,weights=w)),window_mse=float(e.mean()),harm_count=int((e>base+1e-12).sum()),correction_l2sq=float(np.average(np.sum((v-q)**2,axis=1),weights=w)))
    out=dict(prior=score(q),full=score(z),selected=score(p.predict(owner,q,expected_generation=owner.digest())),cal_selected=score(old.predict(owner,q,expected_generation=owner.digest())))
    for k in (4,8,14,24,32):
        out[str(k)]={}
        for name,V in [('reliable',p.basis),('pca',p.pca),('cal_reliable',old.basis),('random',R)]:
            u=V[:,:k];out[str(k)][name]=score(np.clip(q+(d@u)@u.T,-1,1))
    return dict(seed=seed,held_windows=len(held),held_groups=len(sets[2]),actual_receipts=len(receipts),selected_rank=p.rank,cal_selected_rank=old.rank,positive_rank=p.positive_rank,cal_scores=p.cal_scores,arms=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);panels=[]
    for seed in (275101,275111,275121,275131,275141,275151):
        q=run(seed,rs,X,Y,B,G,C);panels.append(q);print(q,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual grouped model source FIT out-of-actor predictive reliability axes, independent CAL rank gate, same model and CAL axes control, HELD all distinct actors per panel',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
