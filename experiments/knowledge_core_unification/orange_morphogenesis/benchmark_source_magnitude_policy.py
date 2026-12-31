"""M268 actual HKB current-source magnitude policy and source lifecycle.
Compare detached source-only direction/gain exact before and after unrelated
publication, refusal after dependent withdrawal, explicit fresh rebuild.
No device energy or native interpretation claim.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import records
from .benchmark_grouped_derived_field import actual_group_packets
from .grouped_derived_field import GroupedDerivedField
from .derived_field_refresh import refresh_fields
from .source_magnitude_policy import SourceMagnitudePolicy

def run(seed,rs,X,Y,B,G,C):
    owner,mapping,prior,target,fit,cal,held,sets,receipts,qual=actual_group_packets(seed,rs,X,Y,B,G,C);r=tuple(mapping[i] for a in fit+cal for i in a[:2]);other=next(z for z in receipts if z not in r)
    def build(receipt):return GroupedDerivedField(owner,receipt,expected_generation=owner.digest(),scope=qual['scope'],context=qual['context'],predicate=qual['predicate'],adaptive_weight=True)
    def policy(m):return SourceMagnitudePolicy(owner,m,expected_generation=owner.digest())
    model=build(r);p=policy(model);q=prior[held];d=model.predict(owner,q,expected_generation=owner.digest())-q
    f=[p.read(owner,x,expected_generation=owner.digest()) for x in q];norm=np.asarray([z.norm for z in f]);gain=np.asarray([z.gain for z in f]);direction=np.stack([z.direction for z in f]);error=float(np.max(abs(direction*norm[:,None]-d)))
    assert error<1e-12;assert np.max(gain)<=2
    owner.revise(revocations=(other,),expected_digest=owner.digest());refusals=0
    try:p.read(owner,q[0],expected_generation=owner.digest())
    except ValueError:refusals+=1
    else:raise AssertionError('stale magnitude lease accepted')
    (fresh,)=refresh_fields(owner,(model,),expected_generation=owner.digest());assert fresh is not None;new=policy(fresh);g=[new.read(owner,x,expected_generation=owner.digest()) for x in q];assert p.policy_pin==new.policy_pin and p.bound==new.bound
    np.testing.assert_array_equal(np.asarray([z.gain for z in g]),gain);np.testing.assert_array_equal(np.stack([z.direction for z in g]),direction)
    owner.revise(revocations=(r[0],),expected_digest=owner.digest());(refused,)=refresh_fields(owner,(fresh,),expected_generation=owner.digest());assert refused is None;refusals+=1
    try:new.read(owner,q[0],expected_generation=owner.digest())
    except ValueError:refusals+=1
    else:raise AssertionError('retired dependency magnitude accepted')
    rebuilt=build(r[1:]);latest=policy(rebuilt);u=[latest.read(owner,x,expected_generation=owner.digest()) for x in q];assert latest.policy_pin!=p.policy_pin
    return dict(seed=seed,held_windows=len(q),fit_groups=p.fit_groups,fit_rows=p.fit_rows,bound=p.bound,rebuild_bound=latest.bound,mean_gain=float(gain.mean()),gain_saturation=int((gain>=2).sum()),direction_reconstruction_error=error,exact_unrelated_coords=int(direction.size+gain.size),changed_gain_after_rebuild=int(np.count_nonzero(gain!=np.asarray([z.gain for z in u]))),refusals=refusals)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);panels=[]
    for seed in (268101,268111,268121):
        q=run(seed,rs,X,Y,B,G,C);panels.append(q);print(q,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual grouped HKB-derived prospective residual magnitude, FIT group quantile, current source lifecycle and exact unrelated requalification; detached candidate not native activation',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
