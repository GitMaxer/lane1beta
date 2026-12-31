"""M255 actual source-current batch chart requalification, one owner view.
Overlapping charts have exact source dependencies, not independent samples.
Separate FIT and CAL retirement, full deterministic cold rebuild controls.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import records
from .benchmark_derived_experience_field import actual_packets
from .derived_experience_field import DerivedExperienceField
from .derived_field_refresh import refresh_fields
from ..global_merge.experience_core import ExperienceCore

def run(seed,rs,X,Y,B,G,C):
    owner,r,prior,target,fi,ca,he,packet,qual=actual_packets(seed,rs,X,Y,B,G,C);rng=np.random.default_rng(seed+255001)
    receipts=[tuple(r[i] for i in np.r_[rng.choice(37,25,replace=False),37+rng.choice(13,8,replace=False)]) for _ in range(12)]
    # ensure both affected/unaffected by each fixed retirement via design
    receipts.insert(0,r);receipts=tuple(receipts)
    def build(receipt,core=owner):return DerivedExperienceField(core,receipt,expected_generation=core.digest(),**qual)
    def read(f,core=owner):return f.predict(core,prior[he],expected_generation=core.digest())
    fields=tuple(build(z) for z in receipts);initial=[read(f) for f in fields]
    owner.revise((packet(he[-1],'validate'),),expected_digest=owner.digest());t=time.perf_counter();prepared=refresh_fields(owner,fields,expected_generation=owner.digest());batch=time.perf_counter()-t
    t=time.perf_counter();reconstructed=tuple(build(z) for z in receipts);cold=time.perf_counter()-t;exact=0
    for a,b,q in zip(prepared,reconstructed,initial):
        assert a.model_pin==b.model_pin;np.testing.assert_array_equal(read(a),q);np.testing.assert_array_equal(read(a),read(b));exact+=2*q.size
    # Independent revocation arms from the same post-unrelated owner image;
    # otherwise first revocation might eliminate all CAL-dependent charts.
    parent=owner.snapshot();out=[]
    for name,p in [('fit',r[0]),('cal',r[37])]:
        branch=ExperienceCore.restore(parent);models=tuple(build(z,branch) for z in receipts)
        branch.revise(revocations=(p,),expected_digest=branch.digest());valid=refresh_fields(branch,models,expected_generation=branch.digest())
        survivors=refusals=0;changed=0;preserved=0;reconstructed_models=0;rank_changed=0
        for i,f in enumerate(valid):
            aff=p in receipts[i]
            if aff:
                assert f is None;refusals+=1
                kept=tuple(z for z in receipts[i] if z!=p);new=build(kept,branch);other=ExperienceCore.restore(branch.snapshot());ref=build(kept,other);np.testing.assert_array_equal(read(new,branch),read(ref,other));assert new.model_pin==ref.model_pin
                changed+=int(np.count_nonzero(read(new,branch)!=initial[i]));rank_changed+=int(new.rank!=models[i].rank);reconstructed_models+=1
            else:
                assert f is not None;survivors+=1;np.testing.assert_array_equal(read(f,branch),initial[i]);preserved+=initial[i].size
        out.append(dict(partition=name,affected_refused=refusals,survivors=survivors,exact_surviving_coordinates=preserved,reconstructed_models=reconstructed_models,changed_coordinates=changed,rank_changed=rank_changed))
    return dict(seed=seed,models=len(fields),exact_unrelated_coordinates=exact,batch_seconds=batch,individual_cold_seconds=cold,speedup=cold/batch,withdrawals=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);panels=[]
    for seed in (255101,255111,255121):
        q=run(seed,rs,X,Y,B,G,C);panels.append(q);print(q,flush=True)
    a.out.write_text(json.dumps(dict(scope='real HKB source-derived candidate fields, shared single-view explicit requalification, unrelated and FIT/CAL withdrawal, exact cold reconstruction of remaining sources, no runtime claim',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
