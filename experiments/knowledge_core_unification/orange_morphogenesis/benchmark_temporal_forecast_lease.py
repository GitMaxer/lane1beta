"""M280 actual temporal composition lease, source validity and replay.
Same actual source observations as M278. Chain 3 inferred steps, exact
replay, unrelated/direct-horizon packet revocation leaves one-step state
model unchanged after explicit requalification; actual dependent packet
revocation refuses old chain and requires refit. No inferred source writes.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_grouped_temporal_composition import sequences,temporal_models
from .temporal_forecast_lease import TemporalForecastLease
from .grouped_derived_field import GroupedDerivedField
from .derived_field_refresh import refresh_fields

def run(seed,seq):
    owner,models,by_pred,preds,z,q,w,sets,fi,ca,he,receipts=temporal_models(seed,seq);model=models[preds[0]];lease=TemporalForecastLease(owner,model,expected_generation=owner.digest());initial=owner.snapshot();frames=[lease.read(owner,x,expected_generation=owner.digest(),horizon=3) for x in q];assert all(not f.execution_permitted and f.evidence_kind=='inferred' and all(s.kind=='inferred' for s in f.steps) for f in frames);assert owner.snapshot() is initial
    for a,f in zip(q,frames):assert lease.verify(owner,a,f,expected_generation=owner.digest())
    owner.revise(revocations=(by_pred[preds[1]][0],),expected_digest=owner.digest());stale=0
    try:lease.read(owner,q[0],expected_generation=owner.digest(),horizon=3)
    except ValueError:stale+=1
    else:raise AssertionError('stale temporal lease')
    (fresh,)=refresh_fields(owner,(model,),expected_generation=owner.digest());assert fresh is not None;again=TemporalForecastLease(owner,fresh,expected_generation=owner.digest());current=[again.read(owner,x,expected_generation=owner.digest(),horizon=3) for x in q];exact=0
    for a,b in zip(frames,current):
        assert a.model_pin==b.model_pin and a.generation!=b.generation
        for x,y in zip(a.steps,b.steps):np.testing.assert_array_equal(x.state,y.state);assert x.chain_sha256!=y.chain_sha256;exact+=x.state.size
    dep=by_pred[preds[0]][0];owner.revise(revocations=(dep,),expected_digest=owner.digest());(refused,)=refresh_fields(owner,(fresh,),expected_generation=owner.digest());assert refused is None;stale+=1
    try:again.read(owner,q[0],expected_generation=owner.digest(),horizon=3)
    except ValueError:stale+=1
    else:raise AssertionError('retired temporal lease accepted')
    rebuilt=GroupedDerivedField(owner,tuple(x for x in by_pred[preds[0]] if x!=dep),expected_generation=owner.digest(),scope='kit-motion-compose',context='equal-duration-075s-window-v1',predicate=preds[0]);new=TemporalForecastLease(owner,rebuilt,expected_generation=owner.digest());updated=[new.read(owner,x,expected_generation=owner.digest(),horizon=3) for x in q];changed=sum(int(np.count_nonzero(a.steps[j].state!=b.steps[j].state)) for a,b in zip(current,updated) for j in range(3));assert rebuilt.model_pin!=fresh.model_pin
    return dict(seed=seed,held_sequences=len(q),forecast_steps=3*len(q),verified_steps=3*len(q),exact_unrelated_coords=exact,changed_after_dependent_rebuild=changed,stale_refusals=stale,original_source_snapshot_unchanged_during_read=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rs,manifest=rows(a.assets,a.limit);seq=sequences(rs);panels=[]
    for seed in (280101,280111,280121):
        q=run(seed,seq);panels.append(q);print(q,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual grouped HKB temporal one-step composition, inferred-only chain and current receipt validity, independent replay and source withdrawal; no native output claim',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,total_sequences=len(seq),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
