"""M267: source-current batch refresh for actor-grouped adaptive fields.
Use actual repeated KIT windows in HKB; qualify multiple overlapping charts
only against current exact receipts, no re-fit on unrelated publication.
Separate FIT/CAL revocation arms, exact cold fresh controls; no new truth
owner and no runtime performance claim.
"""
import argparse,json,time
from pathlib import Path
from hashlib import sha256
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import records
from .benchmark_grouped_derived_field import actual_group_packets
from .grouped_derived_field import GroupedDerivedField
from .derived_field_refresh import refresh_fields
from ..global_merge.experience_core import ExperienceCore

def run(seed,rs,X,Y,B,G,C):
    owner,mapping,prior,target,fit,cal,held,sets,receipts,qual=actual_group_packets(seed,rs,X,Y,B,G,C);rng=np.random.default_rng(seed+267000)
    # Distinct local charts share actor groups but different actual source
    # windows. Predeclare subset without looking at outcomes.
    configs=[]
    for _ in range(8):
        a=rng.choice(len(fit),25,replace=False);b=rng.choice(len(cal),8,replace=False);configs.append(tuple(mapping[i] for j in a for i in fit[j][:3])+tuple(mapping[i] for j in b for i in cal[j][:3]))
    # Full chart also included. Held array only for prediction audit.
    configs.insert(0,tuple(receipts));configs=tuple(configs)
    def make(core,rec):return GroupedDerivedField(core,rec,expected_generation=core.digest(),scope=qual['scope'],context=qual['context'],predicate=qual['predicate'],adaptive_weight=True)
    def read(core,m):return m.predict(core,prior[held],expected_generation=core.digest())
    models=tuple(make(owner,r) for r in configs);preds=[read(owner,m) for m in models]
    # An exactly repeated existing packet is not an unrelated *publication*.
    # Withdraw one real packet that does not affect a selected chart subset,
    # then compare impacted and surviving charts independently.
    parent=owner.snapshot();out=[]
    for part,dep in [('fit',mapping[fit[0][0]]),('cal',mapping[cal[0][0]])]:
        branch=ExperienceCore.restore(parent);orig=tuple(make(branch,r) for r in configs);branch.revise(revocations=(dep,),expected_digest=branch.digest());t=time.perf_counter();new=refresh_fields(branch,orig,expected_generation=branch.digest());batch=time.perf_counter()-t
        survivors=refusals=exact=0;t=time.perf_counter()
        for i,m in enumerate(new):
            if dep in configs[i]:assert m is None;refusals+=1;continue
            assert m is not None;survivors+=1;fresh=make(branch,configs[i]);assert m.model_pin==fresh.model_pin;np.testing.assert_array_equal(read(branch,m),preds[i]);np.testing.assert_array_equal(read(branch,m),read(branch,fresh));exact+=2*preds[i].size
        cold=time.perf_counter()-t  # includes exact prediction audit; not pure rebuild timing
        out.append(dict(partition=part,refusals=refusals,survivors=survivors,exact_coordinates=exact,batch_seconds=batch,cold_compare_seconds=cold))
    return dict(seed=seed,models=len(configs),held_windows=len(held),actual_receipts=len(receipts),arms=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);panels=[]
    for seed in (267101,267111,267121):
        q=run(seed,rs,X,Y,B,G,C);panels.append(q);print(q,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual HKB grouped adaptive charts, independent FIT/CAL withdrawal arms, exact survivor qualification and cold comparison, no whole-runtime claim',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
