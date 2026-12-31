"""M294 one actual new actor observation changes current temporal M.
Initially actor-held: no packet from that actor used in model. After actual
first state transition becomes observed, publish exactly that packet into
isolated owner and refit. Compare same new observed prior with unchanged
model explicitly requalified vs new source model, actual later states only
for audit. Also test unrelated held actor query to quantify collateral drift.
"""
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_grouped_temporal_composition import sequences,temporal_models
from .grouped_derived_field import GroupedDerivedField
from .derived_field_refresh import refresh_fields
from .temporal_forecast_lease import TemporalForecastLease
from ..global_merge.experience_core import ExperienceCore
from ..hkb.contract import LABELS
from ..hkb.relation_example import event

def run(seed,seq):
    owner,models,by_pred,preds,z,q,w,sets,fi,ca,he,receipts=temporal_models(seed,seq,reserve_held_identity=True);template=owner.snapshot();g=owner.digest();r=tuple(by_pred[preds[0]]);old_model=models[preds[0]];scope=old_model._scope[0];context=old_model._scope[1];predicate=old_model._scope[2];rng=np.random.default_rng(seed+294000);ids=[];seen=set()
    for i in rng.permutation(len(he)):
        group=seq[he[i]]['group']
        if group in seen:continue
        seen.add(group);ids.append(i)
    results=[]
    def build(c,receipt):return GroupedDerivedField(c,receipt,expected_generation=c.digest(),scope=scope,context=context,predicate=predicate)
    def enc(v):
        f={};level={}
        for j,z in enumerate(v):
            a=float(z);f[LABELS[j]]=[max(-a,0),1-abs(a),max(a,0)];level[LABELS[j]]=int(np.floor(63*abs(a)))
        return f,level
    for j,i in enumerate(ids):
        c=ExperienceCore.restore(template);before=build(c,r);lease=TemporalForecastLease(c,before,expected_generation=c.digest());s=seq[he[i]];v=s['values'];other=ids[(j+1)%len(ids)];u=seq[he[other]]['values'];unrelated_old=lease.read(c,u[0],expected_generation=c.digest(),horizon=3)
        # Simulated online measurement at elapsed window1: only v[0],v[1]
        # are now observed. Later v[2],v[3] are isolated offline teacher.
        key='motion-'+sha256((s['pin']+':0:1').encode()).hexdigest();a,al=enc(v[0]);b,bl=enc(v[1]);packet=event(key,str(s['group']),key,predicate,'sensor',partition='fit',scope=scope,context=context,time=int(he[i])*4,before=a,after=b,before_levels=al,after_levels=bl)
        new_receipt=c.revise((packet,),expected_digest=c.digest())[0].receipt;stale=0
        try:lease.read(c,v[1],expected_generation=c.digest(),horizon=2)
        except ValueError:stale+=1
        else:raise AssertionError('stale temporal lease')
        (old,)=refresh_fields(c,(before,),expected_generation=c.digest());assert old is not None and old.model_pin==before.model_pin;current=build(c,r+(new_receipt,));assert current.fit_groups==before.fit_groups+1
        old_l=TemporalForecastLease(c,old,expected_generation=c.digest());new_l=TemporalForecastLease(c,current,expected_generation=c.digest());base=old_l.read(c,v[1],expected_generation=c.digest(),horizon=2);new=new_l.read(c,v[1],expected_generation=c.digest(),horizon=2);unrelated_ref=old_l.read(c,u[0],expected_generation=c.digest(),horizon=3);unrelated_new=new_l.read(c,u[0],expected_generation=c.digest(),horizon=3)
        for x,y in zip(unrelated_old.steps,unrelated_ref.steps):np.testing.assert_array_equal(x.state,y.state)
        def err(f,t):return [float(np.mean((x.state-y)**2)) for x,y in zip(f.steps,t)]
        results.append(dict(old=err(base,v[2:]),new=err(new,v[2:]),persistence=[float(np.mean((v[1]-y)**2)) for y in v[2:]],unrelated_old=err(unrelated_ref,u[1:]),unrelated_new=err(unrelated_new,u[1:]),changed_coords=int(sum(np.count_nonzero(a.state!=b.state) for a,b in zip(base.steps,new.steps))),unrelated_changed_coords=int(sum(np.count_nonzero(a.state!=b.state) for a,b in zip(unrelated_ref.steps,unrelated_new.steps))),stale_refusals=stale,actual_new_source_receipts=1,old_fit_groups=before.fit_groups,new_fit_groups=current.fit_groups))
    assert owner.snapshot() is template;return dict(seed=seed,held_actor_cases=len(ids),source_receipts=len(receipts),cases=results,template_unchanged=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rs,manifest=rows(a.assets,a.limit);seq=sequences(rs);panels=[]
    for seed in (294101,294111,294121):
        q=run(seed,seq);panels.append(q);print(q,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual single later-observed actor transition written to HKB, same new observed prior query and current unchanged vs refit model, independent later future and unrelated actor collateral audit',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,total_sequences=len(seq),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
