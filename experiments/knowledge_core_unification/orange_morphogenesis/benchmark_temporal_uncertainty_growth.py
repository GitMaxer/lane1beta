"""M283 live growth of temporal uncertainty from new independent source
calibration observations while numerical knowledge model stays unchanged.
Same actor budget/FIT and TUNE model, nested genuine 6->12->20 calibration
actors and fixed independent held actors. Explicit source generation rebind,
no point forecast change; empirical coverage, not execution admission.
"""
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_grouped_temporal_composition import sequences
from .grouped_derived_field import GroupedDerivedField
from .derived_field_refresh import refresh_fields
from .temporal_forecast_lease import TemporalForecastLease
from .temporal_uncertainty import TemporalUncertaintyLease,CAL_PREDICATES
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..hkb.relation_example import event
from ..global_merge.experience_core import ExperienceCore

def run(seed,seq):
    G=np.asarray([s['group'] for s in seq]);rng=np.random.default_rng(seed);groups=list(rng.permutation(np.unique(G)));n=len(groups);assert n>=45;sets=[groups[:-34],groups[-34:-26],groups[-26:-6],groups[-6:]]
    def choose(gs,cap):return [int(i) for g in gs for i in rng.permutation(np.flatnonzero(G==g))[:cap]]
    fi,tu,ca,he=[choose(gs,cap) for gs,cap in zip(sets,(3,3,1,1))];scope='kit-motion-compose';context='equal-duration-075s-window-v1';predicate='next-window';packet_rows=[];identities=['sensor']
    def enc(v):
        f={};level={}
        for j,z in enumerate(v):
            a=float(z);f[LABELS[j]]=[max(-a,0),1-abs(a),max(a,0)];level[LABELS[j]]=int(np.floor(63*abs(a)))
        return f,level
    def add(i,a,b,pred,part):
        r=seq[i];z=r['values'];key='motion-'+sha256((r['pin']+':'+pred+':'+str(a)+':'+str(b)).encode()).hexdigest();identities.append(key);before,bl=enc(z[a]);after,al=enc(z[b]);packet_rows.append((pred,event(key,str(r['group']),key,pred,'sensor',partition=part,scope=scope,context=context,time=int(i)*4+a,before=before,after=after,before_levels=bl,after_levels=al)))
    for part,ids in [('fit',fi),('validate',tu)]:
        for i in ids:
            for a in range(3):add(i,a,a+1,predicate,part)
    for i in ca:
        for j,p in enumerate(CAL_PREDICATES,1):add(i,0,j,p,'validate')
    body=KnowledgeBody('kit-temporal-calibration-v1',identities,{k:('prior','future') for k in (predicate,)+CAL_PREDICATES},deep_limit=4096);owner=ExperienceCore(body,'temporal-calibration',scope=scope)
    observed=tuple(v for k,v in packet_rows if k==predicate);reserve=tuple(v for k,v in packet_rows if k!=predicate);nr=[]
    for start in range(0,len(observed),256):nr.extend(x.receipt for x in owner.revise(observed[start:start+256],expected_digest=owner.digest()))
    nr=tuple(nr);assert len(reserve)==60;model=GroupedDerivedField(owner,nr,expected_generation=owner.digest(),scope=scope,context=context,predicate=predicate);temporal=TemporalForecastLease(owner,model,expected_generation=owner.digest());initial=[temporal.read(owner,seq[i]['values'][0],expected_generation=owner.digest(),horizon=3) for i in he];cr=[];out={};stale=0;exact=0;policy=None
    for ncal in (6,12,20):
        start=len(cr);added=tuple(x.receipt for x in owner.revise(reserve[start:3*ncal],expected_digest=owner.digest()));cr.extend(added);assert len(cr)==3*ncal
        if policy is not None:
            try:policy.read(owner,seq[he[0]]['values'][0],expected_generation=owner.digest())
            except ValueError:stale+=1
            else:raise AssertionError('stale uncertainty policy admitted')
        (fresh,)=refresh_fields(owner,(model,),expected_generation=owner.digest());assert fresh is not None and fresh.model_pin==model.model_pin;model=fresh;temporal=TemporalForecastLease(owner,model,expected_generation=owner.digest());policy=TemporalUncertaintyLease(owner,temporal,tuple(cr),expected_generation=owner.digest());levels={};before=owner.snapshot()
        for level in (.8,.9,.95):
            errors=[];coverage=0;radius=None;available=0
            for i,base in zip(he,initial):
                z=seq[i]['values'];f=policy.read(owner,z[0],expected_generation=owner.digest(),target_coverage=level);assert not f.execution_permitted and f.evidence_kind=='inferred';
                for a,b in zip(f.forecast.steps,base.steps):np.testing.assert_array_equal(a.state,b.state);exact+=a.state.size
                err=max(float(np.sqrt(np.mean((v.state-z[j])**2))) for j,v in enumerate(f.forecast.steps,1));errors.append(err);radius=f.rms_radius
                if radius is not None:available+=1;coverage+=int(err<=radius+1e-14)
            levels[str(level)]=dict(radius=radius,held_groups=len(he),available=available,covered=coverage,max_held_rms=max(errors),mean_held_rms=float(np.mean(errors)))
        assert owner.snapshot() is before;out[str(ncal)]=levels
    return dict(seed=seed,groups=[len(x) for x in sets],model_receipts=len(nr),calibration_receipts=len(cr),held_sequences=len(he),source_actor_partition_disjoint=True,levels=out,stale_refusals=stale,exact_forecast_coordinates=exact)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rs,manifest=rows(a.assets,a.limit);seq=sequences(rs);panels=[]
    for seed in (283101,283111,283121,283131,283141,283151):
        q=run(seed,seq);panels.append(q);print(q,flush=True)
    a.out.write_text(json.dumps(dict(scope='staged source acquisition of independent 6/12/20 calibration groups, exact same current point forecast, stale confidence refusal and finite-sample availability; inferred only, empirical coverage',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,total_sequences=len(seq),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
