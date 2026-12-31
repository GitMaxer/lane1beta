"""M285 same-source novelty-adaptive conformal RMS calibration.
Normalize group-level horizon maximum error by bounded prior novelty
(distance to nearest independent FIT actor groups, scale reference only
from TUNE groups). Same model, calibration, held actors as plain comparator,
no label or held target in query-time radius. Empirical only.
"""
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_grouped_temporal_composition import sequences
from .grouped_derived_field import GroupedDerivedField
from .temporal_forecast_lease import TemporalForecastLease
from .temporal_uncertainty import TemporalUncertaintyLease,CAL_PREDICATES
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..hkb.relation_example import event
from ..global_merge.experience_core import ExperienceCore

def run(seed,seq):
    G=np.asarray([s['group'] for s in seq]);rng=np.random.default_rng(seed);groups=list(rng.permutation(np.unique(G)));n=len(groups);assert n>=45;sets=[groups[:-26],groups[-26:-18],groups[-18:-6],groups[-6:]]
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
    body=KnowledgeBody('kit-temporal-calibration-v1',identities,{k:('prior','future') for k in (predicate,)+CAL_PREDICATES},deep_limit=4096);owner=ExperienceCore(body,'temporal-calibration',scope=scope);pending=tuple(v for _,v in packet_rows);receipts=[]
    for start in range(0,len(pending),256):receipts.extend(x.receipt for x in owner.revise(pending[start:start+256],expected_digest=owner.digest()))
    assert len(receipts)==len(packet_rows);nr=tuple(r for (k,_),r in zip(packet_rows,receipts) if k==predicate);cr=tuple(r for (k,_),r in zip(packet_rows,receipts) if k!=predicate)
    model=GroupedDerivedField(owner,nr,expected_generation=owner.digest(),scope=scope,context=context,predicate=predicate);temporal=TemporalForecastLease(owner,model,expected_generation=owner.digest());plain=TemporalUncertaintyLease(owner,temporal,cr,expected_generation=owner.digest());novelty=TemporalUncertaintyLease(owner,temporal,cr,expected_generation=owner.digest(),novelty_scaling=True);before=owner.snapshot();out={}
    for key,policy in [('plain',plain),('novelty',novelty)]:
        levels={}
        for level in (.8,.9,.95):
            errors=[];coverage=0;available=0;radii=[]
            for i in he:
                z=seq[i]['values'];f=policy.read(owner,z[0],expected_generation=owner.digest(),target_coverage=level);assert f.evidence_kind=='inferred' and not f.execution_permitted;err=max(float(np.sqrt(np.mean((v.state-z[j])**2))) for j,v in enumerate(f.forecast.steps,1));errors.append(err);radius=f.rms_radius
                if radius is not None:available+=1;coverage+=int(err<=radius+1e-14);radii.append(radius)
            levels[str(level)]=dict(mean_radius=float(np.mean(radii)) if radii else None,min_radius=min(radii) if radii else None,max_radius=max(radii) if radii else None,held_groups=len(he),available=available,covered=coverage,max_held_rms=max(errors),mean_held_rms=float(np.mean(errors)))
        out[key]=levels
    assert owner.snapshot() is before
    owner.revise(revocations=(cr[0],),expected_digest=owner.digest());stale=0
    for policy in (plain,novelty):
        try:policy.read(owner,seq[he[0]]['values'][0],expected_generation=owner.digest())
        except ValueError:stale+=1
        else:raise AssertionError('stale uncertainty policy admitted')
    return dict(seed=seed,groups=[len(x) for x in sets],model_receipts=len(nr),calibration_receipts=len(cr),held_sequences=len(he),source_actor_partition_disjoint=True,levels=out,stale_refusals=stale)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rs,manifest=rows(a.assets,a.limit);seq=sequences(rs);panels=[]
    for seed in (285101,285111,285121,285131,285141,285151):
        q=run(seed,seq);panels.append(q);print(q,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual source temporal inference novelty-normalized conformal RMS, identical point forecasts/calibration actor and held set, tune prior scale only, no execution claim',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,total_sequences=len(seq),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
