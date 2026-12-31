"""M300 actual KIT incremental independent observation vs full grouped refit.
Source publication costs excluded equally. Same current HKB receipt set and
CAL hyperparameter grid. Different arithmetic (eigen vs SVD): numerical
comparison, not bit-identical identity or a replacement for existing leases.
"""
import argparse,json,time
from hashlib import sha256
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_grouped_temporal_composition import sequences,temporal_models
from .grouped_derived_field import GroupedDerivedField
from .incremental_grouped_statistics import IncrementalGroupedStatistics
from ..hkb.contract import LABELS
from ..hkb.relation_example import event

def run(seed,seq):
    owner,models,by_pred,preds,z,q,w,sets,fi,ca,he,receipts=temporal_models(seed,seq,build_models=False,reserve_held_identity=True);scope='kit-motion-compose';context='equal-duration-075s-window-v1';predicate=preds[0];kw=dict(scope=scope,context=context,predicate=predicate);r=tuple(by_pred[predicate]);g=owner.digest();start=time.perf_counter();m=IncrementalGroupedStatistics(owner,r,expected_generation=g,**kw);init_prepared=time.perf_counter()-start;start=time.perf_counter();full=GroupedDerivedField(owner,r,expected_generation=g,**kw);init_full=time.perf_counter()-start;args=dict(expected_generation=g);before=float(np.max(abs(m.predict(owner,q,**args)-full.predict(owner,q,**args))));rng=np.random.default_rng(seed+300000);ids=[];seen=set()
    for i in rng.permutation(len(he)):
        group=seq[he[i]]['group']
        if group not in seen:seen.add(group);ids.append(i)
    def enc(v):
        f={};level={}
        for j,z1 in enumerate(v):
            a=float(z1);f[LABELS[j]]=[max(-a,0),1-abs(a),max(a,0)];level[LABELS[j]]=int(np.floor(63*abs(a)))
        return f,level
    cases=[]
    for i in ids:
        s=seq[he[i]];v=s['values'];key='motion-'+sha256((s['pin']+':0:1').encode()).hexdigest();a,al=enc(v[0]);b,bl=enc(v[1]);packet=event(key,str(s['group']),key,predicate,'sensor',partition='fit',scope=scope,context=context,time=int(he[i])*4,before=a,after=b,before_levels=al,after_levels=bl);receipt=owner.revise((packet,),expected_digest=owner.digest())[0].receipt;g=owner.digest();args=dict(expected_generation=g);r+=(receipt,);stale=0
        try:m.predict(owner,q,**args)
        except ValueError:stale+=1
        else:raise AssertionError('stale candidate read')
        t=time.perf_counter();n=m.add_independent(owner,receipt,**args);update=time.perf_counter()-t;t=time.perf_counter();full=GroupedDerivedField(owner,r,**args,**kw);rebuild=time.perf_counter()-t
        p=q.copy();f=q.copy();err=[]
        for h in range(3):
            p=n.predict(owner,p,**args);f=full.predict(owner,f,**args);err.append(float(np.max(abs(p-f))))
        cases.append(dict(update_seconds=update,full_seconds=rebuild,max_delta=err,coords=3*q.size,rank_match=n.rank==full.rank,ridge_match=n.ridge==full.ridge,cal_error_delta=abs(n.cal_loss-full.cal_loss),stale_refusals=stale,stats_bytes=n.numeric_bytes,full_weight_bytes=full._W.nbytes));m=n
    owner.revise(revocations=(r[0],),expected_digest=owner.digest());refused=0
    try:m.add_independent(owner,r[-1],expected_generation=owner.digest())
    except ValueError:refused+=1
    else:raise AssertionError('revoked original witness')
    return dict(seed=seed,initial_max_delta=before,init_prepared_seconds=init_prepared,init_full_seconds=init_full,held_queries=len(q),source_receipts=len(receipts),new_independent_groups=len(cases),cases=cases,revoked_update_refusal=refused)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rs,manifest=rows(a.assets,a.limit);seq=sequences(rs);panels=[]
    for seed in (300101,300111,300121):
        x=run(seed,seq);panels.append(x);print(x,flush=True)
    a.out.write_text(json.dumps(dict(scope='current source-qualified incremental grouped Gram statistics vs full refit, numerical not bit-exact parity',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
