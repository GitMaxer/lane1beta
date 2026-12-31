"""M262 real repeated actor windows with equal total group weight.
Each FIT/CAL group contributes 1, 2 or 4 observed windows to HKB. Only
active packets used by model; HELD distinct actors, all recorded windows
same prior/future transform, group-balanced and per-window audit.
"""
import argparse,json,time
from pathlib import Path
from hashlib import sha256
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import records
from .grouped_derived_field import GroupedDerivedField
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..hkb.relation_example import event
from ..global_merge.experience_core import ExperienceCore

def actual_group_packets(seed,rs,X,Y,B,G,C,*,staged=False):
    rng=np.random.default_rng(seed);groups=list(rng.permutation(np.unique(G)));n=len(groups);sets=[groups[:int(.6*n)],groups[int(.6*n):int(.8*n)],groups[int(.8*n):]]
    def selected(gs):
        return [list(np.random.default_rng(seed+int(sha256(str(g).encode()).hexdigest()[:8],16)).permutation(np.flatnonzero(G==g))[:4]) for g in gs]
    fit,cal=selected(sets[0]),selected(sets[1]);held=np.flatnonzero(np.isin(G,sets[2]));prior=np.tanh(B[:,1]);target=np.tanh(Y);pins={r['id']:r['pin'] for r in rs};scope='kit-signed-motion';context='prior-to-future-grouped-v1';predicate='observed-motion'
    def identity(i):return 'motion-'+sha256((pins[C[i]]+':'+str(int(i))).encode()).hexdigest()
    def enc(v):
        f={};levels={}
        for j,z in enumerate(v):
            a=float(z);f[LABELS[j]]=[max(-a,0),1-abs(a),max(a,0)];levels[LABELS[j]]=int(np.floor(63*abs(a)))
        return f,levels
    def packet(i,part):
        a,al=enc(prior[i]);b,bl=enc(target[i]);key=identity(i)
        return event(key,str(G[i]),key,predicate,'sensor',partition=part,scope=scope,context=context,time=int(i),before=a,after=b,before_levels=al,after_levels=bl)
    fi=[i for a in fit for i in a];ca=[i for a in cal for i in a];ids=fi+ca;body=KnowledgeBody('kit-grouped-source-v1',[identity(i) for i in ids]+['sensor'],{predicate:('prior','future')},deep_limit=4096);core=ExperienceCore(body,'grouped-packet-derived',scope=scope)
    if staged:
        f0=[a[0] for a in fit];c0=[a[0] for a in cal];first=f0+c0;remaining=[(i,packet(i,'fit')) for a in fit for i in a[1:]]+[(i,packet(i,'validate')) for a in cal for i in a[1:]]
        receipts=tuple(c.receipt for c in core.revise(tuple(packet(i,'fit') for i in f0)+tuple(packet(i,'validate') for i in c0),expected_digest=core.digest()));assert len(receipts)==len(first);mapping=dict(zip(first,receipts));qual=dict(expected_generation=core.digest(),scope=scope,context=context,predicate=predicate)
        return core,mapping,prior,target,fit,cal,held,sets,receipts,qual,tuple(remaining)
    receipts=tuple(c.receipt for c in core.revise(tuple(packet(i,'fit') for i in fi)+tuple(packet(i,'validate') for i in ca),expected_digest=core.digest()));assert len(receipts)==len(ids);mapping=dict(zip(ids,receipts));qual=dict(expected_generation=core.digest(),scope=scope,context=context,predicate=predicate)
    return core,mapping,prior,target,fit,cal,held,sets,receipts,qual

def run(seed,rs,X,Y,B,G,C):
    core,mapping,prior,target,fit,cal,held,sets,receipts,qual=actual_group_packets(seed,rs,X,Y,B,G,C)
    _,rev,cnt=np.unique(G[held],return_inverse=True,return_counts=True);w=1./cnt[rev];q=prior[held];z=target[held]
    def score(p):
        e=np.mean((p-z)**2,axis=1);base=np.mean((q-z)**2,axis=1);return dict(group_mse=float(np.average(e,weights=w)),window_mse=float(e.mean()),harm_count=int((e>base+1e-12).sum()),correction_l2sq=float(np.average(np.sum((p-q)**2,axis=1),weights=w)))
    out={'prior':score(q)};models={}
    for k in (1,2,4):
        r=tuple(mapping[i] for a in fit+cal for i in a[:k]);t=time.perf_counter();m=GroupedDerivedField(core,r,**qual);elapsed=time.perf_counter()-t;p=m.predict(core,q,expected_generation=core.digest());out[str(k)]=dict(**score(p),fit_rows=m.fit_rows,cal_rows=m.cal_rows,fit_groups=m.fit_groups,cal_groups=m.cal_groups,rank=m.rank,ridge=m.ridge,build_seconds=elapsed);models[k]=(m,r)
    m,r=models[4];rebuild=GroupedDerivedField(core,r[::-1],**qual);np.testing.assert_array_equal(m.predict(core,q,expected_generation=core.digest()),rebuild.predict(core,q,expected_generation=core.digest()));assert m.model_pin==rebuild.model_pin
    # Revoke one repeated-window receipt, not entire actor; old model refuses.
    dep=r[1];core.revise(revocations=(dep,),expected_digest=core.digest());refusals=0
    try:m.predict(core,q,expected_generation=core.digest())
    except ValueError:refusals+=1
    else:raise AssertionError('stale group model served')
    qual['expected_generation']=core.digest()
    try:GroupedDerivedField(core,r,**qual)
    except ValueError:refusals+=1
    else:raise AssertionError('retired window admitted')
    retained=tuple(x for x in r if x!=dep);updated=GroupedDerivedField(core,retained,**qual);out['retired_rebuilt']=dict(**score(updated.predict(core,q,expected_generation=core.digest())),fit_groups=updated.fit_groups,fit_rows=updated.fit_rows,rank=updated.rank)
    return dict(seed=seed,held_groups=len(sets[2]),held_windows=len(held),actual_receipts=len(receipts),exact_reorder_coords=int(q.size),refusals=refusals,arms=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);panels=[]
    for seed in (262101,262111,262121,262131,262141,262151):
        q=run(seed,rs,X,Y,B,G,C);panels.append(q);print(q,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual HKB packet learned group-balanced repeated motion windows, distinct FIT/CAL/HELD actors, per-window and actor-balanced prediction, no native or semantic claims',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
