"""M252: measured source -> HKB -> derived M from packet values only.
No external learned geometry or model fingerprint required. Partition actors
before model training. Compare full and disjoint source shards, exact cold
reconstruction and localized source withdrawal in detached authority.
"""
import argparse,json,time
from pathlib import Path
from hashlib import sha256
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import records
from .derived_experience_field import DerivedExperienceField
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..hkb.relation_example import event
from ..global_merge.experience_core import ExperienceCore

def actual_packets(seed,rs,X,Y,B,G,C):
    seen=set();chosen=[]
    for i,g in enumerate(G):
        if g not in seen:chosen.append(i);seen.add(g)
    ix=np.asarray(chosen);prior=np.tanh(B[ix,1]);target=np.tanh(Y[ix]);group=G[ix];clips=C[ix]
    order=np.random.default_rng(seed).permutation(len(ix));fi,ca,he=order[:37],order[37:50],order[50:];assert len(he)>=10
    pins={r['id']:r['pin'] for r in rs};scope='kit-signed-motion';context='prior-to-future-window-v2';predicate='observed-motion'
    def identity(i):return 'motion-'+sha256((pins[clips[i]]+':'+str(int(ix[i]))).encode()).hexdigest()
    def enc(v):
        f={};levels={}
        for j,z in enumerate(v):
            a=float(z);f[LABELS[j]]=[max(-a,0),1-abs(a),max(a,0)];levels[LABELS[j]]=int(np.floor(63*abs(a)))
        return f,levels
    def packet(i,part):
        a,al=enc(prior[i]);b,bl=enc(target[i]);key=identity(i)
        return event(key,str(group[i]),key,predicate,'sensor',partition=part,scope=scope,context=context,time=int(ix[i]),before=a,after=b,before_levels=al,after_levels=bl)
    body=KnowledgeBody('kit-packet-derived-v2',[identity(i) for i in range(len(ix))]+['sensor'],{predicate:('prior','future')},deep_limit=4096)
    core=ExperienceCore(body,'packet-derived',scope=scope);r=tuple(c.receipt for c in core.revise(tuple(packet(i,'fit') for i in fi)+tuple(packet(i,'validate') for i in ca),expected_digest=core.digest()));assert len(r)==len(fi)+len(ca)
    return core,r,prior,target,fi,ca,he,packet,dict(scope=scope,context=context,predicate=predicate)

def run(seed,rs,X,Y,B,G,C):
    core,r,prior,target,fi,ca,he,packet,qualification=actual_packets(seed,rs,X,Y,B,G,C)
    def build(receipts,owner=core):return DerivedExperienceField(owner,receipts,expected_generation=owner.digest(),**qualification)
    def pred(f,owner=core):return f.predict(owner,prior[he],expected_generation=owner.digest())
    def loss(p):return float(np.mean((p-target[he])**2))
    t=time.perf_counter();whole=build(r);build_seconds=time.perf_counter()-t;p=pred(whole)
    a=r[:18]+r[37:43];b=r[18:37]+r[43:];left,right=build(a),build(b);L,R=pred(left),pred(right);blend=(L+R)/2
    before=core.snapshot();cold=ExperienceCore.restore(before);fresh=build(r,cold);assert fresh.model_pin==whole.model_pin;np.testing.assert_array_equal(pred(fresh,cold),p)
    core.revise((packet(he[0],'validate'),),expected_digest=core.digest());refused=0
    for f in (whole,left,right):
        try:pred(f)
        except ValueError:refused+=1
        else:raise AssertionError('stale prepared candidate accepted')
    w2,l2,r2=build(r),build(a),build(b)
    assert w2.model_pin==whole.model_pin and l2.model_pin==left.model_pin and r2.model_pin==right.model_pin
    for x,y in ((pred(w2),p),(pred(l2),L),(pred(r2),R)):np.testing.assert_array_equal(x,y)
    core.revise(revocations=(a[0],),expected_digest=core.digest())
    for receipts in (r,a):
        try:build(receipts)
        except ValueError:refused+=1
        else:raise AssertionError('retired dependency accepted')
    survivor=build(b);np.testing.assert_array_equal(pred(survivor),R);assert survivor.model_pin==right.model_pin
    t=time.perf_counter();rebuilt=build(a[1:]);local_seconds=time.perf_counter()-t;newL=pred(rebuilt);t=time.perf_counter();recomputed=build(r[1:]);full_seconds=time.perf_counter()-t
    rc=ExperienceCore.restore(core.snapshot());lc=build(a[1:],rc);np.testing.assert_array_equal(pred(lc,rc),newL);assert lc.model_pin==rebuilt.model_pin
    return dict(seed=seed,fit=len(fi),cal=len(ca),held=len(he),mse=dict(prior=loss(prior[he]),whole=loss(p),left=loss(L),right=loss(R),ensemble=loss(blend),survivor=loss(R),repaired_ensemble=loss((newL+R)/2),repaired_whole=loss(pred(recomputed))),ranks=[whole.rank,left.rank,right.rank,rebuilt.rank,recomputed.rank],refusals=refused,exact_survivor_coordinates=int(R.size),exact_cold_whole_coordinates=int(p.size),exact_cold_rebuilt_coordinates=int(newL.size),changed_left_coordinates=int(np.count_nonzero(newL!=L)),model_build_seconds=build_seconds,local_rebuild_seconds=local_seconds,whole_rebuild_seconds=full_seconds,held_signed_saturation=float(np.mean(abs(target[he])>.99)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);panels=[]
    for seed in range(252101,252152,10):
        r=run(seed,rs,X,Y,B,G,C);panels.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual bounded signed 47-channel HKB packets as sole FIT/CAL input, fixed tanh physical transform, source-current candidate M only; disjoint charts and cold rebuild after isolated source withdrawal; no native or semantic claims',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
