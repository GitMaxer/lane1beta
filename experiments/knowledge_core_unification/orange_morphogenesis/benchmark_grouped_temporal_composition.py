"""M278 explicit temporal composition of source-derived HKB knowledge.
Four adjacent non-overlapping .75s windows from real KIT clips, same
continuous physical coordinate representation at each step. Learn one-step
M from observed FIT transitions, recursive held prediction from first window
only; compare direct 2/3-step source models and persistence. Group independent
FIT/CAL/HELD; predictions never admitted as new factual receipts.
"""
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import vector
from .grouped_derived_field import GroupedDerivedField
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..hkb.relation_example import event
from ..global_merge.experience_core import ExperienceCore

def sequences(rs):
    out=[]
    for r in rs:
        t=r['time']-r['time'][0];windows=[]
        for left in np.arange(0,t[-1]-.75+1e-10,.75):
            idx=np.flatnonzero((t>=left)&(t<left+.75));windows.append(np.tanh(vector(r,idx)) if len(idx)>=8 else None)
        for j in range(0,len(windows)-3,3):
            z=windows[j:j+4]
            if any(x is None for x in z):continue
            out.append(dict(group=r['group'],pin=sha256((r['pin']+':composition:'+str(j)).encode()).hexdigest(),values=np.stack(z)))
    return out

def temporal_models(seed,seq,*,fit_cap=3,cal_cap=3,build_models=True,reserve_held_identity=False,memory_only=False):
    if memory_only and build_models:raise ValueError('memory-only evidence cannot be used as full transition training set')
    G=np.asarray([s['group'] for s in seq]);rng=np.random.default_rng(seed);groups=list(rng.permutation(np.unique(G)));n=len(groups);sets=[groups[:int(.6*n)],groups[int(.6*n):int(.8*n)],groups[int(.8*n):]]
    fi=[];ca=[]
    for ids,gs,cap in ((fi,sets[0],fit_cap),(ca,sets[1],cal_cap)):
        for g in gs:ids.extend(rng.permutation(np.flatnonzero(G==g))[:cap].tolist())
    he=np.flatnonzero(np.isin(G,sets[2]));scope='kit-motion-compose';context='equal-duration-075s-window-v1';preds=('next-window','two-windows','three-windows')
    packet_rows=[];identities=['sensor'];by_pred={k:[] for k in preds}
    def enc(v):
        f={};level={}
        for j,z in enumerate(v):
            x=float(z);f[LABELS[j]]=[max(-x,0),1-abs(x),max(x,0)];level[LABELS[j]]=int(np.floor(63*abs(x)))
        return f,level
    for part,ids in [('fit',fi),('validate',ca)]:
        for i in ids:
            r=seq[i];z=r['values']
            for k,edges in ((preds[0],((0,1),) if memory_only else ((0,1),(1,2),(2,3))),(preds[1],((0,2),)),(preds[2],((0,3),))):
                for a,b in edges:
                    key='motion-'+sha256((r['pin']+':'+str(a)+':'+str(b)).encode()).hexdigest();identities.append(key);before,bl=enc(z[a]);after,al=enc(z[b]);packet_rows.append((k,event(key,str(r['group']),key,k,'sensor',partition=part,scope=scope,context=context,time=int(i)*4+a,before=before,after=after,before_levels=bl,after_levels=al)))
    if reserve_held_identity:
        identities.extend('motion-'+sha256((seq[i]['pin']+':0:1').encode()).hexdigest() for i in he)
    body=KnowledgeBody('kit-composition-v1',identities,{k:('prior','future') for k in preds},deep_limit=4096);owner=ExperienceCore(body,'motion-compose',scope=scope);pending=tuple(v for _,v in packet_rows);receipts=[]
    for start in range(0,len(pending),256):receipts.extend(x.receipt for x in owner.revise(pending[start:start+256],expected_digest=owner.digest()))
    receipts=tuple(receipts);assert len(receipts)==len(packet_rows)
    for (k,_),r in zip(packet_rows,receipts):by_pred[k].append(r)
    models={k:GroupedDerivedField(owner,tuple(by_pred[k]),expected_generation=owner.digest(),scope=scope,context=context,predicate=k) for k in preds} if build_models else {}
    z=np.stack([seq[i]['values'] for i in he]);q=z[:,0];_,rev,count=np.unique(G[he],return_inverse=True,return_counts=True);w=1./count[rev]
    return owner,models,by_pred,preds,z,q,w,sets,fi,ca,he,receipts

def run(seed,seq):
    owner,models,by_pred,preds,z,q,w,sets,fi,ca,he,receipts=temporal_models(seed,seq);cur=q.copy();out={}
    def score(p,t):return float(np.average(np.mean((p-t)**2,axis=1),weights=w))
    for j,k in enumerate(preds,1):
        cur=models[preds[0]].predict(owner,cur,expected_generation=owner.digest());direct=models[k].predict(owner,q,expected_generation=owner.digest());out[str(j)]=dict(persistence=score(q,z[:,j]),recursive=score(cur,z[:,j]),direct=score(direct,z[:,j]),recursive_direct_delta=float(np.mean((cur-direct)**2)),source_receipts=len(by_pred[k]),rank=models[k].rank)
    return dict(seed=seed,groups=[len(x) for x in sets],held_sequences=len(he),source_receipts=len(receipts),fit_sequences=len(fi),cal_sequences=len(ca),horizons=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rs,manifest=rows(a.assets,a.limit);seq=sequences(rs);panels=[]
    for seed in (278101,278111,278121):
        q=run(seed,seq);panels.append(q);print(q,flush=True)
    a.out.write_text(json.dumps(dict(scope='real equal-duration time series HKB model recursive composition vs direct horizon prediction, same held prior, independent actors; no predicted data admitted as facts',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,total_sequences=len(seq),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
