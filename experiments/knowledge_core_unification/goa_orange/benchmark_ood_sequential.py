"""Fresh actor/context splits, source-only OOD support under hard read cap."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from time import perf_counter
import numpy as np
from . import benchmark_sequential_chart as prior
from .prepare_chain_shards import file_hash
from .benchmark_wisdm_interspace import weights
from .sequential_chart import fit_sequential,calibrate_sequential,cap_source_requests
from .ood_sequential import fit_support,calibrate_support,choose_support,METHODS,matched_random

SEEDS={'MHEALTH':(31013,31019,31033,31039,31051,31063),'PAMAP2':(31121,31123,31139,31147,31151,31153)}

def prepare(mhealth,pamap,out):
    old=prior.SEEDS
    try:prior.SEEDS=SEEDS;prior.prepare(mhealth,pamap,out)
    finally:prior.SEEDS=old
    p=out/'manifest.json';m=json.loads(p.read_bytes());m['version']='goa.ood-sequential.v1';p.write_text(json.dumps(m,sort_keys=True,indent=2))

def evaluate(root,m):
    F,C,H=(prior.load(root,m,p)for p in ('fit','cal','held'));assert all(set(a['g']).isdisjoint(b['g'])for a,b in ((F,C),(F,H),(C,H)));t=perf_counter();base=fit_sequential(*(F[k]for k in ('A','B','Y','g')));base_ms=(perf_counter()-t)*1000
    st=perf_counter();support=fit_support(*(F[k]for k in ('A','B','Y','g','act')));support_ms=(perf_counter()-st)*1000
    A=H['A'];n,d=A.shape;cap=n//2;ids=tuple(H['ids']);know=np.isin(H['act'],m['known']);p=base.first.predict(A);plans=[];st=perf_counter();all_mask=np.ones(n,bool)
    def add(name,k,gate,ok,score,kind='joint'):
        plans.append((name,k,gate,ok,score,kind))
        if gate is not None:
            # matched actor+evaluation-scope strata, not deployable labels
            stratum=H['g']*2+know.astype(int)
            for seed in(11,23,37):add(name+f'_random{seed}',matched_random(k,stratum,ids,seed),None,all_mask,score)
    for method in ('gain','norm'):
        g=calibrate_sequential(base,*(C[k]for k in('A','B','Y','g')),method);k=cap_source_requests(base,g,A,ids,cap);add('prior_'+method,k,g,all_mask,base.score(A,method))
    for method in METHODS:
        g=calibrate_support(base,support,*(C[k]for k in ('A','B','Y','g')),tuple(C['ids']),method);k,ok,score=choose_support(base,support,g,A,ids,cap)
        add(method,k,g,ok,score)
    plans.extend([('first',np.zeros(n,bool),None,all_mask,np.zeros(n),'joint'),('always_joint',all_mask,None,all_mask,np.zeros(n),'joint'),('always_fusion',all_mask,None,all_mask,np.zeros(n),'fusion')]);plan_ms=(perf_counter()-st)*1000
    predictions=[];digest=sha256((base.digest+support.digest).encode())
    for name,k,g,ok,score,kind in plans:
        st=perf_counter();q=p.copy();idx=np.flatnonzero(k)
        if len(idx)==n:
            t=perf_counter();B=np.fromfile(root/m['B_path'],dtype='<f8').reshape(-1,d);nb=B.nbytes;read_ms=(perf_counter()-t)*1000
        elif len(idx):B,nb,read_ms=prior.read_selected(root/m['B_path'],idx,d)
        else:B,nb,read_ms=np.empty((0,d)),0,0.
        if len(idx):q[idx]=base.both(A[idx],B,kind)
        assert np.array_equal(q[~k],p[~k]);digest.update(k.tobytes());digest.update(q.tobytes());predictions.append((name,k,g,ok,q,nb,read_ms,(perf_counter()-st)*1000))
    commit=digest.hexdigest()
    assert file_hash(root/m['B_path'])==m['B_sha'];assert file_hash(root/m['Y_path'])==m['Y_sha'];Y=np.fromfile(root/m['Y_path'],dtype='<f8').reshape(-1,d)
    # Full second chart audit after frozen decisions, to measure rejected utility.
    B=np.fromfile(root/m['B_path'],dtype='<f8').reshape(-1,d);first=np.mean(((p-Y)/base.target_scale)**2,axis=1);joint=np.mean(((base.both(A,B)-Y)/base.target_scale)**2,axis=1);utility=first-joint
    rows=[]
    for name,k,g,ok,q,nb,read_ms,serve_ms in predictions:
        e=np.mean(((q-Y)/base.target_scale)**2,axis=1)
        for scope in ('known','held_activity'):
            mask=know if scope=='known'else~know;w=weights(H['g'][mask]);rejected=mask&~ok;not_read=mask&~k
            rows.append(dict(dataset=m['dataset'],seed=m['seed'],roles=m['roles'],scope=scope,model=name,held_rows=int(mask.sum()),held_rms=float(np.sqrt(w@e[mask])),second_fraction=float(w@k[mask]),support_refusal=float(w@(~ok[mask])),support_refused_rows=int(rejected.sum()),support_refused_beneficial=int(np.sum(utility[rejected]>0)),support_refused_utility=float(np.sum(utility[rejected])),not_read_beneficial=int(np.sum(utility[not_read]>0)),not_read_utility=float(np.sum(utility[not_read])),second_bytes=nb,second_calls=1 if k.all()else int(k.sum()),hard_cap=None if name.startswith('always')else cap,base_bytes=base.bytes,support_bytes=support.bytes if name.split('_random')[0]in METHODS else 0,support_method_bytes=support.method_bytes(name.split('_random')[0])if name.split('_random')[0]in METHODS else 0,fit_ms=base_ms,support_fit_ms=support_ms,fit_shift_rows=support.shift_rows,cal_active=None if g is None else g.active,cal_gain=None if g is None else g.cal_gain,cal_random_gain=getattr(g,'cal_random_gain',None),cal_refusal=getattr(g,'cal_rejected_fraction',None),plan_ms=plan_ms,serve_ms=serve_ms,read_ms=read_ms,execution_permitted=False))
    return dict(prediction_commitment=commit,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path);p.add_argument('--pamap-descriptors',type=Path);p.add_argument('--shards',type=Path,required=True);a=p.parse_args()
    if a.mhealth and a.pamap_descriptors:prepare(a.mhealth,a.pamap_descriptors,a.shards)
    m=json.loads((a.shards/'manifest.json').read_bytes());print(json.dumps(dict(manifest=m,cases=[evaluate(a.shards,v)for v in m['cases']]),sort_keys=True,allow_nan=False))
