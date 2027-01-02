"""Actual HKB task-utility observations, controlled randomized fixture."""
import json
from time import perf_counter
import numpy as np
from ..hkb.body import KnowledgeBody
from .test_task_utility import fixture,obs
from .task_utility_hkb import acquire_utility,choose_utility_current,RECORD,SCALE
from .benchmark_task_utility import ACTIONS,questions,effect

def run():
    rows=[]
    for seed in(41,43,47):
        b,w=fixture(seed);raw=b.dumps();proofs={};old={}
        for i,(s,f,c,q,rr,ai,gg)in enumerate(w):
            for kind in('rotor','direct_const','direct_context','cal_selected'):
                t=perf_counter();a=acquire_utility(b,s,f,c,kind);fit_ms=(perf_counter()-t)*1000
                if a.proof is None:
                    rows.append(dict(seed=seed,region=i,model=kind,status=a.status,fit_calls=a.hkb_calls,fit_bytes=a.receipt_bytes,fit_ms=fit_ms,held_rows=0,execution_permitted=False));continue
                t=perf_counter();v=tuple(choose_utility_current(b,a.proof,z)for z in q);serve_ms=(perf_counter()-t)*1000;assert v==tuple(choose_utility_current(KnowledgeBody.loads(raw),a.proof,z)for z in q)
                proofs[i,kind]=a.proof;old[i,kind]=v
                Q=questions(seed,i,'rotation')[4];x,g=Q[2][:len(q)],Q[3][:len(q)];off,params=Q[-2:];truth=np.sum(effect(np.repeat(x,len(ACTIONS),axis=0),np.tile(ACTIONS,(len(x),1)),params,'rotation',off)*np.repeat(g,len(ACTIONS),axis=0),axis=1).reshape(len(q),len(ACTIONS));idx=[int(z.candidate_action.removeprefix('action'))for z in v if z.candidate_action is not None];valid=np.asarray([z.candidate_action is not None for z in v]);regret=np.max(truth[valid],axis=1)-truth[valid,np.asarray(idx)] if len(idx) else np.array([])
                # Full current proofs use exact query/assignment/catalog reads; no
                # query outcome packet exists in this authored HKB fixture.
                rows.append(dict(seed=seed,region=i,model=kind,status=a.status,fit_calls=a.hkb_calls,fit_bytes=a.receipt_bytes,fit_ms=fit_ms,serve_calls=sum(z.hkb_calls for z in v),serve_bytes=sum(z.receipt_bytes for z in v),serve_ms=serve_ms,held_rows=len(q),served=int(valid.sum()),held_regret=float(np.mean(regret))if len(regret)else None,cold_exact=True,selected_kind=a.proof.selected_kind,cal_loss=a.proof.cal_loss,cal_gain=a.proof.cal_gain,execution_permitted=False))
        assert raw==b.dumps()
        s,f,c,q,rr,ai,gg=w[0];b.write(obs('region0','r0-trial0','r0-record0',RECORD,rr[0]*SCALE,f'r0-actor{gg[0]}:0','r0-trial0-record:0',revision=1),expected_prior=0)
        for k,p in proofs.items():
            i,kind=k;v=tuple(choose_utility_current(b,p,z)for z in w[i][3])
            if i==0:assert all(x.status=='stale_local_support'for x in v)
            else:assert v==old[k]
        for r in rows:
            if r['seed']==seed and r['held_rows']:r['revision_stale_local']=r['region']==0;r['revision_unrelated_exact']=r['region']==1
    return rows

if __name__=='__main__':print(json.dumps(dict(version='goa.hkb-task-utility.v1',rows=run()),sort_keys=True,allow_nan=False))
