"""Bounded robust same-position margin-progress in the actual native rank-one feature span."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import minimize,LinearConstraint
from direction_credit import run as historical_run,project
from online_eligibility import run as online_run
from independent_run import edit
from absolute_onset import EOS

def worst_rows(A,z,ts,e,g,x,indices):
    ds=(A@x)*g;out=[];rivals=[]
    for i in indices:
        t=ts[i];m=(z[i,t]-z[i])+ds[i]*(e[t]-e);m[t]=np.inf;j=int(np.argmin(m));out.append(float(m[j]));rivals.append(j)
    return out,rivals

def maximin(stock,A,lo,hi,z,ts,e,g,indices,cap):
    """All rows are actual legal writer reads; full-vocab exact strongest-rival checks."""
    stock=np.asarray(stock,dtype=np.float64);A=np.asarray(A,dtype=np.float64);lo=np.asarray(lo);hi=np.asarray(hi);z=np.asarray(z,dtype=np.float64);ts=list(ts);e=np.asarray(e,dtype=np.float64);indices=list(indices)
    assert len(indices)>0 and all(0<=i<len(A) for i in indices) and len(set(indices))==len(indices) and cap>=0
    nearest,old=project(stock,A,lo,hi);nn=float(np.linalg.norm(nearest));nearest=nearest*min(1.,cap/max(nn,1e-30));near_vals,near_rivals=worst_rows(A,z,ts,e,g,nearest,indices);zero_vals,_=worst_rows(A,z,ts,e,g,np.zeros_like(stock),indices)
    base=dict(near_worst=min(near_vals),before_worst=min(zero_vals),near_objective_margins=near_vals,objective_indices=indices,cap_feature_norm=float(cap),nearest_feature_norm=float(np.linalg.norm(nearest)),prior_projection_status=old['status'])
    if cap<=1e-15:return nearest,dict(status='zero_budget',objective_gain=0.,predicted_worst=min(near_vals),cut_iterations=0,active_rivals=[],**base)
    _,sv,V=np.linalg.svd(np.vstack([stock,A]),full_matrices=False);B=V[sv>max(1e-12,sv[0]*1e-10)];C=(A@B.T)*cap;rk=len(B)
    if rk==0:return nearest,dict(status='zero_span',objective_gain=0.,predicted_worst=min(near_vals),cut_iterations=0,active_rivals=[],**base)
    finite=np.isfinite(lo)|np.isfinite(hi);LC=np.column_stack([C[finite],np.zeros(int(finite.sum()))]);constraints=[]
    if len(LC):constraints.append(LinearConstraint(LC,lo[finite],hi[finite]))
    constraints.append({'type':'ineq','fun':lambda v:1.-float(v[:-1]@v[:-1]),'jac':lambda v:np.r_[-2.*v[:-1],0.]})
    active={(i,j) for i,j in zip(indices,near_rivals)};v=np.r_[B@nearest/cap,min(near_vals)];best=nearest;bestval=min(near_vals);status='near_fallback';calls=0;message=''
    for calls in range(1,17):
        rows=[];lower=[]
        for i,j in sorted(active):
            t=ts[i];rows.append(np.r_[C[i]*(g*(e[t]-e[j])),-1.]);lower.append(-(z[i,t]-z[i,j]))
        cs=constraints+[LinearConstraint(np.stack(rows),np.array(lower),np.inf)]
        res=minimize(lambda v:-v[-1],v,jac=lambda v:np.r_[np.zeros(rk),-1.],method='SLSQP',constraints=cs,options=dict(ftol=1e-11,maxiter=300));message=str(res.message)
        cand=B.T@res.x[:-1]*cap;dots=A@cand;obj,rivals=worst_rows(A,z,ts,e,g,cand,indices);mn=min(obj);valid=np.linalg.norm(cand)<=cap+1e-7 and np.all(dots>=lo-2e-7) and np.all(dots<=hi+2e-7)
        if valid and mn>bestval+1e-9:best=cand;bestval=mn;status='progress_feasible'
        violations=[(i,j) for i,j,m in zip(indices,rivals,obj) if m<res.x[-1]-2e-7]
        if res.success and valid and not violations:
            if mn>min(near_vals)+1e-7:status='progress_solved'
            else:best=nearest;bestval=min(near_vals);status='progress_tie'
            break
        old_count=len(active);active.update(violations)
        if len(active)==old_count:break
        # Maintain best full-vocabulary feasible lower bound as warm start.
        v=np.r_[B@best/cap,bestval]
    actual_obj,actual_rivals=worst_rows(A,z,ts,e,g,best,indices);assert min(actual_obj)>=min(near_vals)-1e-7 and np.linalg.norm(best)<=cap+1e-7
    return best,dict(status=status,objective_gain=float(min(actual_obj)-min(near_vals)),predicted_worst=float(min(actual_obj)),predicted_objective_margins=actual_obj,cut_iterations=calls,active_rivals=[list(v) for v in sorted(active)],final_rivals=actual_rivals,solver_message=message,rank=rk,**base)

def run(a):
 baseline=json.loads((a.online/f'{a.seed}_{a.boundary}_direction.json').read_text());assert baseline['bank_policy']=='latest_two_per_genuine_owned_scored_case_position_target';caps={tuple(r['key']):r['actual_norm'] for r in baseline['interventions']}
 def progress_direction(x,X,lo,hi,before,ts,error,g,bk,st,key):
    xn=x.double().numpy();A=X.double().numpy();zz=before.double().numpy();t=ts.tolist();e=error.double().numpy();g=float(g);actual_cap=caps.get(tuple(key),0.);cap=min(float(np.linalg.norm(xn)),actual_cap/max(g*float(np.linalg.norm(e)),1e-30));pos=st['pos'];target=st['target'];indices=[i for i,r in enumerate(bk) if (r['i'],r['pos'],r['target'])==(st['i'],pos,target)]+[len(bk)]
    if pos>0 and target!=EOS:
        xp,m=maximin(xn,A,lo,hi,zz,t,e,g,indices,cap);m['kind']='continuation_progress'
    else:
        xp,m=project(xn,A,lo,hi);n=float(np.linalg.norm(xp));xp=xp*min(1.,cap/max(n,1e-30));m=dict(m,kind='onset_or_eos_nearest',cap_feature_norm=cap)
    m.update(baseline_norm_cap=actual_cap,prior_scored=tuple(key) in caps);return xp,m
 # First edit original writer, then call exact online bank wrapper (whose own source/contract changes remain intact).
 f=edit(historical_run,[("xp,meta=project(x.double().numpy(),X.double().numpy(),lo,hi);new=torch.tensor(xp,dtype=x.dtype)","xp,meta=progress_direction(x,X,lo,hi,before,ts,error,g,bk,st,key);new=torch.tensor(xp,dtype=x.dtype)"),("if a.mode=='direction':assert rec['violations']==0 and rec['actual_norm']<=stock_norm+2e-5,rec","if a.mode=='direction':\n   assert rec['violations']==0 and rec['actual_norm']<=stock_norm+2e-5 and rec['actual_norm']<=rec['baseline_norm_cap']+2e-5,rec\n   if rec['kind']=='continuation_progress':\n    rec['actual_objective_margins']=[rec['after_margin'][j] for j in rec['objective_indices']];rec['actual_worst']=min(rec['actual_objective_margins']);assert abs(rec['actual_worst']-rec['predicted_worst'])<2e-5,rec")],"bounded-continuation-progress",dict(progress_direction=progress_direction))
 of=edit(online_run,[],"online-progress-bank",dict(historical_run=f));r=of(a);r.update(progress_policy='worst_absolute_margin_same_position_actual_bank_plus_current_cap_previous_online',baseline_reference_sha256=hashlib.sha256((a.online/f'{a.seed}_{a.boundary}_direction.json').read_bytes()).hexdigest())
 normalized=json.loads(json.dumps(r,allow_nan=False));matches={'snapshot':normalized['snapshots'][0]==baseline['snapshots'][0],'anchor':normalized['anchor_keys']==baseline['anchor_keys'],'initial':normalized['initial']==baseline['initial'],'rng':normalized['rng']==baseline['rng']};assert all(matches.values()),('exact baseline prefix mismatch after JSON normalization',matches)
 return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--online',type=Path,required=True);p.add_argument('--seed',type=int,choices=(302,304),required=True);p.add_argument('--boundary',type=int,choices=(2,8),required=True);p.add_argument('--mode',choices=('direction','sham'),required=True);a=p.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);a.assets=a.assets.resolve();a.raw=a.raw.resolve();a.prior=a.prior.resolve();a.out=a.out.resolve();a.online=a.online.resolve();a.dir=a.raw
 r=run(a);f=a.out/f'{a.seed}_{a.boundary}_{a.mode}.json';f.write_text(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.boundary,a.mode,r['physical_ticks'],r['scored'],hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
