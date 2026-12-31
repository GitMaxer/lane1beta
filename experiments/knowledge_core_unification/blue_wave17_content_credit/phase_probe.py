"""Detached phase-selective EOS readout correction on actual native receipts.

No native W install, no target input at generation, no full decoded-score
reconstruction from hashes. Fit uses actual teacher onset/STOP rows grouped
by stimulus. CAL sources disjoint among six taught prompts. Original free
full-vocab rank establishes a conservative exact winner certificate only when
current EOS is unique winner and target is unique rank 2; no continuation claim.
"""
import argparse,json,math
from pathlib import Path
from hashlib import sha256
import numpy as np
from scipy.optimize import minimize
from ..blue_wave17_hypergraph.native_candidate import ANSWER

def grouped(trace,native):
    groups={};free={};case_count=len(native['cases']);pending_arm=0;phase='pre';case_n=0;active=None;expected=[];idx=0;wave=0;probe={}
    for r in trace:
        k=r['kind']
        if k=='train_begin':
            pending_arm=r['arm'];phase='train';wave=r['wave'];probe[pending_arm]=r['probe_tokens'];expected=[];idx=0
            if wave==1:case_n=0
            for row in r['pairs']:
                group=tuple(row['stimulus']);answer=row['response'];assert len(answer)==1;expected.extend(((group,answer[0],True),(group,r['probe_tokens'][-1],False)))
        elif k=='teacher':
            assert idx<len(expected);g,t,o=expected[idx];idx+=1;assert r['target']==t and r['onset']==o;groups.setdefault((pending_arm,wave),[]).append(dict(r,group=g))
        elif k=='train_end':assert idx==len(expected);phase='post'
        elif k=='free_begin':
            if phase=='post' and case_n>=case_count:pending_arm+=1;phase='pre';case_n=0
            active=(pending_arm,phase,r['prompt'])
        elif k=='free':free.setdefault(active[:2],[]).append(r)
        elif k=='free_end':
            if phase=='post':case_n+=1
            active=None
    return groups,free,probe

def _mat(rows):return np.array([r['read']for r in rows],float)
def _norm(x):return float(np.linalg.norm(x))
def projected(rows,stop):
    _,s,Vh=np.linalg.svd(stop,full_matrices=False);rank=int(np.sum(s>1e-8*s[0]));Q=Vh[:rank];return rows-(rows@Q.T)@Q,Q,rank

def solve_direction(A,deficits,cap):
    """Minimum-norm margin recovery in actual teacher residual span if feasible;
    otherwise ridge/hinge minimization under same norm cap. CAL decides, not solver status alone.
    """
    _,s,Vh=np.linalg.svd(A,full_matrices=False);rank=int(np.sum(s>1e-8*s[0]))if s.size and s[0]>0 else 0
    if rank==0:return np.zeros(A.shape[1]),dict(rank=0,status='no residual span')
    U=Vh[:rank].T;P=A@U
    def objective(z):
        residual=np.maximum(deficits-P@z,0);return float(residual@residual+1e-5*(z@z))
    def grad(z):return -2*P.T@np.maximum(deficits-P@z,0)+2e-5*z
    r=minimize(objective,np.zeros(rank),jac=grad,constraints=[{'type':'ineq','fun':lambda z:cap**2-z@z,'jac':lambda z:-2*z}],method='SLSQP',options={'maxiter':300,'ftol':1e-10})
    if not r.success or not np.isfinite(r.x).all() or _norm(r.x)>cap+1e-6:return np.zeros(A.shape[1]),dict(rank=rank,status='solver_refused')
    return U@r.x,dict(rank=rank,status='completed',objective=float(r.fun),iterations=int(r.nit))

def fit_one(rows,post,ids,seed):
    last=[r for r in rows if r['eventful']];onset=[r for r in last if r['onset']];stop=[r for r in last if not r['onset']];eos=ids[-1];col={t:i for i,t in enumerate(ids)};W=np.array(post[0]['w'],float)
    groups={t:sorted({r['group']for r in onset if r['target']==t},key=lambda g:sha256(str(g).encode()).hexdigest())for t in ids[:3]};assert all(len(g)==2 for g in groups.values()),groups
    fitset={g[0]for g in groups.values()};calset={g[1]for g in groups.values()};assert not fitset&calset
    fo=[r for r in onset if r['group']in fitset];fs=[r for r in stop if r['group']in fitset];co=[r for r in onset if r['group']in calset];cs=[r for r in stop if r['group']in calset]
    A=_mat(fo);S=_mat(fs);C=_mat(co);D=_mat(cs);Ap,Q,rank=projected(A,S);current=np.array([(W[col[r['target']]]-W[col[eos]])@np.asarray(r['read'])for r in fo]);deficits=np.maximum(.05-current,0);cap=.25*_norm(W[col[eos]])
    v,r=solve_direction(Ap,deficits,cap);norm=_norm(v)
    rng=np.random.default_rng(seed);sham=rng.normal(size=len(v));sham-=Q.T@(Q@sham);sham=sham/max(_norm(sham),1e-12)*norm;naive=A.mean(0);naive=naive/max(_norm(naive),1e-12)*norm
    # Candidate is subtract vector from EOS column only, all other columns
    # unchanged. Do not select among controls on held free results.
    def metrics(v):
        cm=np.array([(W[col[row['target']]]-W[col[eos]])@np.asarray(row['read'])+np.asarray(row['read'])@v for row in co]);base=np.array([(W[col[row['target']]]-W[col[eos]])@np.asarray(row['read'])for row in co]);oldstop=D@W[col[eos]]-np.max(D@W[:3].T,axis=1);newstop=oldstop-D@v
        # All CAL source rows must preserve STOP margin to <=0.05 absolute
        # change (not only winner). ONSET needs at least one new positive row.
        guard=bool(np.max(np.abs(D@v))<=.05 and np.all(newstop>=0)and np.sum(cm>0)>np.sum(base>0));return dict(norm=_norm(v),fit_stop_max=float(np.max(abs(S@v))),cal_stop_max=float(np.max(abs(D@v))),cal_stop_min_margin=float(np.min(newstop)),cal_onset_positive=int(np.sum(cm>0)),cal_onset_n=len(cm),cal_onset_margin_median=float(np.median(cm)),qualified=guard)
    metrics_by={n:metrics(q)for n,q in [('stock',np.zeros_like(v)),('stop_protected',v),('matched_sham',sham),('naive',naive)]}
    return dict(vectors={'stock':np.zeros_like(v),'stop_protected':v,'matched_sham':sham,'naive':naive},metrics=metrics_by,fit_stop_rank=rank,fit_onset_residual_norm=[_norm(q)for q in Ap],fit_onset_norm=[_norm(q)for q in A],fit_n=len(fo),cal_n=len(co),norm_cap=cap,solver=r,fit_groups=[list(g)for g in sorted(fitset)],cal_groups=[list(g)for g in sorted(calset)])

def run(native,trace):
    groups,free,probe=grouped(trace,native);cases={r['prompt']:r for r in native['cases']};out={}
    for i,arm in enumerate(native['arms']):
        rows=groups[i,max(w for a,w in groups if a==i)];post=[r for r in free[i,'post']if r['pos']==0];ids=probe[i];answer=dict(zip(ANSWER,ids[:3]));eos=ids[-1];fit=fit_one(rows,post,ids,native['seed']+i+17);vectors=fit.pop('vectors');test={}
        for name,v in vectors.items():
            wins=0;possible=0;margin=[]
            for row in post:
                if not row['eventful']:continue
                t=answer[cases[row['prompt']]['answer']];s=row['score'];p=s['probe'][str(t)];e=s['probe'][str(eos)];delta=float(np.asarray(row['read'])@v);margin.append(p['score']-e['score']+delta)
                # Conservative full-vocab first-winner certificate: the actual
                # original target rank2 (unique) and EOS winner, only EOS changed.
                potential=s['winner']==eos and p['rank']==2 and p['ties']==1;possible+=int(potential);wins+=int(potential and p['score']>e['score']-delta+1e-5)
            test[name]=dict(held_rows=len(post),rank2_upper_bound=possible,certified_first_winners=wins,margin_median=float(np.median(margin)))
        out[arm]=dict(fit=fit,detached_free=test,qualified_on_CAL=fit['metrics']['stop_protected']['qualified'],native_ticks_added=0,live_write=False)
    return out

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--native',type=Path,required=True);p.add_argument('--trace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();x=run(json.loads(a.native.read_text()),[json.loads(s)for s in a.trace.read_text().splitlines()]);a.out.write_text(json.dumps(x,indent=2));print(json.dumps(x,indent=2))
