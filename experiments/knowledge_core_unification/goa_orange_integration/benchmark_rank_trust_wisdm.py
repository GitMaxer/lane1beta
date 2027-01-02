"""Fresh actor-held predictive task credits under exact finite score-rank trust."""
import argparse,json,time
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from .benchmark_wisdm_phase_residual import CACHE_SHA,OUTER_SHA,INNER_SHA,weight,standard
from .contrastive_orientation import fit_contrastive,dataset
from .benchmark_contrastive_wisdm import select_model
from .rank_trust_path import ProtectedRanking,CreditRanking,select_rank_trust_step,apply_score_step
SEEDS=(27601,27603,27607,27609,27611,27613)
def rows(data,actors,contexts,src,tgt):
    rr=sorted([v for v in data if v['person']in actors and v['activity']in contexts],key=lambda v:(v['person'],v['activity']))
    X=np.asarray([np.mean(v[src+'_invariant'],axis=0)for v in rr]);Y=np.asarray([np.mean(v[tgt+'_invariant'],axis=0)for v in rr]);g=np.asarray([v['person']for v in rr]);a=np.asarray([v['activity']for v in rr])
    return X,Y,g,a
def fit_delta(base,X,Y,g,mode,reg,maxiter=256):
    F,mask,t,w=dataset(X,Y,g,'cross_full');D=X.shape[1];theta=np.array(base.coefficients);base_score=F@theta
    if mode=='compact':
        selected=np.r_[np.arange(D)*D+np.arange(D),np.arange(D*D,D*D+D)]
        H=F[:,:,selected];lo=np.r_[np.full(D,-8.),-theta[D*D:]];hi=np.full(2*D,8.)
    else:
        H=np.zeros((*F.shape[:2],2*D));lo=np.full(2*D,-8.);hi=np.full(2*D,8.)
        for group in sorted(set(g)):
            ids=np.flatnonzero(g==group);v=np.c_[Y[ids],Y[ids]**2]/D;H[ids,:len(ids)]=v[None]
    pos=H[np.arange(len(t)),t]
    def objective(delta):
        scores=base_score+H@delta;logits=np.where(mask,-scores,-np.inf);logZ=logsumexp(logits,axis=1)
        p=np.exp(logits-logZ[:,None]);loss=float(w@(scores[np.arange(len(t)),t]+logZ)+reg*np.mean(delta**2))
        grad=w@(pos-np.einsum('ij,ijk->ik',p,H))+2*reg*delta/len(delta)
        return loss,grad
    opt=minimize(objective,np.zeros(2*D),jac=True,method='L-BFGS-B',bounds=tuple(zip(lo,hi)),options={'maxiter':maxiter,'ftol':1e-10,'gtol':1e-7})
    delta=opt.x.copy()
    def score_delta(x,y):
        if mode=='compact':return (-2*(x*delta[:D])@y.T+np.sum(y*y*delta[D:],axis=1)[None,:])/D
        v=(y@delta[:D]+y*y@delta[D:])/D
        return np.broadcast_to(v[None,:],(len(x),len(y))).copy()
    return score_delta,dict(mode=mode,bytes=delta.nbytes,coefficients=tuple(map(float,delta)),converged=bool(opt.success),steps=int(opt.nit))
def gate_value(X,known_cent,new_cent):
    a=np.min(np.sum((X[:,None]-known_cent[None])**2,axis=-1),axis=1);b=np.min(np.sum((X[:,None]-new_cent[None])**2,axis=-1),axis=1)
    return b/np.maximum(a+b,1e-12)
def build_inventory(X,Y,g,a,base,delta_fn,source,target,gate):
    out=[]
    for group in sorted(set(g)):
        ids=np.flatnonzero(g==group)
        # Match audit is explicit paired row only after scores.
        old=base.score(X[ids],Y[ids],source_view=source,target_view=target);delta=delta_fn(X[ids],Y[ids])
        for i,k in enumerate(ids):out.append(dict(group=str(int(group)),activity=str(a[k]),truth=i,old=tuple(map(float,old[i])),delta=tuple(map(float,delta[i])),gate=bool(gate[k])))
    return out
def metrics(rows,alpha,gated):
    v=defaultdict(list);top=0;change=0;outside=0;outside_values=0;outside_exact=0
    for r in rows:
        use=r['gate'] if gated else True;s=apply_score_step(r['old'],r['delta'],alpha,enabled=use);old=np.array(r['old'])
        rank=int((s<=s[r['truth']]).sum());v[r['group']].append(1./rank);top+=rank==1;change+=int(np.argmin(s)!=np.argmin(old))
        if not use:
            outside+=1;outside_values+=len(s);outside_exact+=len(s)if s.tobytes()==old.tobytes()else 0
    return dict(rows=len(rows),groups=len(v),actor_mrr=float(np.mean([np.mean(z)for z in v.values()])),top1=top,old_winner_changes=change,outside=outside,outside_values=outside_values,outside_exact=outside_exact)
def choose(inv,oldctx,newctx,gated):
    old=[ProtectedRanking(r['old'],r['delta'])for r in inv if r['activity']in oldctx and (r['gate']or not gated)]
    active_new=[r for r in inv if r['activity']in newctx and (r['gate']or not gated)]
    # Include outside-gate unchanged new queries in the same actor-balanced
    # objective; their zero residual contributes a(alpha)-constant rank.
    new=[CreditRanking(r['old'],r['delta']if r['gate']or not gated else (0.,)*len(r['old']),r['truth'],r['group'])for r in inv if r['activity']in newctx]
    if not old or not active_new:return 0.,0.,dict(status='insufficient_calibrated_gate',protected=len(old),credit=len(active_new),cap=0.,intervals=0)
    res=select_rank_trust_step(tuple(old),tuple(new))
    check=[r for r in inv if r['activity']in newctx]
    grid=[a for a in (0.,.125,.25,.5,.75,1.)if a<=res.cap.alpha]
    # Compare actor-balanced new CAL among same gate/old-rank cap.
    best=max(grid,key=lambda a:(metrics(check,a,gated)['actor_mrr'],-a))
    return res.alpha,best,dict(status=res.status,protected=len(old),credit=len(active_new),calibration_rows=len(new),cap=res.cap.alpha,intervals=res.ideal_intervals,protected_pairs=res.cap.boundary_checks,cal_before=res.baseline_mrr,cal_after=res.calibration_mrr)
def run(data,seed,source,target):
    rng=np.random.default_rng(seed);actors=rng.permutation(sorted({z['person']for z in data}));acts=rng.permutation(sorted({z['activity']for z in data}))
    bank,credits,cal,held=actors[:20],actors[20:28],actors[28:36],actors[36:]
    oldctx=set(acts[:12]);newctx=set(acts[12:15]);omit=set(acts[15:]);eligible=oldctx|newctx
    B=rows(data,bank,oldctx,source,target);C=rows(data,credits,eligible,source,target);V=rows(data,cal,eligible,source,target);H=rows(data,held,eligible,source,target)
    # Bank only fit normalization.
    xm,xs=standard(B[0],weight(B[2]));ym,ys=standard(B[1],weight(B[2]))
    norm=lambda z:((z[0]-xm)/xs,(z[1]-ym)/ys,z[2],z[3])
    B,C,V,H=map(norm,(B,C,V,H));bf=np.isin(B[2],bank[:15]);bs=~bf
    sel,_,_,_=select_model(B[0][bf],B[1][bf],B[2][bf],B[0][bs],B[1][bs],B[2][bs],'cross_full',source,target)
    base=fit_contrastive(B[0],B[1],B[2],mode='cross_full',source_view=source,target_view=target,reg=sel.regularization,maxiter=256)
    X,Y,g,a=(np.concatenate((B[k],C[k]))for k in range(4))
    actual=fit_contrastive(X,Y,g,mode='cross_full',source_view=source,target_view=target,reg=base.regularization,maxiter=256)
    def full_delta(x,y):return actual.score(x,y,source_view=source,target_view=target)-base.score(x,y,source_view=source,target_view=target)
    compact,ci=fit_delta(base,X,Y,g,'compact',base.regularization);bias,bi=fit_delta(base,X,Y,g,'bias',base.regularization)
    Sy=Y.copy();mismatch=0
    for actor in credits:
        ids=np.flatnonzero((g==actor)&np.isin(a,list(newctx)))
        if len(ids)>1:Sy[ids]=Y[np.roll(ids,1)];mismatch+=len(ids)
    shuffled,si=fit_delta(base,X,Sy,g,'compact',base.regularization)
    oldmask=np.isin(a,list(oldctx));oldonly,oi=fit_delta(base,X[oldmask],Y[oldmask],g[oldmask],'compact',base.regularization)
    known_cent=np.stack([B[0][B[3]==v].mean(0)for v in sorted(oldctx)]);new_cent=np.stack([C[0][C[3]==v].mean(0)for v in sorted(newctx)])
    gv=gate_value(V[0],known_cent,new_cent);gh=gate_value(H[0],known_cent,new_cent);vold=np.isin(V[3],list(oldctx));vnew=~vold
    thresholds=[]
    for th in (.25,.35,.45,.55,.65,.75):
        cov=float(np.mean(gv[vnew]<=th));false=float(np.mean(gv[vold]<=th))
        if false<=.35:thresholds.append((cov,-false,-th))
    threshold=-max(thresholds)[2]if thresholds else -1.
    gateV=gv<=threshold;gateH=gh<=threshold;results=[]
    out_rows={}
    for name,fn,info in [('actual_full',full_delta,dict(bytes=actual.model_bytes,converged=actual.converged)),('compact',compact,ci),('bias',bias,bi),('shuffled_compact',shuffled,si),('old_only_compact',oldonly,oi)]:
        iv=build_inventory(*V,base,fn,source,target,gateV);ih=build_inventory(*H,base,fn,source,target,gateH)
        for gated in (False,True)if name=='actual_full'else(True,):
            alpha,grid,proof=choose(iv,oldctx,newctx,gated)
            for path,step in [('base',0.),('unrestricted',1.),('exact_trust',alpha),('grid_trust',grid)]:
                vo=[r for r in iv if r['activity']in oldctx];vn=[r for r in iv if r['activity']in newctx];ho=[r for r in ih if r['activity']in oldctx];hn=[r for r in ih if r['activity']in newctx]
                results.append(dict(arm=name,gated=gated,path=path,alpha=step,proof=proof,cal_old=metrics(vo,step,gated),cal_new=metrics(vn,step,gated),held_old=metrics(ho,step,gated),held_new=metrics(hn,step,gated),model_delta_bytes=info['bytes'],fit_info=info))
    return dict(seed=seed,source=source,target=target,known=sorted(oldctx),revised=sorted(newctx),omitted=sorted(omit),source_gate_threshold=threshold,gate_cal_old=int(np.sum(gateV&vold)),gate_cal_new=int(np.sum(gateV&vnew)),
        gate_held_old=int(np.sum(gateH&np.isin(H[3],list(oldctx)))),gate_held_new=int(np.sum(gateH&np.isin(H[3],list(newctx)))),base_bytes=base.model_bytes,gate_bytes=known_cent.nbytes+new_cent.nbytes,base_converged=base.converged,shuffled=mismatch,results=results)
def main():
    a=argparse.ArgumentParser();a.add_argument('--cache',type=Path,required=True);p=a.parse_args();raw=p.cache.read_bytes();assert sha256(raw.rstrip(b'\n')).hexdigest()==CACHE_SHA;data=json.loads(raw);assert data['outer_sha']==OUTER_SHA and data['inner_sha']==INNER_SHA
    result=[]
    for seed in SEEDS:
        for s,t in (('phone','watch'),('watch','phone')):
            result.append(run(data['rows'],seed,s,t));print(seed,s,file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(cache_sha=CACHE_SHA,outer_sha=OUTER_SHA,inner_sha=INNER_SHA,panels=result),indent=2,allow_nan=False))
if __name__=='__main__':main()
