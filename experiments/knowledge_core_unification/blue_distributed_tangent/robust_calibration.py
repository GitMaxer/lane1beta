"""Research-only robust manifold discovery from noisy witnessed FIT.
Principal component pursuit initialization plus bounded masked affine ALS.
All selection on FIT; independent CAL strictly checks exact sparse-residual
encoding. No alteration of observed facts. This is not a robust-PCA theorem
for these coherent typed fields; failure is a valid outcome.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode,require
from .memory import free
from .manifold import Chart,evidence_panels,EPS,_issue_chart

def pcp(x,*,steps=500,group=True):
    """Augmented-Lagrangian nuclear + sparse penalty; last column fixed affine 1."""
    d=np.column_stack((x,np.ones(len(x))))
    lam=1/np.sqrt(max(d.shape))
    mu=1.25/max(np.linalg.norm(d,2),1e-12)
    y=d/max(np.linalg.norm(d,2),np.max(abs(d))/lam)
    l=np.zeros_like(d);s=np.zeros_like(d);base=np.linalg.norm(d)
    for it in range(1,steps+1):
        u,v,w=np.linalg.svd(d-s+y/mu,full_matrices=False)
        l=(u*np.maximum(v-1/mu,0))@w
        z=d-l+y/mu
        if group:
            zz=z[:,:-1].reshape(len(x),-1,3)
            norms=np.linalg.norm(zz,axis=-1,keepdims=True)
            fac=np.maximum(0,1-lam*np.sqrt(3)/mu/np.maximum(norms,1e-300))
            s[:,:-1]=(zz*fac).reshape(x.shape)
        else:s[:,:-1]=np.sign(z[:,:-1])*np.maximum(abs(z[:,:-1])-lam/mu,0)
        s[:,-1]=0
        residual=d-l-s
        if np.linalg.norm(residual)<=1e-9*base:break
        y+=mu*residual;mu=min(mu*1.35,1e9)
    return l[:,:-1],s[:,:-1],it,float(np.linalg.norm(residual)/base)

def _mask_from_residual(r,max_outliers):
    norm=np.linalg.norm(r.reshape(len(r),-1,3),axis=-1)
    bad=np.argsort(norm,axis=1)[:,-max_outliers:]
    mask=np.ones(norm.shape,dtype=bool);mask[np.arange(len(r))[:,None],bad]=False
    return mask

def _complete(x,initial,initial_residual,rank,max_outliers,iterations=400):
    """Grouped masked ALS. Masks chosen on FIT residual, not ground-truth noise.
    Keep the affine mean, learn coordinates and basis jointly.
    """
    mean=initial.mean(0);_,_,v=np.linalg.svd(initial-mean,full_matrices=False);a=v[:rank].T
    reconstruction=mean+(x-mean)@a@a.T
    mask=_mask_from_residual(initial_residual,max_outliers)
    history=[];best=(float("inf"),mean,a)
    for it in range(iterations):
        keep=np.repeat(mask,3,axis=1);coeff=np.zeros((len(x),rank))
        groups={}
        for i,k in enumerate(keep):groups.setdefault(k.tobytes(),[]).append(i)
        valid=True
        for indices in groups.values():
            k=keep[indices[0]]
            if k.sum()<rank:valid=False;break
            z,_,r,_=np.linalg.lstsq(a[k],(x[indices][:,k]-mean[k]).T,rcond=1e-12)
            if r!=rank:valid=False;break
            coeff[indices]=z.T
        if not valid:break
        z=np.column_stack((np.ones(len(x)),coeff));new=np.zeros((rank+1,x.shape[1]))
        for j in range(mask.shape[1]):
            k=mask[:,j]
            if k.sum()<rank+1:valid=False;break
            fit,_,r,_=np.linalg.lstsq(z[k],x[k,3*j:3*j+3],rcond=1e-12)
            if r!=rank+1:valid=False;break
            new[:,3*j:3*j+3]=fit
        if not valid:break
        mean=new[0];a,r=np.linalg.qr(new[1:].T)
        reconstruction=mean+coeff@r.T@a.T
        residual=x-reconstruction
        err=float(np.max(abs(residual[keep])))
        if err<best[0]:best=(err,mean.copy(),a.copy())
        if it%20==0:history.append(err)
        if err<1e-11:break
        # A small deterministic update cadence; never see CAL/HELD here.
        if it%10==9:mask=_mask_from_residual(residual,max_outliers)
    return best,tuple(history),it+1

@dataclass(frozen=True)
class RobustFit:
    chart:Chart|None
    trials:tuple
    pcp_iters:int
    pcp_error:float
    chosen_rank:int|None

def fit_robust(calibration,location,predicate,*,max_outliers=1,rank_grid=(4,8,12)):
    require(type(max_outliers)is int and 1<=max_outliers<=2,"bounded robust support")
    location,epoch,train,cal,groups,pins=evidence_panels(calibration,location,predicate)
    x=np.stack([free(f) for f in train])
    l,s,it,err=pcp(x);trials=[];candidates=[]
    route=location+(predicate,*calibration.roles[predicate]);binding=(calibration._owner,calibration._atlas,epoch)
    for rank in rank_grid:
        if not 0<rank<x.shape[1]-3*max_outliers:continue
        (fiterr,mean,a),hist,iterations=_complete(x,l,s,rank,max_outliers)
        proof=sha256(encode([calibration._owner.namespace,pins,"robust-v1",rank,max_outliers])).hexdigest()
        p=Chart(calibration,epoch,route,train[0].mask,rank,mean.astype("<f8").tobytes(),a.astype("<f8").tobytes(),
                True,float(fiterr if np.isfinite(fiterr) else 1e100),0.,groups,proof,"",binding)
        chart=Chart(calibration,epoch,route,p.mask,rank,p.mean,p.axes,True,p.fit_error,0.,groups,proof,p.computed(),binding)
        matched=sum(chart.project_sparse(f,max_outliers) is not None for f in train)
        receipt=dict(rank=rank,fit_max_inlier_error=p.fit_error,fit_exact=matched,fit_total=len(train),iterations=iterations,history=list(hist))
        trials.append(receipt);candidates.append((matched,rank,chart))
    # Choose lowest rank with >=90% exact FIT sparse coverage. Do not select
    # a promising CAL result after a failed FIT qualification.
    qualified=[c for c in candidates if c[0]>=.9*len(train)]
    if not qualified:return RobustFit(None,tuple(trials),it,err,None)
    matched,rank,chart=min(qualified,key=lambda r:(r[1],-r[0]))
    cal_good=0;cal_error=0.
    for f in cal:
        z=chart.project_sparse(f,max_outliers)
        if z is None:continue
        coeff,mask=z;e=float(np.max(abs(chart.expand_sparse(coeff,mask)-free(f))))
        if e<=EPS:cal_good+=1;cal_error=max(cal_error,e)
    trials.append(dict(chosen_rank=rank,cal_exact=cal_good,cal_total=len(cal),cal_error=cal_error,accepted=cal_good>=.9*len(cal)))
    if cal_good<.9*len(cal):return RobustFit(None,tuple(trials),it,err,rank)
    p=Chart(calibration,epoch,route,chart.mask,rank,chart.mean,chart.axes,True,chart.fit_error,cal_error,groups,chart.proof,"",binding)
    chart=Chart(calibration,epoch,route,p.mask,rank,p.mean,p.axes,True,p.fit_error,cal_error,groups,p.proof,p.computed(),binding)
    _issue_chart(chart)
    require(chart.current(),"concurrent robust calibration")
    return RobustFit(chart,tuple(trials),it,err,rank)
