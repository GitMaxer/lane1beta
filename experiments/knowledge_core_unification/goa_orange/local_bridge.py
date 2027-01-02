"""Source-only local B chart geometry with bounded residual operators.

No A-C paired FIT anchor, no hidden B reconstruction. A local chart
is eligible only inside a measured common B convex-support inner ball.
Outside all eligible charts the local result refuses; optional global
prediction is separate fallback, not a local authority claim.
"""
from dataclasses import dataclass,field,replace
from hashlib import sha256
import numpy as np
from scipy.spatial import ConvexHull,QhullError
from scipy.optimize import linprog
from .benchmark_wisdm_interspace import weights,moments
from .disjoint_bridge import _check
from .shared_latent_bridge import fit_shared_latent,LatentBridge

@dataclass(frozen=True)
class LocalResidual:
    center:np.ndarray
    radius:float
    bias:np.ndarray
    left:np.ndarray|None
    right:np.ndarray|None
    fit_groups1:tuple
    fit_groups2:tuple
    execution_permitted:bool=field(default=False,init=False)
    def predict(self,z):
        z=np.asarray(z,float)
        if self.left is None:return np.broadcast_to(self.bias,(len(z),len(self.bias)))
        return ((z-self.center)@self.left)[:,None]*self.right+self.bias
    @property
    def model_bytes(self):
        return self.center.nbytes+8+self.bias.nbytes+(self.left.nbytes+self.right.nbytes if self.left is not None else 0)

@dataclass(frozen=True)
class LocalBridge:
    base:LatentBridge
    locals:tuple[LocalResidual,...]
    requested_clusters:int
    neighborhood:str
    route:str
    residual_kind:str
    shrink:float
    collapsed_clusters:int
    execution_permitted:bool=field(default=False,init=False)
    def predict(self,x):
        z,_=self.base.latent_prediction(x);global_pred=self.base.right.predict(z)
        if not self.locals:return global_pred,np.zeros(len(z),bool),np.empty((len(z),0)),global_pred
        dist=np.stack([np.linalg.norm(z-v.center,axis=1)for v in self.locals],axis=1);rad=np.asarray([v.radius for v in self.locals])
        eligible=dist<=rad[None,:];active=np.any(eligible,axis=1)
        if self.route=='hard':
            rank=np.where(eligible,dist/rad[None,:],np.inf);idx=np.argmin(rank,axis=1)
            w=np.zeros_like(dist);w[np.flatnonzero(active),idx[active]]=1.
        else:
            # Compact relative-distance kernel; no free learned gate
            # temperature beyond explicit unit normalized chart geometry.
            w=np.where(eligible,np.exp(-((dist/rad[None,:])**2)),0.);den=w.sum(1,keepdims=True)
            w=np.divide(w,den,out=np.zeros_like(w),where=den>0)
        e=sum((w[:,i,None]*v.predict(z)for i,v in enumerate(self.locals)),np.zeros_like(global_pred))
        out=global_pred.copy();out[active]+=e[active]
        return out,active,w,global_pred
    @property
    def model_bytes(self):return self.base.model_bytes+sum(v.model_bytes for v in self.locals)
    @property
    def retained_numeric_bytes(self):return self.base.retained_numeric_bytes+sum(v.model_bytes for v in self.locals)
    @property
    def digest(self):
        h=sha256(repr((self.base.payload_digest,self.requested_clusters,self.neighborhood,self.route,self.residual_kind,self.shrink,self.collapsed_clusters)).encode())
        for v in self.locals:
            h.update(repr((v.radius,v.fit_groups1,v.fit_groups2)).encode())
            for x in (v.center,v.bias,v.left,v.right):
                if x is not None:h.update(repr(x.shape).encode()+x.tobytes())
        return h.hexdigest()

def _kmeans(Z,g,cohort,k):
    # Source geometry only. Equal cohort mass, equal group mass within
    # each cohort; deterministic farthest initial centers and exact
    # chart tie-order. No C target-coordinate values.
    w=np.zeros(len(Z))
    for c in (0,1):
        m=cohort==c;w[m]=.5*weights(g[m])
    center=w@Z;d=np.sum((Z-center)**2,axis=1);idx=int(np.argmax(d));cent=[Z[idx].copy()]
    while len(cent)<k:
        d=np.min(np.sum((Z[:,None,:]-np.asarray(cent)[None,:,:])**2,axis=2),axis=1);idx=int(np.argmax(d))
        if d[idx]<1e-14:break
        cent.append(Z[idx].copy())
    cent=np.asarray(cent)
    for _ in range(50):
        dist=np.sum((Z[:,None,:]-cent[None,:,:])**2,axis=2);lab=np.argmin(dist,axis=1);new=[]
        for i in range(len(cent)):
            m=lab==i
            if not m.any():new.append(cent[i])
            else:new.append((w[m]/w[m].sum())@Z[m])
        new=np.asarray(new)
        if np.max(np.abs(new-cent))<=1e-10:cent=new;break
        cent=new
    return cent,np.argmin(np.sum((Z[:,None,:]-cent[None,:,:])**2,axis=2),axis=1)

def _hull_planes(Z):
    d=Z.shape[1]
    if d==1:
        lo=float(Z[:,0].min());hi=float(Z[:,0].max())
        if hi-lo<=1e-8:return None
        return np.array([[1.],[-1.]]),np.array([hi,-lo])
    if len(Z)<=d:return None
    try:h=ConvexHull(Z)
    except QhullError:return None
    A=h.equations[:,:-1];b=-h.equations[:,-1];n=np.linalg.norm(A,axis=1)
    if np.any(n<=1e-12):return None
    return A/n[:,None],b/n

def _inner_ball(Z1,Z2):
    """Largest numerically verified ball in both measured convex hulls.

    A conservative inner support, not exact hull membership or evidence
    of physical truth. No point inferred from missing observations.
    """
    a=_hull_planes(Z1);b=_hull_planes(Z2)
    if a is None or b is None:return None
    A=np.vstack((a[0],b[0]));rhs=np.r_[a[1],b[1]];d=Z1.shape[1]
    if d==1:
        lo=max(float(Z1[:,0].min()),float(Z2[:,0].min()));hi=min(float(Z1[:,0].max()),float(Z2[:,0].max()));c=np.array([(lo+hi)/2]);r=(hi-lo)/2
    else:
        f=np.r_[np.zeros(d),-1.];res=linprog(f,A_ub=np.column_stack((A,np.ones(len(A)))),b_ub=rhs,bounds=[(None,None)]*d+[(0,None)],method='highs')
        if not res.success:return None
        c=res.x[:-1];r=float(res.x[-1])
    # Explicit safety margin, independently verify all supplied hull
    # halfspaces after numeric LP; exact geometric claim not made.
    rad=float(min(r,float(np.min(rhs-A@c))))-1e-8
    if not np.isfinite(rad)or rad<=1e-7 or np.any(A@c+rad>rhs):return None
    return c,rad

def fit_local_bridge(A,B1,B2,C,*,rank=1,kind='whitened_sum',clusters=2,neighborhood='voronoi',route='hard',residual_kind='constant',shrink=1.,budget=None,minimum_groups=2):
    _check(A,B1,B2,C)
    if (type(clusters)is not int or not 1<=clusters<=4 or neighborhood not in ('voronoi','overlap')or route not in ('hard','soft')or residual_kind not in ('constant','rank1')or type(shrink)not in (int,float)or not 0<shrink<=1
        or type(minimum_groups)is not int or minimum_groups<2 or type(budget)is not int or budget<1):raise ValueError('explicit bounded local gate/budget')
    base=fit_shared_latent(A,B1,B2,C,kind,rank,mode='raw',budget=budget)
    Z1=B1.values@base.basis+base.origin;Z2=B2.values@base.basis+base.origin;g1=np.asarray(B1.groups);g2=np.asarray(B2.groups)
    pool=np.vstack((Z1,Z2));gg=np.r_[g1,g2];cohort=np.r_[np.zeros(len(g1),int),np.ones(len(g2),int)]
    centers,labels=_kmeans(pool,gg,cohort,clusters);dist=np.sum((pool[:,None,:]-centers[None,:,:])**2,axis=2)
    if neighborhood=='voronoi':members=np.eye(len(centers),dtype=bool)[labels]
    else:
        nearest=dist.min(1);margin=.25*float(np.median(nearest))
        # Explicit source-only overlapping neighborhoods; no C label
        # changes membership. Convex support balls still verified in
        # BOTH actual cohorts separately for every local chart.
        members=dist<=2.*nearest[:,None]+margin
    E=C.values-base.right.predict(Z2);locals=[]
    for i in range(len(centers)):
        m1=members[:len(g1),i];m2=members[len(g1):,i];groups1=tuple(sorted(set(g1[m1])));groups2=tuple(sorted(set(g2[m2])))
        if min(len(groups1),len(groups2))<minimum_groups:continue
        support=_inner_ball(Z1[m1],Z2[m2])
        if support is None:continue
        center,radius=support;w=weights(g2[m2]);z=Z2[m2]-center;e=E[m2];mx=w@z;my=w@e
        left=right=None;bias=my
        if residual_kind=='rank1':
            xx=z-mx;yy=e-my;W=np.linalg.solve(xx.T@(w[:,None]*xx)+.1*np.eye(rank),xx.T@(w[:,None]*yy))
            U,S,V=np.linalg.svd(W,full_matrices=False);left=U[:,0]*S[0];right=V[0];bias=my-(mx@left)*right
        if right is not None:right=right*shrink
        locals.append(LocalResidual(center,radius,bias*shrink,left,right,tuple(map(int,groups1)),tuple(map(int,groups2))))
    model=LocalBridge(base,tuple(locals),clusters,neighborhood,route,residual_kind,float(shrink),clusters-len(locals))
    if model.model_bytes>budget:raise ValueError('exact local serving parameter cap')
    return model

def replace_local_residual(model,index,*,new_bias):
    """Detached controlled coefficient intervention, not an HKB write.

    Global base and every other local chart unchanged. Hard disjoint
    route decisions outside replaced chart remain exact; soft overlap
    has explicitly local weighted influence, not universal isolation.
    """
    if type(model)is not LocalBridge or type(index)is not int or not 0<=index<len(model.locals):raise ValueError('explicit local residual index')
    b=np.asarray(new_bias,float)
    if b.shape!=model.locals[index].bias.shape or not np.isfinite(b).all():raise ValueError('finite local coefficient')
    rows=tuple(replace(v,bias=b.copy())if i==index else v for i,v in enumerate(model.locals))
    return replace(model,locals=rows)

def local_variant(model,route,shrink):
    """Same fitted source charts/target residuals, deterministic fixed
    serving choice. No refit or held selection implied."""
    if type(model)is not LocalBridge or route not in ('hard','soft')or type(shrink)not in (int,float)or not 0<shrink<=1:raise ValueError('explicit local variant')
    ratio=shrink/model.shrink
    rows=tuple(replace(v,bias=v.bias*ratio,right=v.right*ratio if v.right is not None else None)for v in model.locals)
    return replace(model,locals=rows,route=route,shrink=float(shrink))

@dataclass(frozen=True)
class BudgetContextMean:
    """Compact direct common-label control at the exact local serving cap.

    Source and target centroid compression FIT only, no paired A-C
    rows, no observed target complement. Approximate float32 storage.
    """
    source_mean:np.ndarray
    source_scale:np.ndarray
    source_basis:np.ndarray|None
    source_centroids:np.ndarray
    target_origin:np.ndarray|None
    target_basis:np.ndarray|None
    target_codes:np.ndarray
    labels:tuple
    temperature:np.float32
    threshold:np.float32
    execution_permitted:bool=field(default=False,init=False)
    def predict(self,x):
        z=(np.asarray(x,float)-self.source_mean)/self.source_scale
        if self.source_basis is not None:z=z@self.source_basis
        d=np.sum((z[:,None,:]-self.source_centroids[None,:,:])**2,axis=2);scores=-d/float(self.temperature);scores-=scores.max(axis=1,keepdims=True)
        p=np.exp(scores);p/=p.sum(1,keepdims=True);y=p@self.target_codes
        if self.target_basis is not None:y=y@self.target_basis+self.target_origin
        return y,np.min(d,axis=1)<=self.threshold
    @property
    def model_bytes(self):
        return sum(x.nbytes for x in (self.source_mean,self.source_scale,self.source_basis,self.source_centroids,self.target_origin,self.target_basis,self.target_codes)if x is not None)+8+sum(len(str(x).encode())for x in self.labels)
    @property
    def digest(self):
        h=sha256(repr((self.labels,float(self.temperature),float(self.threshold))).encode())
        for x in (self.source_mean,self.source_scale,self.source_basis,self.source_centroids,self.target_origin,self.target_basis,self.target_codes):
            if x is not None:h.update(repr(x.shape).encode()+x.tobytes())
        return h.hexdigest()

def fit_budget_context_mean(A,C,act1,act2,budget):
    from .disjoint_bridge import _centroids
    a1,a2=np.asarray(act1),np.asarray(act2);classes=tuple(sorted(set(a1)&set(a2)))
    if len(classes)<2:raise ValueError('explicit shared FIT context labels')
    m=np.isin(a1,classes);X=A.values[m];g=np.asarray(A.groups)[m];a1=a1[m];d=X.shape[1];k=len(classes)
    mu,sc=moments(X,weights(g));Z=(X-mu)/sc;center=_centroids(Z,g,a1,classes)
    tg=np.asarray(C.groups);T=_centroids(C.values,tg,a2,classes);tm,ts=moments(C.values,weights(tg));TC=(T-tm)/ts
    _,_,Vs=np.linalg.svd(np.sqrt(weights(g))[:,None]*Z,full_matrices=False)
    _,_,Vt=np.linalg.svd(TC,full_matrices=False)
    choices=[]
    for rs in range(1,d+1):
        for rt in range(1,d+1):
            Ps=None if rs==d else Vs[:rs].T
            Pt=None if rt==d else Vt[:rt].T
            if Pt is not None and Pt.shape[1]!=rt:continue
            cs=center if Ps is None else center@Ps
            codes=T if Pt is None else TC@Pt
            cbasis=None if Pt is None else Pt.T*ts[None,:]
            orig=None if Pt is None else tm
            src_err=0. if Ps is None else float(np.mean((center-cs@Ps.T)**2))
            tgt_err=0. if Pt is None else float(np.mean((TC-codes@Pt.T)**2))
            def f32(x):return None if x is None else np.asarray(x,dtype='<f4')
            draft=BudgetContextMean(f32(mu),f32(sc),f32(Ps),f32(cs),f32(orig),f32(cbasis),f32(codes),classes,np.float32(1.),np.float32(0.))
            if draft.model_bytes<=budget:choices.append((src_err+tgt_err,rs+rt,rs,rt,draft))
    if not choices:raise ValueError('label comparator cannot fit byte cap')
    _,_,_,_,best=min(choices,key=lambda p:(p[0],-p[1],-p[2],-p[3]));Y=Z if best.source_basis is None else Z@best.source_basis
    temps=(.25,1.,4.,16.);loss=[];dd=[]
    for v in sorted(set(g)):
        train=g!=v;valid=~train
        if not set(classes)<=set(a1[train]):continue
        ct=_centroids(Y[train],g[train],a1[train],classes);dist=np.sum((Y[valid,None,:]-ct[None,:,:])**2,axis=2);idx=np.asarray([classes.index(q)for q in a1[valid]])
        dd.extend(np.min(dist,axis=1));row=[]
        for temp in temps:
            z=-dist/temp;z-=z.max(axis=1,keepdims=True);p=np.exp(z);p/=p.sum(1,keepdims=True);row.append(float(np.mean(-np.log(np.maximum(p[np.arange(len(idx)),idx],1e-300)))))
        loss.append(row)
    if not loss:raise ValueError('source context group validation unavailable')
    return replace(best,temperature=np.float32(temps[int(np.argmin(np.mean(loss,axis=0)))]),threshold=np.float32(np.quantile(dd,.90)))
