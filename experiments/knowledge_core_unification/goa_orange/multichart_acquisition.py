"""Two observed source charts, common target overlap and matched map budget.

Two separately fitted source maps share one target basis derived from the
same actual target anchors; not independent evidence votes. Fusion weights
learned only from whole-FIT-actor holdouts. Joint and late fusion retain
exactly the same number of serving coefficients. No unknown target filling
except explicitly labelled numerical diagnostic.
"""
from __future__ import annotations
from dataclasses import dataclass,field
from time import perf_counter
import numpy as np
from .benchmark_wisdm_interspace import weights,moments,fit_ridge
from .ridge_selection import CHOICES

ALPHAS=(0.,.25,.5,.75,1.)

@dataclass(frozen=True)
class MultiChartMap:
    kind:str
    input_charts:tuple[int,...]
    input_widths:tuple[int,...]
    source_mean:np.ndarray
    source_scale:np.ndarray
    target_mean:np.ndarray
    target_scale:np.ndarray
    basis:np.ndarray
    matrix:np.ndarray
    translation:np.ndarray
    fractions:tuple[float,...]
    alpha:float|None
    fit_loss:float
    execution_permitted:bool=field(default=False,init=False)

    def __post_init__(self):
        if len(self.input_charts)!=len(self.input_widths)or any(type(w)is not int or w<1 for w in self.input_widths):raise ValueError("exact chart widths")
        for k in ("source_mean","source_scale","target_mean","target_scale","basis","matrix","translation"):
            a=np.asarray(getattr(self,k),dtype="<f8")
            if not np.isfinite(a).all():raise ValueError("finite model")
            object.__setattr__(self,k,np.frombuffer(a.tobytes(),dtype="<f8").reshape(a.shape))
        d=sum(self.input_widths);r,t=self.basis.shape
        if self.source_mean.shape!=(d,)or self.source_scale.shape!=(d,)or self.target_mean.shape!=(t,)or self.target_scale.shape!=(t,)or self.matrix.shape!=(d,r)or self.translation.shape!=(r,)or np.any(self.source_scale<=0)or np.any(self.target_scale<=0)or not np.allclose(self.basis@self.basis.T,np.eye(r),atol=2e-10,rtol=0):raise ValueError("compatible exact source/target overlap")

    @property
    def rank(self):return self.basis.shape[0]
    @property
    def unknown_target_rank(self):return self.basis.shape[1]-self.rank
    @property
    def map_bytes(self):return sum(a.nbytes for a in (self.source_mean,self.source_scale,self.target_mean,self.target_scale,self.basis,self.matrix,self.translation))
    def overlap(self,*charts):
        if len(charts)!=len(self.input_charts):raise ValueError('all selected observed source charts required')
        arrays=tuple(np.asarray(v,float)for v in charts)
        if any(v.ndim not in (1,2)or v.shape[-1]!=w or v.shape[:-1]!=arrays[0].shape[:-1]for v,w in zip(arrays,self.input_widths,strict=True)):raise ValueError('exact chart shapes/order')
        x=np.concatenate(arrays,axis=-1)
        if x.shape[-1]!=len(self.source_mean)or not np.isfinite(x).all():raise ValueError('exact observed source coordinates')
        return ((x-self.source_mean)/self.source_scale)@self.matrix+self.translation
    def target_overlap(self,Y):return ((np.asarray(Y)-self.target_mean)/self.target_scale)@self.basis.T
    def diagnostic(self,*charts):return (self.overlap(*charts)@self.basis)*self.target_scale+self.target_mean


def _panel(A,B,Y,g,rank):
    w=weights(g);am,as_=moments(A,w);bm,bs=moments(B,w);ym,ys=moments(Y,w)
    x=(A-am)/as_;b=(B-bm)/bs;y=(Y-ym)/ys
    _,s,vt=np.linalg.svd(y*np.sqrt(w)[:,None],full_matrices=False)
    if len(s)<rank or s[rank-1]<=max(s[0],1.)*1e-10:raise ValueError('target observed rank insufficient')
    basis=vt[:rank];z=y@basis.T
    return x,b,z,basis,am,as_,bm,bs,ym,ys


def fit_multichart(A,B,Y,g,rank=2):
    start=perf_counter();A,B,Y,g=map(np.asarray,(A,B,Y,g))
    if (A.ndim!=2 or B.ndim!=2 or Y.ndim!=2 or len(A)!=len(B)or len(A)!=len(Y)or g.shape!=(len(A),)
        or g.dtype.kind not in 'iu' or len(set(g))<rank+3 or not 1<=rank<=min(A.shape[1],B.shape[1],Y.shape[1])
        or not all(np.isfinite(v).all()for v in (A,B,Y))):raise ValueError('finite independent FIT paired chart rows')
    groups=sorted(set(g));preds={k:{f:[]for f in CHOICES}for k in ('A','B','joint')};ys=[]
    for u in groups:
        keep=g!=u;x,b,z,Q,am,as_,bm,bs,ym,scale=_panel(A[keep],B[keep],Y[keep],g[keep],rank)
        va=(A[~keep]-am)/as_;vb=(B[~keep]-bm)/bs;v=((Y[~keep]-ym)/scale)@Q.T;ys.append(v)
        for k,train,test in (('A',x,va),('B',b,vb),('joint',np.column_stack((x,b)),np.column_stack((va,vb)))):
            for f in CHOICES:
                M,t=fit_ridge(train,z,g[keep],f);preds[k][f].append(test@M+t)
    score=lambda v:float(np.mean([np.mean((p-y)**2)for p,y in zip(v,ys,strict=True)]))
    fractions={k:min(CHOICES,key=lambda f:score(v[f]))for k,v in preds.items()};loss={k:score(preds[k][f])for k,f in fractions.items()}
    pa=preds['A'][fractions['A']];pb=preds['B'][fractions['B']]
    loss_alpha={a:score([a*x+(1-a)*y for x,y in zip(pa,pb,strict=True)])for a in ALPHAS};alpha=min(ALPHAS,key=lambda a:loss_alpha[a])
    x,b,z,Q,am,as_,bm,bs,ym,ys=_panel(A,B,Y,g,rank)
    ma,ta=fit_ridge(x,z,g,fractions['A']);mb,tb=fit_ridge(b,z,g,fractions['B']);mj,tj=fit_ridge(np.column_stack((x,b)),z,g,fractions['joint'])
    common=dict(target_mean=ym,target_scale=ys,basis=Q)
    chartA=MultiChartMap('single_A',(0,),(A.shape[1],),am,as_,**common,matrix=ma,translation=ta,fractions=(float(fractions['A']),),alpha=None,fit_loss=loss['A'])
    chartB=MultiChartMap('single_B',(1,),(B.shape[1],),bm,bs,**common,matrix=mb,translation=tb,fractions=(float(fractions['B']),),alpha=None,fit_loss=loss['B'])
    means=np.r_[am,bm];scales=np.r_[as_,bs]
    joint=MultiChartMap('joint',(0,1),(A.shape[1],B.shape[1]),means,scales,**common,matrix=mj,translation=tj,fractions=(float(fractions['joint']),),alpha=None,fit_loss=loss['joint'])
    def fusion(a,kind):
        return MultiChartMap(kind,(0,1),(A.shape[1],B.shape[1]),means,scales,**common,matrix=np.vstack((a*ma,(1-a)*mb)),translation=a*ta+(1-a)*tb,
                             fractions=(float(fractions['A']),float(fractions['B'])),alpha=a,fit_loss=loss_alpha[a])
    fixed=fusion(.5,'fusion_equal');adaptive=fusion(alpha,'fusion_fit')
    assert joint.map_bytes==fixed.map_bytes==adaptive.map_bytes
    best=chartA if loss['A']<=loss['B']else chartB
    return dict(single_A=chartA,single_B=chartB,single_fit_best=best,joint=joint,fusion_equal=fixed,fusion_fit=adaptive),1000*(perf_counter()-start)
