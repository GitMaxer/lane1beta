"""Explicit learned A→B→C from disjoint actual actor-group supports.

No A/C paired FIT observations. Learned predictions only, no source
truth, graph discovery, or fabricated missing target coordinates.
"""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from .support_composition import ChartRows,fit_pair,subset
from .benchmark_wisdm_interspace import weights,moments

def _check(A,B1,B2,C):
    if any(type(x)is not ChartRows for x in (A,B1,B2,C))or A.ids!=B1.ids or A.groups!=B1.groups or B2.ids!=C.ids or B2.groups!=C.groups or len({x.values.shape[1]for x in (A,B1,B2,C)})!=1:raise ValueError('explicit paired A-B and B-C rows')
    if set(A.ids)&set(C.ids)or set(A.groups)&set(C.groups):raise ValueError('bridge FIT supports must be actual actor-disjoint')
    if len(set(A.groups))<3 or len(set(C.groups))<3:raise ValueError('insufficient disjoint independent FIT groups per hop')

@dataclass(frozen=True)
class MarginalMap:
    W:np.ndarray
    b:np.ndarray
    kind:str
    execution_permitted:bool=field(default=False,init=False)
    def predict(self,x):
        x=np.asarray(x,float)
        if self.kind=='identity':return x.copy()
        if self.kind=='mean':return np.broadcast_to(self.b,x.shape).copy()
        if self.kind=='diag':return x*self.W+self.b
        return x@self.W+self.b
    @property
    def model_bytes(self):return self.W.nbytes+self.b.nbytes

def marginal_map(A,C,kind):
    if kind not in ('identity','diag','coral','mean'):raise ValueError('explicit marginal control')
    X,Y=A.values,C.values;wx,wy=weights(np.asarray(A.groups)),weights(np.asarray(C.groups));mx,sx=moments(X,wx);my,sy=moments(Y,wy);d=X.shape[1]
    if kind=='identity':W=np.empty(0);b=np.empty(0)
    elif kind=='mean':W=np.empty(0);b=my
    elif kind=='diag':W=sy/sx;b=my-mx*W
    else:
        xx=(X-mx)/sx;yy=(Y-my)/sy
        cx=xx.T@(wx[:,None]*xx)+.01*np.eye(d);cy=yy.T@(wy[:,None]*yy)+.01*np.eye(d)
        vx,U=np.linalg.eigh(cx);vy,V=np.linalg.eigh(cy)
        W=((U/np.sqrt(vx)[None,:])@U.T@((V*np.sqrt(vy)[None,:])@V.T))/sx[:,None]*sy[None,:];b=my-mx@W
    return MarginalMap(W,b,kind)

@dataclass(frozen=True)
class SourceContext:
    source_mean:np.ndarray
    source_scale:np.ndarray
    labels:tuple
    centroids:np.ndarray
    temperature:float
    outlier_threshold:float
    execution_permitted:bool=field(default=False,init=False)
    def probabilities(self,x):
        z=(np.asarray(x,float)-self.source_mean)/self.source_scale
        d=np.sum((z[:,None,:]-self.centroids[None,:,:])**2,axis=2);scores=-d/self.temperature;scores-=scores.max(axis=1,keepdims=True)
        p=np.exp(scores);p/=p.sum(1,keepdims=True)
        return p,np.min(d,axis=1)<=self.outlier_threshold
    @property
    def model_bytes(self):return self.source_mean.nbytes+self.source_scale.nbytes+self.centroids.nbytes+16+sum(len(str(x).encode())for x in self.labels)

def _centroids(X,groups,labels,classes):
    return np.asarray([weights(groups[labels==v])@X[labels==v]for v in classes])

def fit_source_context(A,act):
    X=A.values;g=np.asarray(A.groups);act=np.asarray(act)
    if len(act)!=len(X):raise ValueError('exact explicit source context row binding')
    classes=tuple(sorted(set(act)));mu,s=moments(X,weights(g));Z=(X-mu)/s;cent=_centroids(Z,g,act,classes)
    # Choose temperature using ONLY FIT A leave-actor context prediction,
    # never B/C targets, CAL or held query labels.
    temps=(.25,1.,4.,16.);loss=[];distances=[]
    for group in sorted(set(g)):
        train=g!=group;valid=~train
        if not set(classes)<=set(act[train]):continue
        mm,ss=moments(X[train],weights(g[train]));ct=_centroids((X[train]-mm)/ss,g[train],act[train],classes)
        zz=(X[valid]-mm)/ss;dist=np.sum((zz[:,None,:]-ct[None,:,:])**2,axis=2);idx=np.asarray([classes.index(v)for v in act[valid]])
        distances.extend(np.min(dist,axis=1));row=[]
        for temp in temps:
            z=-dist/temp;z-=z.max(axis=1,keepdims=True);p=np.exp(z);p/=p.sum(1,keepdims=True);row.append(float(np.mean(-np.log(np.maximum(p[np.arange(len(idx)),idx],1e-300)))))
        loss.append(row)
    if not loss:raise ValueError('source context FIT groups insufficient')
    temp=temps[int(np.argmin(np.mean(loss,axis=0)))];threshold=float(np.quantile(distances,.90))
    return SourceContext(mu,s,classes,cent,float(temp),threshold)

@dataclass(frozen=True)
class BridgePredictor:
    name:str
    maps:tuple
    adapter:MarginalMap|None=None
    classifier:SourceContext|None=None
    context_values:np.ndarray|None=None
    gated:bool=False
    execution_permitted:bool=field(default=False,init=False)
    def predict(self,x):
        x=np.asarray(x,float)
        if self.classifier is not None:p,gate=self.classifier.probabilities(x)
        else:gate=np.ones(len(x),bool)
        if not self.maps:
            y=p@self.context_values
        elif len(self.maps)==1:y=self.maps[0].predict(x)
        else:
            z=self.maps[0].predict(x)
            if self.adapter is not None:z=self.adapter.predict(z)
            if self.context_values is not None:
                delta=p@self.context_values
                if self.gated:delta=np.where(gate[:,None],delta,0.)
                z=z+delta
            y=self.maps[1].predict(z)
        return y,gate
    @property
    def model_bytes(self):
        def mb(m):return m.model_bytes
        return sum(mb(m)for m in self.maps)+(self.adapter.model_bytes if self.adapter else 0)+(self.classifier.model_bytes if self.classifier else 0)+(self.context_values.nbytes if self.context_values is not None else 0)
    @property
    def retained_numeric_bytes(self):
        return self.model_bytes+sum(getattr(m,'stored_numeric_bytes',m.model_bytes)-m.model_bytes for m in self.maps)
    @property
    def digest(self):
        h=sha256(repr((self.name,self.gated)).encode())
        for m in self.maps:
            if hasattr(m,'digest'):h.update(m.digest.encode())
            else:h.update(np.asarray(m.W,dtype='<f8').tobytes()+np.asarray(m.b,dtype='<f8').tobytes())
        if self.adapter:h.update(self.adapter.W.tobytes()+self.adapter.b.tobytes())
        if self.classifier:
            h.update(repr((self.classifier.labels,self.classifier.temperature,self.classifier.outlier_threshold)).encode())
            for a in (self.classifier.source_mean,self.classifier.source_scale,self.classifier.centroids):h.update(a.tobytes())
        if self.context_values is not None:h.update(self.context_values.tobytes())
        return h.hexdigest()

def _label_centroid_map(A,C,a1,a2,classes,kind):
    X=_centroids(A.values,np.asarray(A.groups),a1,classes);Y=_centroids(C.values,np.asarray(C.groups),a2,classes);mx=X.mean(0);sx=np.maximum(X.std(0),.01);my=Y.mean(0);sy=np.maximum(Y.std(0),.01);xx=(X-mx)/sx;yy=(Y-my)/sy;d=xx.shape[1]
    if kind=='orthogonal':
        U,_,V=np.linalg.svd(xx.T@yy,full_matrices=False);W=U@V
    else:W=np.linalg.solve(xx.T@xx/len(X)+.1*np.eye(d),xx.T@yy/len(X))
    W=W/sx[:,None]*sy[None,:];return MarginalMap(W,my-mx@W,'label_centroid_'+kind)

def fit_disjoint_family(A,B1,B2,C,act1,act2):
    _check(A,B1,B2,C);a1=np.asarray(act1);a2=np.asarray(act2)
    if len(a1)!=len(A.ids)or len(a2)!=len(C.ids):raise ValueError('exact explicit FIT activity strata')
    out={}
    for kind in ('rank','affine','orthogonal'):
        maps=(fit_pair(A,B1,kind),fit_pair(B2,C,kind));out[f'bridge_{kind}']=BridgePredictor(f'bridge_{kind}',maps)
        if kind in ('rank','affine'):
            for method in ('diag','coral'):
                n=f'bridge_{kind}_B_{method}';out[n]=BridgePredictor(n,maps,marginal_map(B1,B2,method))
    for kind in ('identity','mean','diag','coral'):
        n='zero_pair_'+kind;out[n]=BridgePredictor(n,(marginal_map(A,C,kind),))
    classes=tuple(sorted(set(a1)&set(a2)))
    if len(classes)<2:return out
    mask=np.isin(a1,classes);ctxA=subset(A,tuple(k for k,m in zip(A.ids,mask,strict=True)if m))
    try:source=fit_source_context(ctxA,a1[mask])
    except ValueError:return out
    classes=source.labels
    bm1=_centroids(B1.values,np.asarray(B1.groups),a1,classes);bm2=_centroids(B2.values,np.asarray(B2.groups),a2,classes)
    cv=_centroids(C.values,np.asarray(C.groups),a2,classes)
    for gated in (False,True):
        n='bridge_affine_context_gated'if gated else'bridge_affine_context_shift'
        out[n]=BridgePredictor(n,out['bridge_affine'].maps,classifier=source,context_values=bm2-bm1,gated=gated)
    out['zero_pair_context_mean']=BridgePredictor('zero_pair_context_mean',(),classifier=source,context_values=cv)
    for kind in ('affine','orthogonal'):
        n='zero_pair_context_centroid_'+kind;out[n]=BridgePredictor(n,(_label_centroid_map(A,C,a1,a2,classes,kind),))
    for cap in (None,out['bridge_rank'].model_bytes):
        try:m=compact_context_control(ctxA,a1[mask],C,a2,source,cv,cap);out[m.name]=m
        except ValueError:pass
    return out

@dataclass(frozen=True)
class CompactContextMean:
    """Optional memory-controlled label-level direct comparator.

    FIT context labels only, no A-C anchor pairing. Float32 stored
    classification/centroid parameters, float64 evaluation; approximate
    predictor, not exact source/target projection authority.
    """
    name:str
    source_mean:np.ndarray
    source_scale:np.ndarray
    basis:np.ndarray|None
    labels:tuple
    centroids:np.ndarray
    target_means:np.ndarray
    temperature:np.float32
    threshold:np.float32
    execution_permitted:bool=field(default=False,init=False)
    def predict(self,x):
        z=(np.asarray(x,float)-self.source_mean)/self.source_scale
        if self.basis is not None:z=z@self.basis
        d=np.sum((z[:,None,:]-self.centroids[None,:,:])**2,axis=2);scores=-d/float(self.temperature);scores-=scores.max(axis=1,keepdims=True)
        p=np.exp(scores);p/=p.sum(1,keepdims=True)
        return p@self.target_means,np.min(d,axis=1)<=self.threshold
    @property
    def model_bytes(self):
        return sum(x.nbytes for x in (self.source_mean,self.source_scale,self.centroids,self.target_means))+(self.basis.nbytes if self.basis is not None else 0)+8+sum(len(str(x).encode())for x in self.labels)
    @property
    def digest(self):
        h=sha256(repr((self.name,self.labels,float(self.temperature),float(self.threshold))).encode())
        for x in (self.source_mean,self.source_scale,self.basis,self.centroids,self.target_means):
            if x is not None:h.update(x.tobytes())
        return h.hexdigest()

def compact_context_control(A,act,C,act2,source,target_means,cap=None):
    labels=source.labels;d=A.values.shape[1];k=len(labels)
    full=CompactContextMean('zero_pair_context_compact_full',source.source_mean.astype('<f4'),source.source_scale.astype('<f4'),None,labels,source.centroids.astype('<f4'),target_means.astype('<f4'),np.float32(source.temperature),np.float32(source.outlier_threshold))
    if cap is None:return full
    if full.model_bytes<=cap:return CompactContextMean('zero_pair_context_rank_budget',full.source_mean,full.source_scale,None,labels,full.centroids,full.target_means,full.temperature,full.threshold)
    fixed=full.source_mean.nbytes+full.source_scale.nbytes+full.target_means.nbytes+8+sum(len(str(x).encode())for x in labels)
    r=min(d-1,(cap-fixed)//(4*(d+k)))
    if r<1:raise ValueError('compact context control exceeds explicit byte cap')
    Z=(A.values-source.source_mean)/source.source_scale;g=np.asarray(A.groups);act=np.asarray(act)
    # Unsupervised FIT source PCA, no target labels/coordinates used.
    _,_,V=np.linalg.svd(np.sqrt(weights(g))[:,None]*Z,full_matrices=False);P=V[:r].T;Y=Z@P
    cent=_centroids(Y,g,act,labels)
    temps=(.25,1.,4.,16.);loss=[];distances=[]
    for group in sorted(set(g)):
        train=g!=group;valid=~train
        if not set(labels)<=set(act[train]):continue
        ct=_centroids(Y[train],g[train],act[train],labels);dist=np.sum((Y[valid,None,:]-ct[None,:,:])**2,axis=2);idx=np.asarray([labels.index(v)for v in act[valid]])
        distances.extend(np.min(dist,axis=1));row=[]
        for temp in temps:
            z=-dist/temp;z-=z.max(axis=1,keepdims=True);p=np.exp(z);p/=p.sum(1,keepdims=True);row.append(float(np.mean(-np.log(np.maximum(p[np.arange(len(idx)),idx],1e-300)))))
        loss.append(row)
    if not loss:raise ValueError('rank budget context fit support')
    temp=temps[int(np.argmin(np.mean(loss,axis=0)))];threshold=np.quantile(distances,.90)
    model=CompactContextMean('zero_pair_context_rank_budget',full.source_mean,full.source_scale,P.astype('<f4'),labels,cent.astype('<f4'),full.target_means,np.float32(temp),np.float32(threshold))
    if model.model_bytes>cap:raise ArithmeticError('explicit compact model cap')
    return model
