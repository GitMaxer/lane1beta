"""Common B latent subspace for explicit actor-disjoint AB/BC FIT pairs.

No A-C paired FIT anchor, no missing B reconstruction. Learned target
prediction only. Shared B basis is learned from actual B coordinates
and each measured pair's local association, not graph traversal.
"""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from .benchmark_wisdm_interspace import weights,moments
from .support_composition import ChartRows
from .disjoint_bridge import _check,fit_source_context,compact_context_control,_centroids,subset

def _sym(A):return (A+A.T)*.5

def _eigh(A):return np.linalg.eigh(_sym(A))

def _canonical_span(matrix,rank,*,gap_tol=1e-10):
    v,U=_eigh(matrix);d=len(v)
    if not 1<=rank<=d or not np.isfinite(v).all():raise ValueError('finite explicit latent rank')
    scale=max(1.,abs(float(v[-1])))
    if rank<d and v[-rank]-v[-rank-1]<=gap_tol*scale:raise ValueError('ambiguous latent rank boundary')
    P=U[:,-rank:]@U[:,-rank:].T;basis=[]
    # Deterministic coordinate-projection basis of selected span, not
    # arbitrary sign/rotation of tied retained eigenvectors.
    for i in range(d):
        x=P[:,i].copy()
        for _ in range(2):
            for q in basis:x-=q*(q@x)
        n=float(np.linalg.norm(x))
        if n>1e-9:
            x/=n;j=int(np.argmax(np.abs(x)))
            if x[j]<0:x=-x
            basis.append(x)
            if len(basis)==rank:break
    if len(basis)!=rank:raise ValueError('canonical basis rank obstruction')
    Q=np.stack(basis,axis=1)
    if np.max(np.abs(Q.T@Q-np.eye(rank)))>1e-8:raise ArithmeticError('canonical subspace orthogonality')
    return Q

def _rect_fit(x,y,g,alpha):
    w=weights(g);mx,sx=moments(x,w);my,sy=moments(y,w);X=(x-mx)/sx;Y=(y-my)/sy
    W=np.linalg.solve(X.T@(w[:,None]*X)+alpha*np.eye(X.shape[1]),X.T@(w[:,None]*Y))/sx[:,None]*sy[None,:]
    return W,my-mx@W,my

@dataclass(frozen=True)
class RectangularPredictor:
    W:np.ndarray
    b:np.ndarray
    fit_mean:np.ndarray
    alpha:float
    execution_permitted:bool=field(default=False,init=False)
    def predict(self,x):return np.asarray(x,float)@self.W+self.b
    @property
    def model_bytes(self):return self.W.nbytes+self.b.nbytes
    @property
    def retained_bytes(self):return self.model_bytes+self.fit_mean.nbytes

def fit_rect(x,y,g):
    g=np.asarray(g);groups=tuple(sorted(set(g)))
    if len(groups)<3:raise ValueError('independent pair groups insufficient')
    losses=[]
    for alpha in (.001,.01,.1,1.):
        cv=[]
        for v in groups:
            m=g!=v;W,b,_=_rect_fit(x[m],y[m],g[m],alpha);_,scale=moments(y[m],weights(g[m]))
            cv.append(float(np.mean(((x[~m]@W+b-y[~m])/scale)**2)))
        losses.append((float(np.mean(cv)),alpha))
    a=min(losses)[1];W,b,mu=_rect_fit(x,y,g,a);return RectangularPredictor(W,b,mu,a)

@dataclass(frozen=True)
class LatentBridge:
    kind:str
    rank:int
    basis:np.ndarray # raw B projection coefficients; not used at serving
    origin:np.ndarray
    left:RectangularPredictor
    right:RectangularPredictor
    overlap_min:float
    overlap_condition:float
    measured_support_rank:int
    latent_mean1:np.ndarray
    latent_mean2:np.ndarray
    latent_scale1:np.ndarray
    latent_scale2:np.ndarray
    fit_ids:tuple
    fit_groups:tuple
    mode:str='raw'
    orientation:object|None=None
    gated:bool=False
    execution_permitted:bool=field(default=False,init=False)
    def latent_prediction(self,x):
        x=np.asarray(x,float);z=self.left.predict(x);gate=np.ones(len(x),bool)
        if self.mode=='diag':z=(z-self.latent_mean1)/self.latent_scale1*self.latent_scale2+self.latent_mean2
        if self.orientation is not None:
            shift,gate=self.orientation.predict(x)
            if self.gated:shift=np.where(gate[:,None],shift,0.)
            z=z+shift
        return z,gate
    def predict(self,x):
        z,gate=self.latent_prediction(x);return self.right.predict(z),gate
    @property
    def unknown_B_complement(self):return self.basis.shape[0]-self.rank
    @property
    def model_bytes(self):
        return self.left.model_bytes+self.right.model_bytes+(4*self.rank*8 if self.mode=='diag'else 0)+(self.orientation.model_bytes if self.orientation is not None else 0)
    @property
    def retained_numeric_bytes(self):
        return self.left.retained_bytes+self.right.retained_bytes+self.basis.nbytes+self.origin.nbytes+4*self.rank*8+(self.orientation.model_bytes if self.orientation is not None else 0)+16
    @property
    def payload_digest(self):
        h=sha256(repr((self.kind,self.rank,self.mode,self.gated,self.overlap_min,self.overlap_condition,self.measured_support_rank,self.fit_ids,self.fit_groups,self.left.alpha,self.right.alpha)).encode())
        for a in (self.basis,self.origin,self.left.W,self.left.b,self.left.fit_mean,self.right.W,self.right.b,self.right.fit_mean,self.latent_mean1,self.latent_mean2,self.latent_scale1,self.latent_scale2):
            h.update(repr((a.shape,a.dtype.str)).encode()+a.tobytes())
        if self.orientation is not None:h.update(self.orientation.digest.encode())
        return h.hexdigest()

def fit_shared_latent(A,B1,B2,C,kind,rank,*,mode='raw',min_overlap=.05,max_condition=100.,budget=None,act1=None,act2=None):
    _check(A,B1,B2,C)
    if (kind not in ('pooled_pca','whitened_sum','harmonic','overlap_harmonic')or type(rank)is not int or rank<1 or rank>B1.values.shape[1]or mode not in ('raw','diag','context','context_gated')
        or type(min_overlap)not in (float,int)or not np.isfinite(min_overlap)or not 0<min_overlap<.5 or type(max_condition)not in (float,int)or not np.isfinite(max_condition)or max_condition<=1 or budget is not None and (type(budget)is not int or budget<1)):raise ValueError('explicit latent overlap policy')
    x,b1,b2,c=A.values,B1.values,B2.values,C.values;g1=np.asarray(A.groups);g2=np.asarray(C.groups);w1,w2=weights(g1),weights(g2);d=b1.shape[1]
    # One common physical B coordinate normalization, equal cohort mass.
    b=np.vstack((b1,b2));w=np.r_[.5*w1,.5*w2];mu,s=moments(b,w);Y1=(b1-mu)/s;Y2=(b2-mu)/s
    # Domain covariances centered locally; a mean shift alone is NOT
    # evidence of shared variable directions.
    y1=Y1-w1@Y1;y2=Y2-w2@Y2;G1=y1.T@(w1[:,None]*y1);G2=y2.T@(w2[:,None]*y2)
    # Strict intersection of measured numerical B covariance spans.
    # A mixed direction having some projection on both disjoint spans
    # does not qualify as a common observed direction.
    a,Qa=_eigh(G1);b,Qb=_eigh(G2)
    Qa=Qa[:,a>max(1e-10,1e-6*max(float(a[-1]),0.))]
    Qb=Qb[:,b>max(1e-10,1e-6*max(float(b[-1]),0.))]
    if not Qa.shape[1]or not Qb.shape[1]:raise ValueError('zero measured B span')
    if Qa.shape[1]==d and Qb.shape[1]==d:J=np.eye(d);shared=d
    else:
        U0,sv,_=np.linalg.svd(Qa.T@Qb,full_matrices=False);ok=sv>=1.-1e-8;shared=int(ok.sum())
        if shared<rank:raise ValueError('no sufficient common measured B span')
        K=Qa@U0[:,ok];J=_canonical_span(K@K.T,shared)
    if shared<rank:raise ValueError('common measured B rank refused')
    y1=y1@J;y2=y2@J;G1=_sym(y1.T@(w1[:,None]*y1));G2=_sym(y2.T@(w2[:,None]*y2));G=G1+G2
    v,U=_eigh(G)
    # Strict overlap guard on *measured* variance, not ridge-created rank.
    if v[-1]<=1e-12:raise ValueError('zero measured B support')
    W=(U/np.sqrt(np.maximum(v,.01))[None,:])@U.T;D=_sym(W@(G1-G2)@W)
    dv,DQ=_eigh(D);O=(DQ*np.clip(1.-np.abs(dv),0.,1.)[None,:])@DQ.T
    if kind=='pooled_pca':
        Q=_canonical_span(G,rank);P=Q
    else:
        mx,sx=moments(x,w1);mc,sc=moments(c,w2);X=(x-mx)/sx;Cz=(c-mc)/sc
        Pab=y1.T@(w1[:,None]*X);Pbc=y2.T@(w2[:,None]*Cz)
        M1=_sym(W@Pab@np.linalg.solve(X.T@(w1[:,None]*X)+.01*np.eye(X.shape[1]),Pab.T)@W)
        M2=_sym(W@Pbc@np.linalg.solve(Cz.T@(w2[:,None]*Cz)+.01*np.eye(Cz.shape[1]),Pbc.T)@W)
        if kind=='whitened_sum':M=M1+M2
        else:
            eps=.005*np.eye(shared);M=_sym(np.linalg.inv(np.linalg.inv(M1+eps)+np.linalg.inv(M2+eps)))
            if kind=='overlap_harmonic':
                ov,ou=_eigh(O);S=(ou*np.sqrt(np.maximum(ov,0.))[None,:])@ou.T;M=_sym(S@M@S)
        Q=_canonical_span(M,rank);P=W@Q
    # Exact rank/overlap qualification uses actual centered B variance,
    # normalized relative to pooled projected variance (no ridge floor).
    V1=_sym(P.T@G1@P);V2=_sym(P.T@G2@P);vv,VQ=_eigh(V1+V2)
    if vv[0]<=max(1e-12,1e-8*vv[-1]):raise ValueError('unmeasured common latent rank')
    N=(VQ/np.sqrt(vv)[None,:])@VQ.T;R1=_sym(N@V1@N);R2=_sym(N@V2@N)
    e1=np.linalg.eigvalsh(R1);e2=np.linalg.eigvalsh(R2);overlap=float(min(e1[0],e2[0]));cond=float(max(e1[-1]/max(e1[0],1e-30),e2[-1]/max(e2[0],1e-30)))
    if overlap<min_overlap or cond>max_condition:raise ValueError('poor measured B-domain overlap/conditioning')
    P=J@P@N # common pooled whitened latent coordinates; no missing complement
    basis=P/s[:,None];origin=-mu@basis;Z1=b1@basis+origin;Z2=b2@basis+origin
    left=fit_rect(x,Z1,g1);right=fit_rect(Z2,c,g2);m1,s1=moments(Z1,w1);m2,s2=moments(Z2,w2)
    orientation=None;m=LatentBridge(kind,rank,basis,origin,left,right,overlap,cond,shared,m1,m2,s1,s2,(A.ids,C.ids),(A.groups,C.groups),mode)
    if mode.startswith('context'):
        if act1 is None or act2 is None:raise ValueError('explicit source context binding required')
        a1=np.asarray(act1);a2=np.asarray(act2)
        if len(a1)!=len(x)or len(a2)!=len(c):raise ValueError('explicit source context binding required')
        classes=tuple(sorted(set(a1)&set(a2)))
        if len(classes)<2:raise ValueError('insufficient shared context labels')
        mask=np.isin(a1,classes);ctxA=subset(A,tuple(k for k,v in zip(A.ids,mask,strict=True)if v));source=fit_source_context(ctxA,a1[mask]);classes=source.labels
        delta=_centroids(Z2,g2,a2,classes)-_centroids(Z1,g1,a1,classes)
        orientation=compact_context_control(ctxA,a1[mask],C,a2,source,delta,None if budget is None else budget-m.model_bytes)
        m=LatentBridge(kind,rank,basis,origin,left,right,overlap,cond,shared,m1,m2,s1,s2,(A.ids,C.ids),(A.groups,C.groups),mode,orientation,mode=='context_gated')
    if budget is not None and m.model_bytes>budget:raise ValueError('joint serving memory cap')
    return m

@dataclass(frozen=True)
class CollapsedSimpleBridge:
    """Final-coordinate-only mathematical collapse control, not a B atlas.

    Retains original intermediate fit support as proof dependency. Binary64
    operation ordering may differ from sequential execution; no exact
    current source projection authority is conferred.
    """
    collapsed:object
    original_numeric_bytes:int
    execution_permitted:bool=field(default=False,init=False)
    def predict(self,x):
        return self.collapsed.predict(x),np.ones(len(x),bool)
    @property
    def model_bytes(self):return self.collapsed.model_bytes
    @property
    def retained_numeric_bytes(self):return self.original_numeric_bytes
    @property
    def digest(self):return self.collapsed.ordered_model_sha

def collapsed_simple_control(model):
    from .support_composition import ChartComposition,collapse_predictor
    if len(model.maps)!=2 or model.adapter is not None or model.classifier is not None:raise ValueError('simple affine bridge required')
    a,b=model.maps;p=ChartComposition((0,1,2),'disjoint',model.maps,2*(len(a.fit_ids)+len(b.fit_ids)),len(a.fit_ids)+len(b.fit_ids),(),())
    return CollapsedSimpleBridge(collapse_predictor(p),model.retained_numeric_bytes)
