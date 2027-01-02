"""Three fixed source charts with explicitly paired, mismatched inventories.

No entity search, missing-anchor fill or graph traversal. Local affine
transforms into shared chart0 enforce cycle consistency only when actual
measured design full rank and all transforms numerically invertible. This
is candidate geometry, not an observed missing target fact.
"""
from __future__ import annotations
from dataclasses import dataclass,field
from time import perf_counter
import numpy as np
from .benchmark_wisdm_interspace import weights,moments,fit_ridge
from .ridge_selection import CHOICES

EDGES=((0,1),(1,2),(0,2))
DIRECTIONS=tuple((i,j)for i in range(3)for j in range(3)if i!=j)

@dataclass(frozen=True)
class PairedOverlap:
    edge:tuple[int,int]
    anchors:tuple[str,...]
    groups:np.ndarray
    left:np.ndarray
    right:np.ndarray

@dataclass(frozen=True)
class Prepared:
    pairs:tuple[PairedOverlap,...]
    means:tuple[np.ndarray,...]
    scales:tuple[np.ndarray,...]
    inventory_rows:tuple[int,...]
    independent_groups:tuple[int,...]


def prepare_pairs(pairs):
    if type(pairs)is not tuple or tuple(p.edge for p in pairs)!=EDGES or any(type(p)is not PairedOverlap for p in pairs):raise ValueError('explicit fixed three pair inventories')
    observed=[{}for _ in range(3)];group_by_anchor={};d=None
    for p in pairs:
        x,y,g=np.asarray(p.left,float),np.asarray(p.right,float),np.asarray(p.groups)
        if (x.ndim!=2 or y.shape!=x.shape or not len(x)or not 1<=x.shape[1]<=64 or g.shape!=(len(x),)or g.dtype.kind not in 'iu'
            or len(p.anchors)!=len(x)or len(set(p.anchors))!=len(x)or any(type(k)is not str or not k for k in p.anchors)
            or not np.isfinite(x).all()or not np.isfinite(y).all()or len(set(g))<2):raise ValueError('finite independent paired overlap')
        if d is None:d=x.shape[1]
        if d!=x.shape[1]:raise ValueError('explicit common coordinate width')
        for k,group,a,b in zip(p.anchors,g,x,y,strict=True):
            v=int(group)
            if k in group_by_anchor and group_by_anchor[k]!=v:raise ValueError('same anchor conflicting witness group')
            group_by_anchor[k]=v
            for i,z in zip(p.edge,(a,b),strict=True):
                if k in observed[i] and not np.array_equal(observed[i][k],z):raise ValueError('same observed chart/anchor conflicting coordinates')
                observed[i][k]=z
    means=[];scales=[]
    for inventory in observed:
        ids=sorted(inventory);x=np.asarray([inventory[k]for k in ids]);g=np.asarray([group_by_anchor[k]for k in ids]);m,s=moments(x,weights(g));means.append(m);scales.append(s)
        if np.linalg.matrix_rank(np.column_stack((np.ones(len(x)),(x-m)/s)))<d+1:raise ValueError('unmeasured local affine span')
    norm=[]
    for p in pairs:
        i,j=p.edge;norm.append(PairedOverlap(p.edge,p.anchors,p.groups,(p.left-means[i])/scales[i],(p.right-means[j])/scales[j]))
    return Prepared(tuple(norm),tuple(means),tuple(scales),tuple(map(len,observed)),tuple(sorted(set(group_by_anchor.values()))))


def subset(pairs,group,keep=True):
    out=[]
    for p in pairs:
        mask=p.groups!=group if keep else p.groups==group
        out.append(PairedOverlap(p.edge,tuple(k for k,m in zip(p.anchors,mask,strict=True)if m),p.groups[mask],p.left[mask],p.right[mask]))
    return tuple(out)

@dataclass(frozen=True)
class SharedSync:
    kind:str
    matrices:tuple[np.ndarray,...]
    offsets:tuple[np.ndarray,...]
    means:tuple[np.ndarray,...]
    scales:tuple[np.ndarray,...]
    fraction:float|None
    measured_condition:float
    iterations:int
    execution_permitted:bool=field(default=False,init=False)

    def __post_init__(self):
        if len(self.matrices)!=3 or len(self.offsets)!=3 or len(self.means)!=3 or len(self.scales)!=3:raise ValueError('three explicit local charts')
        d=len(self.means[0])
        for k in ('matrices','offsets','means','scales'):
            vals=[]
            for v in getattr(self,k):
                a=np.asarray(v,dtype='<f8');shape=(d,d)if k=='matrices'else (d,)
                if a.shape!=shape or not np.isfinite(a).all()or (k=='scales'and np.any(a<=0)):raise ValueError('finite chart transform')
                vals.append(np.frombuffer(a.tobytes(),dtype='<f8').reshape(a.shape))
            object.__setattr__(self,k,tuple(vals))
        if not np.array_equal(self.matrices[0],np.eye(d))or not np.array_equal(self.offsets[0],np.zeros(d)):raise ValueError('fixed reference gauge')
        for W in self.matrices:
            s=np.linalg.svd(W,compute_uv=False)
            if s[-1]<1e-4 or s[0]>1e4 or s[0]/s[-1]>1e4:raise ValueError('noninvertible or unstable shared chart')

    @property
    def map_bytes(self):return sum(v.nbytes for v in (*self.matrices[1:],*self.offsets[1:],*self.means,*self.scales))
    def predict(self,i,j,x):
        if i not in (0,1,2)or j not in (0,1,2):raise ValueError('explicit chart pair')
        x=np.asarray(x,float)
        if x.shape[-1]!=len(self.means[i])or not np.isfinite(x).all():raise ValueError('observed source coordinates')
        latent=((x-self.means[i])/self.scales[i])@self.matrices[i]+self.offsets[i]
        return np.linalg.solve(self.matrices[j].T,(latent-self.offsets[j]).T).T*self.scales[j]+self.means[j]


def _edge_center(p):
    w=weights(p.groups);mx=w@p.left;my=w@p.right;return p.left-mx,p.right-my,w,mx,my


def _offsets(pairs,W):
    d=W[0].shape[0];A=[];B=[]
    for p in pairs:
        i,j=p.edge;_,_,_,mi,mj=_edge_center(p);row=np.zeros(2)
        if i:row[i-1]+=1
        if j:row[j-1]-=1
        A.append(row);B.append(mj@W[j]-mi@W[i])
    t=np.linalg.lstsq(np.asarray(A),np.asarray(B),rcond=None)[0];return np.zeros(d),t[0],t[1]


def _polar(M):
    u,s,vt=np.linalg.svd(M,full_matrices=False)
    if s[-1]<=max(s[0],1.)*1e-10:raise ValueError('unmeasured orthogonal orientation')
    return u@vt


def fit_gpa(prep):
    d=len(prep.means[0]);C={}
    for p in prep.pairs:
        x,y,w,*_=_edge_center(p);i,j=p.edge;C[i,j]=(x*w[:,None]).T@y;C[j,i]=C[i,j].T
    R1=_polar(C[1,0]);W=[np.eye(d),R1,_polar(C[2,1])@R1];iters=0
    for it in range(50):
        before=[v.copy()for v in W]
        for i in (1,2):W[i]=_polar(sum(C[i,j]@W[j]for j in range(3)if j!=i))
        iters=it+1
        if max(np.linalg.norm(W[i]-before[i])for i in (1,2))<1e-10:break
    return SharedSync('gpa',tuple(W),_offsets(prep.pairs,W),prep.means,prep.scales,None,1.,iters)


def fit_spectral(prep):
    d=len(prep.means[0]);L=np.zeros((3*d,3*d));D=np.zeros_like(L)
    for p in prep.pairs:
        i,j=p.edge;x,y,w,*_=_edge_center(p);u=x*np.sqrt(w)[:,None];v=y*np.sqrt(w)[:,None];A=np.zeros((len(x),3*d));A[:,i*d:(i+1)*d]=u;A[:,j*d:(j+1)*d]=-v;L+=A.T@A
        D[i*d:(i+1)*d,i*d:(i+1)*d]+=u.T@u;D[j*d:(j+1)*d,j*d:(j+1)*d]+=v.T@v
    s,U=np.linalg.eigh((D+D.T)*.5)
    if s[0]<=max(s[-1],1.)*1e-10:raise ValueError('unmeasured local covariance directions')
    Wd=(U*(1/np.sqrt(s))[None,:])@U.T;H=Wd@L@Wd;lam,V=np.linalg.eigh((H+H.T)*.5);F=Wd@V[:,:d]
    block=[F[i*d:(i+1)*d]for i in range(3)]
    if any(np.linalg.matrix_rank(x)<d or np.linalg.cond(x)>1e4 for x in block):raise ValueError('spectral collapsed chart')
    gauge=np.linalg.inv(block[0]);W=[np.eye(d),block[1]@gauge,block[2]@gauge]
    return SharedSync('spectral',tuple(W),_offsets(prep.pairs,W),prep.means,prep.scales,None,float(s[-1]/s[0]),1)


def fit_ridge_sync(prep,fraction):
    d=len(prep.means[0]);D=d+1;A=[];B=[]
    for p in prep.pairs:
        i,j=p.edge;w=np.sqrt(weights(p.groups));x=np.column_stack((p.left,np.ones(len(p.left))));y=np.column_stack((p.right,np.ones(len(p.right))));a=np.zeros((len(x),2*D));b=np.zeros((len(x),d))
        if i:a[:,(i-1)*D:i*D]+=x
        else:b-=p.left
        if j:a[:,(j-1)*D:j*D]-=y
        else:b+=p.right
        A.append(a*w[:,None]);B.append(b*w[:,None])
    A=np.vstack(A);B=np.vstack(B);s=np.linalg.svd(A,compute_uv=False)
    if len(s)<2*D or s[-1]<=max(s[0],1.)*1e-10:raise ValueError('unmeasured pooled affine constraint')
    prior=np.vstack((np.eye(d),np.zeros((1,d)),np.eye(d),np.zeros((1,d))));scale=float(np.sum(A*A)/A.shape[1]);reg=fraction*scale
    if reg>0:A=np.vstack((A,np.sqrt(reg)*np.eye(2*D)));B=np.vstack((B,np.sqrt(reg)*prior))
    F=np.linalg.lstsq(A,B,rcond=None)[0];W=(np.eye(d),F[:d],F[D:D+d]);t=(np.zeros(d),F[d],F[-1]);return SharedSync('ridge_sync',W,t,prep.means,prep.scales,float(fraction),float(s[0]/s[-1]),1)

@dataclass(frozen=True)
class PairMaps:
    kind:str
    models:dict
    means:tuple[np.ndarray,...]
    scales:tuple[np.ndarray,...]
    execution_permitted:bool=field(default=False,init=False)
    @property
    def map_bytes(self):
        # Independent directed ridge all 6; inverse rigid maps store only 3
        # explicit forward matrices+offsets (reverse derived exactly).
        values=self.models.values()if self.kind=='ridge'else (self.models[i,j]for i,j in EDGES)
        return sum(M.nbytes+t.nbytes for M,t in values)+sum(v.nbytes for v in (*self.means,*self.scales))
    def predict(self,i,j,x):
        M,t=self.models[i,j];return (((np.asarray(x)-self.means[i])/self.scales[i])@M+t)*self.scales[j]+self.means[j]


def fit_pairs(prep,kind,fractions=None):
    out={}
    for p in prep.pairs:
        i,j=p.edge;x,y,w,mx,my=_edge_center(p)
        if kind=='rigid':
            R=_polar((x*w[:,None]).T@y);t=my-mx@R;out[i,j]=R,t;out[j,i]=R.T,-t@R.T
        else:
            out[i,j]=fit_ridge(p.left,p.right,p.groups,fractions[i,j]);out[j,i]=fit_ridge(p.right,p.left,p.groups,fractions[j,i])
    return PairMaps(kind,out,prep.means,prep.scales)


def fit_family(pairs):
    start=perf_counter();full=prepare_pairs(pairs);direct_scores={k:{f:[]for f in CHOICES}for k in DIRECTIONS};sync_scores={f:[]for f in CHOICES}
    for g in full.independent_groups:
        train=prepare_pairs(subset(pairs,g));test=subset(pairs,g,False)
        for f in CHOICES:
            model=fit_pairs(train,'ridge',{k:f for k in DIRECTIONS})
            for p in test:
                i,j=p.edge
                for u,v,x,y in ((i,j,p.left,p.right),(j,i,p.right,p.left)):
                    if len(x):direct_scores[u,v][f].append(float(np.mean(((model.predict(u,v,x)-y)/train.scales[v])**2)))
            try:sync=fit_ridge_sync(train,f)
            except ValueError:sync_scores[f].append(float('inf'));continue
            losses=[]
            for p in test:
                i,j=p.edge
                for u,v,x,y in ((i,j,p.left,p.right),(j,i,p.right,p.left)):
                    if len(x):losses.append(float(np.mean(((sync.predict(u,v,x)-y)/train.scales[v])**2)))
            sync_scores[f].append(float(np.mean(losses)))
    frac={k:min(CHOICES,key=lambda f:float(np.mean(direct_scores[k][f])))for k in DIRECTIONS};selected=min(CHOICES,key=lambda f:float(np.mean(sync_scores[f])))
    models={'ridge_direct':fit_pairs(full,'ridge',frac)};refusals={}
    for name,builder in (('rigid_direct',lambda:fit_pairs(full,'rigid')),('gpa',lambda:fit_gpa(full)),('spectral',lambda:fit_spectral(full)),('ridge_sync',lambda:fit_ridge_sync(full,selected))):
        if name=='ridge_sync' and not np.isfinite(np.mean(sync_scores[selected])):
            refusals[name]='no independent FIT CV-qualified invertible candidate';continue
        try:models[name]=builder()
        except ValueError as e:refusals[name]=str(e)
    try:models['compact_direct']=select_compact_pairs(pairs,full)
    except ValueError as e:refusals['compact_direct']=str(e)
    try:models['partial_direct']=select_partial_pairs(pairs,full)
    except ValueError as e:refusals['partial_direct']=str(e)
    return full,models,refusals,1000*(perf_counter()-start)

@dataclass(frozen=True)
class CompactPairMaps:
    """Independent reversible diagonal+rank2 residual, same 1536B at 8D.

    Strong matched-memory baseline. No shared gauge, cycles may drift.
    Stores only forward edge records; reverse derived by exact dense solve.
    """
    records:dict
    means:tuple[np.ndarray,...]
    scales:tuple[np.ndarray,...]
    execution_permitted:bool=field(default=False,init=False)
    @property
    def map_bytes(self):return sum(a.nbytes for row in self.records.values()for a in row)+sum(v.nbytes for v in (*self.means,*self.scales))
    @property
    def working_matrix_bytes(self):return len(self.means[0])**2*8
    def predict(self,i,j,x):
        edge=(min(i,j),max(i,j));diag,P,Q,t=self.records[edge];M=np.diag(diag)+P@Q;z=(np.asarray(x)-self.means[i])/self.scales[i]
        v=z@M+t if i<j else np.linalg.solve(M.T,(z-t).T).T
        return v*self.scales[j]+self.means[j]


def _compact_edge(p,fraction):
    from .reduced_rank_interspace import fit_family as reduced
    x,y,w,mx,my=_edge_center(p);d=x.shape[1];r=min(2,d);scale=float(w@np.mean(x*x,axis=1));reg=fraction*scale;diag=np.zeros(d);P=np.zeros((d,r));Q=np.zeros((r,d))
    # Alternating diagonal and rank-two weighted ridge residual. Means and
    # all training rows actual observed on this edge only.
    for _ in range(6):
        res=y-(x@P)@Q;den=w@(x*x)+reg;diag=np.divide(w@(x*res),den,out=np.zeros(d),where=den>1e-14)
        m=reduced(x,y-x*diag,p.groups,ranks=(r,),fractions=(fraction,))[r,fraction]
        P=np.zeros((d,r));Q=np.zeros((r,d));P[:,:m.effective_rank]=m.P;Q[:m.effective_rank]=m.Q
    M=np.diag(diag)+P@Q;s=np.linalg.svd(M,compute_uv=False)
    if s[-1]<1e-4 or s[0]>1e4 or s[0]/s[-1]>1e4:raise ValueError('compact independent edge unstable inverse')
    return diag,P,Q,my-mx@M


def fit_compact_pairs(prep,fractions):return CompactPairMaps({p.edge:_compact_edge(p,fractions[p.edge])for p in prep.pairs},prep.means,prep.scales)


def select_compact_pairs(pairs,full):
    scores={e:{f:[]for f in CHOICES}for e in EDGES}
    for group in full.independent_groups:
        train=prepare_pairs(subset(pairs,group));test=subset(pairs,group,False)
        for p,q in zip(train.pairs,test,strict=True):
            i,j=p.edge
            for f in CHOICES:
                try:record=_compact_edge(p,f);m=CompactPairMaps({p.edge:record},train.means,train.scales)
                except ValueError:scores[p.edge][f].append(float('inf'));continue
                if len(q.left):scores[p.edge][f].append(float(np.mean(((m.predict(i,j,q.left)-q.right)/train.scales[j])**2)+np.mean(((m.predict(j,i,q.right)-q.left)/train.scales[i])**2))/2)
    fractions={e:min(CHOICES,key=lambda f:float(np.mean(scores[e][f])))for e in EDGES}
    if any(not np.isfinite(np.mean(scores[e][fractions[e]]))for e in EDGES):raise ValueError('no independent compact inverse CV candidate')
    return fit_compact_pairs(full,fractions)

@dataclass(frozen=True)
class PartialPairMaps:
    """Six independently fitted rank-one directed overlaps, same 1536B at 8D.

    Unknown orthogonal target complement not returned or composed. Full
    mean-filled output is a separately labelled diagnostic only.
    """
    records:dict
    means:tuple[np.ndarray,...]
    scales:tuple[np.ndarray,...]
    execution_permitted:bool=field(default=False,init=False)
    @property
    def map_bytes(self):return sum(m.map_bytes for m in self.records.values())+sum(v.nbytes for v in (*self.means,*self.scales))
    def overlap(self,i,j,x):return ((np.asarray(x)-self.means[i])/self.scales[i])@self.records[i,j].P
    def measured_overlap(self,i,j,y):return (((np.asarray(y)-self.means[j])/self.scales[j])-self.records[i,j].origin)@self.records[i,j].Q.T
    def unknown_rank(self,i,j):return self.records[i,j].unknown_target_rank
    def diagnostic(self,i,j,x):
        m=self.records[i,j];return (self.overlap(i,j,x)@m.Q+m.origin)*self.scales[j]+self.means[j]


def _partial_edge(x,y,g,f):
    from .reduced_rank_interspace import fit_family as reduced
    m=reduced(x,y,g,ranks=(1,),fractions=(f,))[1,f]
    if m.effective_rank!=1:raise ValueError('rank-zero partial overlap')
    return m


def select_partial_pairs(pairs,full):
    scores={k:{f:[]for f in CHOICES}for k in DIRECTIONS}
    for group in full.independent_groups:
        train=prepare_pairs(subset(pairs,group));test=subset(pairs,group,False)
        for p,q in zip(train.pairs,test,strict=True):
            i,j=p.edge
            for u,v,x,y,vx,vy in ((i,j,p.left,p.right,q.left,q.right),(j,i,p.right,p.left,q.right,q.left)):
                for f in CHOICES:
                    try:m=_partial_edge(x,y,p.groups,f)
                    except ValueError:scores[u,v][f].append(float('inf'));continue
                    if len(vx):
                        pred=m.predict((vx-train.means[u])/train.scales[u]);truth=(vy-train.means[v])/train.scales[v]
                        scores[u,v][f].append(float(np.mean((pred-truth)**2)))
    frac={k:min(CHOICES,key=lambda f:float(np.mean(scores[k][f])))for k in DIRECTIONS}
    if any(not np.isfinite(np.mean(scores[k][frac[k]]))for k in DIRECTIONS):raise ValueError('no independent rank1 FIT CV candidate')
    out={}
    for p in full.pairs:
        i,j=p.edge;out[i,j]=_partial_edge(p.left,p.right,p.groups,frac[i,j]);out[j,i]=_partial_edge(p.right,p.left,p.groups,frac[j,i])
    return PartialPairMaps(out,full.means,full.scales)


def select_ridge_sync(pairs,full):
    """Exact same FIT-only ridge-sync selection without unrelated controls."""
    scores={f:[]for f in CHOICES}
    for g in full.independent_groups:
        train=prepare_pairs(subset(pairs,g));test=subset(pairs,g,False)
        for f in CHOICES:
            try:model=fit_ridge_sync(train,f)
            except ValueError:scores[f].append(float('inf'));continue
            losses=[]
            for p in test:
                i,j=p.edge
                for u,v,x,y in ((i,j,p.left,p.right),(j,i,p.right,p.left)):
                    if len(x):losses.append(float(np.mean(((model.predict(u,v,x)-y)/train.scales[v])**2)))
            scores[f].append(float(np.mean(losses)))
    selected=min(CHOICES,key=lambda f:float(np.mean(scores[f])))
    if not np.isfinite(np.mean(scores[selected])):raise ValueError('no independent FIT CV-qualified invertible candidate')
    return fit_ridge_sync(full,selected)
