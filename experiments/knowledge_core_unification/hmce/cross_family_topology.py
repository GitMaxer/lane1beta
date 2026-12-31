"""Detached bounded sparse cross-family covariance routing over named HMCE facets.

Training may choose relations, never rename categories or authorize facts. Source
groups are declared, not authenticated. No native runtime imports or mutation.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from ..microfield.geometry import VERTICES
from .zones import _window, _reduce
from .schema import LABELS
SCHEMA_PIN=sha256('\x00'.join(LABELS).encode()).hexdigest()

I,J=np.triu_indices(64,1)
I=np.frombuffer(I.tobytes(),dtype=I.dtype)
J=np.frombuffer(J.tobytes(),dtype=J.dtype)
E=len(I)
MAX_EDGES=64
MAX_GROUPS=4096


def _freeze(a,dtype):
    a=np.ascontiguousarray(a,dtype=dtype)
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)


def _ref(x):
    if type(x) is not str or not x or len(x)>256:
        raise ValueError("nonempty bounded label or group")


def features(values,known):
    """All upper-triangular paired covariance coordinates and true masks.

    Means are computed on the same pair-specific ticks. Independent marginals
    are supplied separately and never used to invent a missing joint.
    """
    p,m=_window(values,known)
    x=p@_reduce(3)@VERTICES
    f=m.astype(np.float64); count=f.T@f
    c=np.maximum(count,1)
    out=np.empty((E,4))
    for k in range(2):
        a=x[:,:,k]; left=(a.T@f)/c
        for l in range(2):
            b=x[:,:,l]; right=(f.T@b)/c
            out[:,2*k+l]=((a.T@b)/c-left*right)[I,J]
    valid=count[I,J]>=2;out[~valid]=0.
    local=x.sum(0)/np.maximum(f.sum(0),1)[:,None]
    return out,valid,local,m.any(0)


def _collect(observations):
    if not isinstance(observations,(tuple,list)) or not 1<=len(observations)<=MAX_GROUPS:
        raise ValueError("bounded observations")
    names=[];groups=set();content=set();cov=[];pair=[];local=[];masks=[]
    for name,group,values,known in sorted(observations,key=lambda r:(r[0],r[1])):
        _ref(name);_ref(group)
        if group in groups:raise ValueError("repeated group")
        groups.add(group)
        a,b,c,d=features(values,known)
        v=np.ascontiguousarray(values,dtype='<f8');k=np.ascontiguousarray(known,dtype=bool)
        pin=sha256(v.tobytes()+k.tobytes()).hexdigest()
        if pin in content:raise ValueError("repeated observed content")
        content.add(pin);names.append(name);cov.append(a);pair.append(b);local.append(c);masks.append(d)
    return (np.asarray(names),np.asarray(cov),np.asarray(pair),np.asarray(local),
            np.asarray(masks),frozenset(groups),frozenset(content))


def _quality(names,values,valid,min_groups=2):
    # values: observations x slots x coordinates; valid: observation x slots
    unique=np.unique(names);means=[];mask=[]
    for name in unique:
        sel=names==name;n=valid[sel].sum(0)
        m=values[sel].sum(0)/np.maximum(n,1)[:,None]
        ok=n>=min_groups;m[~ok]=0;means.append(m);mask.append(ok)
    means=np.asarray(means);mask=np.asarray(mask)
    centers=means.sum(0)/np.maximum(mask.sum(0),1)[:,None]
    signal=((means-centers)**2*mask[...,None]).sum(0)/np.maximum(mask.sum(0),1)[:,None]
    ind=np.searchsorted(unique,names);use=valid&mask[ind]
    noise=((values-means[ind])**2*use[...,None]).sum(0)/np.maximum(use.sum(0),1)[:,None]
    return np.where((mask.sum(0)>=2)[:,None],np.maximum(0.,signal-4*noise),0.)


@dataclass(frozen=True)
class Layout:
    """Fixed typed facet IDs (i,j), component 0..3; i=j means marginal."""
    slots:tuple
    budget:int
    mode:str

    def __post_init__(self):
        if self.mode not in ('global','shuffled_global','flat_covariance','flat_marginal','local_learned','local_fixed'):
            raise ValueError('unknown topology')
        if type(self.budget) is not int or not 1<=self.budget<=MAX_EDGES:
            raise ValueError("edge budget")
        s=tuple(tuple(r) for r in self.slots)
        if (len(s)>self.budget or len(s)!=len(set(s)) or
            any(len(r)!=3 or any(type(v) is not int for v in r) or
                not (0<=r[0]<=r[1]<64 and 0<=r[2]<(2 if r[0]==r[1] else 4)) for r in s)):
            raise ValueError("invalid or duplicate slot")
        object.__setattr__(self,"slots",s)

    @property
    def layout_bytes(self):
        return 3*len(self.slots)

    @property
    def typed_slots(self):
        return tuple((LABELS[i],LABELS[j],k) for i,j,k in self.slots)

    @property
    def pin(self):
        return sha256(repr((SCHEMA_PIN,self.mode,self.budget,self.slots)).encode()).hexdigest()


def _select(data,mode,budget,seed=0,degree=2):
    names,cov,pair,local,masks,_,_=data
    if mode=='shuffled_global':
        names=np.random.default_rng(seed).permutation(names)
    if mode=='flat_marginal':
        score=_quality(names,local,masks)
        order=np.argsort(-score.ravel(),kind='stable')
        ss=[(int(idx//2),int(idx//2),int(idx%2)) for idx in order[:budget]]
        return Layout(tuple(ss),budget,mode)
    allowed=np.ones(E,bool)
    if mode=='local_learned':allowed=I//8==J//8
    elif mode=='local_fixed':
        allowed=(I//8==J//8)&((J-I==1)|(J-I==7))
    elif mode not in ('global','shuffled_global','flat_covariance'):
        raise ValueError("unknown topology")
    score=_quality(names,cov,pair)
    order=np.argsort(-score.ravel(),kind='stable')
    used=set();counts=np.zeros(64,int);slots=[]
    for idx in order:
        e,k=divmod(int(idx),4);a,b=int(I[e]),int(J[e])
        if not allowed[e]:continue
        if mode!='flat_covariance' and (e in used or counts[a]>=degree or counts[b]>=degree):continue
        used.add(e);counts[a]+=1;counts[b]+=1;slots.append((a,b,k))
        if len(slots)==budget:break
    return Layout(tuple(slots),budget,mode)


def choose(observations,mode='global',budget=8,*,seed=0):
    if type(budget) is not int or not 1<=budget<=MAX_EDGES:
        raise ValueError("edge budget")
    return _select(_collect(observations),mode,budget,seed)


_EDGE={(int(i),int(j)):n for n,(i,j) in enumerate(zip(I,J))}


def _project(data,layout):
    _,cov,pair,local,masks,_,_=data
    rows=np.zeros((len(cov),len(layout.slots)));valid=np.zeros(rows.shape,bool)
    for k,(i,j,c) in enumerate(layout.slots):
        if i==j:rows[:,k]=local[:,i,c];valid[:,k]=masks[:,i]
        else:
            e=_EDGE[i,j];rows[:,k]=cov[:,e,c];valid[:,k]=pair[:,e]
    return rows,valid

def _project_records(observations,layout):
    """Observe selected slots only; no all-pairs query work."""
    if not isinstance(observations,(tuple,list)) or not 1<=len(observations)<=MAX_GROUPS:
        raise ValueError("bounded observations")
    names=[];groups=set();pins=set();rows=[];valid=[]
    n=len(layout.slots)
    i=np.asarray([a for a,_,_ in layout.slots],dtype=int)
    j=np.asarray([b for _,b,_ in layout.slots],dtype=int)
    coord=np.asarray([k for _,_,k in layout.slots],dtype=int)
    pairs=(i!=j);local=~pairs
    for name,group,values,known in observations:
        _ref(name);_ref(group)
        if group in groups:raise ValueError("repeated group")
        groups.add(group)
        p,m=_window(values,known);x=p@_reduce(3)@VERTICES
        v=np.ascontiguousarray(values,dtype='<f8');k=np.ascontiguousarray(known,dtype=bool)
        pin=sha256(v.tobytes()+k.tobytes()).hexdigest()
        if pin in pins:raise ValueError("repeated observed content")
        pins.add(pin);names.append(name)
        row=np.zeros(n);ok=np.zeros(n,bool)
        if pairs.any():
            a=x[:,i[pairs],coord[pairs]//2]
            b=x[:,j[pairs],coord[pairs]%2]
            present=m[:,i[pairs]]&m[:,j[pairs]]
            count=present.sum(0);denom=np.maximum(count,1)
            mean_a=(a*present).sum(0)/denom
            mean_b=(b*present).sum(0)/denom
            row[pairs]=(a*b*present).sum(0)/denom-mean_a*mean_b
            ok[pairs]=count>=2
        if local.any():
            a=x[:,i[local],coord[local]]
            present=m[:,i[local]];count=present.sum(0)
            row[local]=a.sum(0)/np.maximum(count,1);ok[local]=count>0
        row[~ok]=0;rows.append(row);valid.append(ok)
    return np.asarray(names),np.asarray(rows),np.asarray(valid),frozenset(groups),frozenset(pins)


@dataclass(frozen=True)
class Decision:
    status:str
    candidate:str|None
    distance:float|None=None
    margin:float|None=None
    coverage:float=0.
    execution_permitted:bool=False


@dataclass(frozen=True,eq=False)
class Bank:
    layout:Layout
    labels:tuple
    means:np.ndarray
    support:np.ndarray
    train_groups:frozenset
    train_pins:frozenset
    max_distance:float=0.
    min_margin:float=float('inf')
    min_coverage:float=.5
    calibrated:bool=False
    cal_groups:frozenset=frozenset()
    cal_pins:frozenset=frozenset()

    def __post_init__(self):
        a,b=np.asarray(self.means),np.asarray(self.support)
        if (type(self.layout) is not Layout or type(self.labels) is not tuple or len(set(self.labels))!=len(self.labels) or
            a.shape!=b.shape or a.shape!=(len(self.labels),len(self.layout.slots)) or
            not np.isfinite(a).all() or b.dtype.kind not in 'iu' or np.any(b<0) or np.any(b>MAX_GROUPS) or
            np.any(a[b<2]!=0)):
            raise ValueError('prototype shape or support')
        for name in self.labels:_ref(name)
        object.__setattr__(self,'means',_freeze(self.means,'<f8'))
        object.__setattr__(self,'support',_freeze(self.support,'<u2'))

    @classmethod
    def fit(cls,observations,mode='global',budget=8,*,seed=0):
        if type(budget) is not int or not 1<=budget<=MAX_EDGES:
            raise ValueError("edge budget")
        data=_collect(observations);names,_,_,_,_,groups,pins=data
        layout=_select(data,mode,budget,seed);r,k=_project(data,layout)
        labels=tuple(np.unique(names).tolist());means=[];support=[]
        for name in labels:
            use=names==name;s=k[use].sum(0)
            a=r[use].sum(0)/np.maximum(s,1);a[s<2]=0
            means.append(a);support.append(s)
        return cls(layout,labels,np.asarray(means),np.asarray(support),groups,pins)

    def _ranking(self,row,known):
        n=int(known.sum());total=len(self.layout.slots)
        if not n or not total:return None
        use=(self.support>=2)&known
        # Compare only a common supported feature set; incomparable coverage may
        # not make a candidate appear artificially closer.
        common=use.all(0);count=int(common.sum())
        coverage=count/total
        if count==0:return None
        d=((self.means[:,common]-row[common])**2).mean(1)
        if len(d)<2:return None
        rank=np.argsort(d,kind='stable');a,b=rank[:2]
        return self.labels[a],float(d[a]),float(d[b]-d[a]),coverage

    def calibrate(self,known,negative):
        # Distinct known and source-unqualified calibration groups; no held data.
        from dataclasses import replace
        a,b=_project_records(known,self.layout),_project_records(negative,self.layout)
        if (self.train_groups&(a[-2]|b[-2]) or a[-2]&b[-2] or
            self.train_pins&(a[-1]|b[-1]) or a[-1]&b[-1]):
            raise ValueError("calibration overlaps previous groups/content")
        rows,mask=a[1:3];r1=[self._ranking(x,k) for x,k in zip(rows,mask)]
        rows,mask=b[1:3];r2=[self._ranking(x,k) for x,k in zip(rows,mask)]
        best=(0,0.,float('inf'),1.)
        # Fixed conservative coverage/margin/distance candidate family.
        for coverage in (.25,.5,.75,1.):
            for margin in (1e-10,.0001,.001,.005,.01,.025,.05):
                for distance in (.0001,.001,.005,.01,.025,.05,.1,.25):
                    def good(r):
                        return r is not None and r[1]<=distance and r[2]>=margin and r[3]>=coverage
                    if any(good(r) for r in r2):continue
                    admitted=[(name,r) for name,r in zip(a[0],r1) if good(r)]
                    if not admitted or any(name!=r[0] for name,r in admitted):continue
                    cand=(len(admitted),-distance,margin,coverage)
                    prev=(best[0],-best[1],best[2],best[3])
                    if cand>prev:best=(len(admitted),distance,margin,coverage)
        return replace(self,max_distance=best[1],min_margin=best[2],
                       min_coverage=best[3],calibrated=bool(best[0]),
                       cal_groups=a[-2]|b[-2],cal_pins=a[-1]|b[-1])


    def _admit(self,r):
        return self.calibrated and r is not None and r[1]<=self.max_distance and r[2]>=self.min_margin and r[3]>=self.min_coverage

    def read(self,values,known):
        # No expected label or source truth in request; candidate only.
        _,rows,mask,_,_=_project_records((('query','query',values,known),),self.layout)
        r=self._ranking(rows[0],mask[0])
        if r is None:return Decision('no_overlap',None)
        ok=self._admit(r)
        return Decision('candidate' if ok else 'abstain',r[0] if ok else None,*r[1:])

    def evaluate(self,observations):
        a=_project_records(observations,self.layout)
        if (a[-2]&(self.train_groups|self.cal_groups) or
            a[-1]&(self.train_pins|self.cal_pins)):
            raise ValueError("held groups/content overlap")
        rows,k=a[1:3];out=[]
        for name,row,known in zip(a[0],rows,k):
            r=self._ranking(row,known)
            admit=self._admit(r)
            out.append((str(name),r[0] if admit else None,r))
        return tuple(out)
