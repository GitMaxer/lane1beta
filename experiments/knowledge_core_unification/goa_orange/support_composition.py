"""Support-sensitive explicit ordered predictive chart maps.

Rows are paired only by exact supplied anchor identity and declared
actual group. Learned affine predictions are not observed target facts.
No missing coordinates/rows imputed into FIT, no graph search.
"""
from dataclasses import dataclass,field
from hashlib import sha256
from time import perf_counter
import numpy as np
from .benchmark_wisdm_interspace import weights,moments

@dataclass(frozen=True)
class ChartRows:
    ids:tuple[str,...]
    groups:tuple
    values:np.ndarray
    def __post_init__(self):
        if type(self.ids)is not tuple or type(self.groups)is not tuple or len(self.ids)!=len(self.groups)or len(set(self.ids))!=len(self.ids)or any(type(k)is not str or not k for k in self.ids)or any(type(g)not in (int,str)or type(g)is str and not g for g in self.groups)or len({type(g)for g in self.groups})>1:
            raise ValueError('explicit unique anchor/group inventory')
        v=np.asarray(self.values,dtype=float)
        if v.ndim!=2 or len(v)!=len(self.ids)or not 1<=v.shape[1]<=128 or not np.isfinite(v).all():raise ValueError('finite explicit chart rows')
        object.__setattr__(self,'values',np.ascontiguousarray(v))

def validate_charts(charts):
    if type(charts)is not tuple or not 1<=len(charts)<=8 or any(type(c)is not ChartRows for c in charts)or len({c.values.shape[1]for c in charts})!=1:raise ValueError('explicit chart inventory')
    by={}
    if len({type(g)for c in charts for g in c.groups})>1:raise ValueError('incompatible actual group identifier types')
    for c in charts:
        for k,g in zip(c.ids,c.groups,strict=True):
            if k in by and g!=by[k]:raise ValueError('incompatible exact anchor group')
            by[k]=g
    return by

def subset(chart,ids):
    ix={k:i for i,k in enumerate(chart.ids)}
    try:j=tuple(ix[k]for k in ids)
    except KeyError as e:raise ValueError('missing observed requested anchor')from e
    return ChartRows(tuple(ids),tuple(chart.groups[k]for k in j),chart.values[list(j)])

def pair_rows(charts,i,j,ids=None):
    if ids is None:ids=tuple(sorted(set(charts[i].ids)&set(charts[j].ids)))
    x,y=subset(charts[i],ids),subset(charts[j],ids)
    if x.groups!=y.groups:raise ValueError('conflicting actual anchor group')
    return x,y

def _fit(x,y,g,kind,alpha,rank):
    w=weights(g);mx,sx=moments(x,w);my,sy=moments(y,w);X=(x-mx)/sx;Y=(y-my)/sy;d=x.shape[1]
    if kind=='orthogonal':
        U,_,V=np.linalg.svd(X.T@(w[:,None]*Y),full_matrices=False);W=U@V
    else:
        W=np.linalg.solve(X.T@(w[:,None]*X)+alpha*np.eye(d),X.T@(w[:,None]*Y))
    if kind=='rank':
        U,S,V=np.linalg.svd(W,full_matrices=False);r=min(rank,len(S));left=U[:,:r]*S[:r];right=V[:r]
        left=left/sx[:,None];right=right*sy[None,:];b=my-mx@left@right
    else:
        left=W/sx[:,None]*sy[None,:];right=None;b=my-mx@left
    return left,right,b,my

@dataclass(frozen=True)
class AffinePrediction:
    kind:str
    left:np.ndarray
    right:np.ndarray|None
    bias:np.ndarray
    fit_target_mean:np.ndarray
    alpha:float
    fit_ids:tuple[str,...]
    fit_groups:tuple
    execution_permitted:bool=field(default=False,init=False)
    def predict(self,x):
        z=np.asarray(x,float)@self.left
        return z@self.right+self.bias if self.right is not None else z+self.bias
    @property
    def model_bytes(self):
        return self.left.nbytes+self.bias.nbytes+(self.right.nbytes if self.right is not None else 0)
    @property
    def stored_numeric_bytes(self):return self.model_bytes+self.fit_target_mean.nbytes
    @property
    def rank(self):return self.left.shape[1]if self.right is not None else self.left.shape[0]
    @property
    def digest(self):
        h=sha256(repr((self.kind,self.alpha,self.fit_ids,self.fit_groups)).encode())
        for v in (self.left,self.right,self.bias,self.fit_target_mean):
            if v is not None:h.update(np.asarray(v,dtype='<f8').tobytes())
        return h.hexdigest()

def fit_pair(x,y,kind,rank=2,minimum_groups=3):
    if type(x)is not ChartRows or type(y)is not ChartRows or type(rank)is not int or rank<1 or type(minimum_groups)is not int or minimum_groups<2 or kind not in ('rank','affine','orthogonal')or x.ids!=y.ids or x.groups!=y.groups or x.values.shape!=y.values.shape:raise ValueError('explicit compatible paired observations')
    g=np.asarray(x.groups);groups=tuple(sorted(set(g)))
    if len(groups)<minimum_groups or len(g)<max(3,rank+1):raise ValueError('insufficient independent FIT groups/rows')
    candidates=(0.,)if kind=='orthogonal'else(.001,.01,.1,1.)
    loss=[]
    for alpha in candidates:
        rows=[]
        for group in groups:
            m=g!=group
            A,B,b,_=_fit(x.values[m],y.values[m],g[m],kind,alpha,rank)
            pred=x.values[~m]@A
            if B is not None:pred=pred@B
            pred=pred+b;_,scale=moments(y.values[m],weights(g[m]))
            rows.append(float(np.mean(((pred-y.values[~m])/scale)**2)))
        loss.append(float(np.mean(rows)))
    alpha=min(zip(loss,candidates,strict=True),key=lambda p:(p[0],p[1]))[1]
    A,B,b,mean=_fit(x.values,y.values,g,kind,alpha,rank)
    return AffinePrediction(kind,A,B,b,mean,float(alpha),x.ids,x.groups)

@dataclass(frozen=True)
class ChartComposition:
    route:tuple[int,...]
    support_kind:str
    maps:tuple[AffinePrediction,...]
    observed_rows:int
    paired_rows:int
    common_ids:tuple[str,...]
    common_groups:tuple
    execution_permitted:bool=field(default=False,init=False)
    def predict(self,x):
        z=np.asarray(x,float)
        for m in self.maps:z=m.predict(z)
        return z
    @property
    def map_bytes(self):return sum(m.model_bytes for m in self.maps)
    @property
    def stored_numeric_bytes(self):return sum(m.stored_numeric_bytes for m in self.maps)
    @property
    def digest(self):return sha256(repr((self.route,self.support_kind,self.common_ids,self.common_groups,tuple(m.digest for m in self.maps))).encode()).hexdigest()

def fit_composition(charts,route,mode,kind,*,rank=2,minimum_groups=3,seed=0):
    by=validate_charts(charts)
    if type(route)is not tuple or not 2<=len(route)<=len(charts)or len(set(route))!=len(route)or any(type(i)is not int or not 0<=i<len(charts)for i in route):raise ValueError('explicit bounded ordered chart route')
    if mode not in ('common','independent','matched','matched_budget')or type(seed)is not int:raise ValueError('explicit support policy')
    common=tuple(sorted(set.intersection(*(set(charts[i].ids)for i in route))))
    cg=tuple(sorted({by[k]for k in common}));edges=tuple(zip(route[:-1],route[1:],strict=True))
    maps=[];observed=set();paired=0
    for i,j in edges:
        ids=tuple(sorted(set(charts[i].ids)&set(charts[j].ids)))
        if mode=='common':ids=common
        if mode in ('matched','matched_budget'):
            counts={g:sum(by[k]==g for k in common)for g in cg}
            if mode=='matched_budget':
                # Conservative per-actor cap: even if B rows are entirely
                # disjoint between two edges, total chart-coordinate reads
                # cannot exceed the common triple acquisition budget.
                counts={g:len(route)*v//(2*len(edges))for g,v in counts.items()}
            chosen=[]
            for g,count in counts.items():
                eligible=[k for k in ids if by[k]==g];eligible.sort(key=lambda k:sha256(repr((seed,i,j,k)).encode()).hexdigest())
                chosen.extend(eligible[:count])
            ids=tuple(sorted(chosen))
        x,y=pair_rows(charts,i,j,ids);maps.append(fit_pair(x,y,kind,rank,minimum_groups))
        observed.update((i,k)for k in ids);observed.update((j,k)for k in ids);paired+=len(ids)
    return ChartComposition(route,mode,tuple(maps),len(observed),paired,common,cg)

def balanced_prefix(ids,groups,limit,seed):
    if type(limit)is not int or limit<1:raise ValueError('explicit target acquisition cap')
    by={g:[]for g in set(groups)}
    for k,g in zip(ids,groups,strict=True):by[g].append(k)
    for g,v in by.items():v.sort(key=lambda k:sha256(repr((seed,g,k)).encode()).hexdigest())
    chosen=[]
    for i in range(max(map(len,by.values()))):
        for g in sorted(by):
            if i<len(by[g])and len(chosen)<limit:chosen.append(by[g][i])
    return tuple(sorted(chosen))

def fit_direct_budget(charts,route,kind,max_coordinate_rows,*,rank=2,minimum_groups=3,seed=0):
    i,j=route;ids=tuple(sorted(set(charts[i].ids)&set(charts[j].ids)));x,_=pair_rows(charts,i,j,ids)
    keep=balanced_prefix(ids,x.groups,min(len(ids),max_coordinate_rows//2),seed);p,q=pair_rows(charts,i,j,keep)
    m=fit_pair(p,q,kind,rank,minimum_groups)
    return ChartComposition(route,'direct_budget',(m,),2*len(keep),len(keep),keep,tuple(sorted(set(p.groups))))

@dataclass(frozen=True)
class CollapsedPrediction:
    """Optional serving coefficients of a fitted affine path.

    Exact *mathematical* composition, not bitwise binary64 execution parity;
    original ordered support proof remains mandatory. This object cannot
    authorize a current source query and carries no observed target values.
    """
    left:np.ndarray
    right:np.ndarray|None
    bias:np.ndarray
    ordered_model_sha:str
    execution_permitted:bool=field(default=False,init=False)
    def predict(self,x):
        z=np.asarray(x,float)@self.left
        return z@self.right+self.bias if self.right is not None else z+self.bias
    @property
    def model_bytes(self):return self.left.nbytes+self.bias.nbytes+(self.right.nbytes if self.right is not None else 0)

def collapse_predictor(model):
    if type(model)is not ChartComposition or not model.maps:raise ValueError('ordered fitted prediction required')
    left=model.maps[0].left.copy();right=None if model.maps[0].right is None else model.maps[0].right.copy();b=model.maps[0].bias.copy()
    for m in model.maps[1:]:
        b=m.predict(b)
        if right is not None and m.right is not None:
            # Keep original rank bound; only inner low-rank contraction.
            left=left@(right@m.left);right=m.right.copy()
        else:
            dense=left@right if right is not None else left
            left=dense@m.left;right=None if m.right is None else m.right.copy()
    return CollapsedPrediction(left,right,b,model.digest)
