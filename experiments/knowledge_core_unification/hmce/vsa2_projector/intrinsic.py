"""Evidence-calibrated geometry sidecar. No atlas, HKB or physical writes."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from hashlib import sha256
import math
import numpy as np
from .semantic_atlas import _sha, _vec, _text
from .experience import _hex

WIDTH=64
RANKS=(2,4,8,12,16,24,32,48,64)

@dataclass(frozen=True)
class Evidence:
    group:str
    source:str
    label:str|None
    point:tuple
    origin:str="observed"
    def __post_init__(self):
        _text(self.group);_hex(self.source)
        if self.label is not None:_text(self.label)
        object.__setattr__(self,"point",_vec(self.point))
        if self.origin!="observed":raise ValueError("observed evidence only")

def partition(parts):
    groups=set();sources=set();out=[]
    for part in parts:
        part=tuple(part)
        if not 1<=len(part)<=2048 or any(type(e) is not Evidence for e in part):
            raise ValueError("bounded observed partitions")
        g={e.group for e in part};s={e.source for e in part}
        if g&groups or s&sources or len(s)!=len(part):raise ValueError("group/source overlap")
        groups|=g;sources|=s;out.append(part)
    return tuple(out)

def upper_binomial(errors,n,alpha=.05):
    """Exact one-sided Clopper-Pearson, independent admitted groups assumption."""
    if type(n) is not int or type(errors) is not int or not 0<=errors<=n or not 0<alpha<1:
        raise ValueError("binomial counts")
    if n==0 or errors==n:return 1.
    lo,hi=0.,1.
    for _ in range(60):
        p=(lo+hi)/2
        # bounded N, log-space avoids underflow
        terms=[math.lgamma(n+1)-math.lgamma(k+1)-math.lgamma(n-k+1)+k*math.log(p)+(n-k)*math.log1p(-p)
               for k in range(errors+1)]
        m=max(terms);cdf=math.exp(m)*sum(math.exp(t-m) for t in terms)
        if cdf>alpha:lo=p
        else:hi=p
    return hi

@dataclass(frozen=True)
class LocalGeometry:
    label:str
    center:tuple
    basis:tuple
    variances:tuple
    rank:int
    scale:float
    select_worst_residual:float
    def values(self,points):
        x=np.asarray(points,dtype=float)-np.asarray(self.center)
        b=np.asarray(self.basis)[:self.rank]
        z=x@b.T
        residual=x-z@b
        sq=np.einsum("ij,ij->i",x,x)
        loss=np.einsum("ij,ij->i",residual,residual)
        return z,loss,np.divide(loss,sq,out=np.zeros_like(loss),where=sq>1e-24)
    def score(self,points,mode):
        x=np.asarray(points,dtype=float)-np.asarray(self.center)
        if mode=="euclidean":return np.einsum("ij,ij->i",x,x)
        z,loss,_=self.values(points)
        v=np.asarray(self.variances)[:self.rank]
        # shrinkage floor prevents exploding scores along nearly-null axes
        return (np.sum(z*z/(.8*v+.2*self.scale),axis=1)+loss/self.scale)/WIDTH

def _fit_local(label,fit,select,max_residual):
    f=np.asarray([e.point for e in fit if e.label==label])
    s=np.asarray([e.point for e in select if e.label==label])
    if len(f)<8 or not len(s):raise ValueError("local fit/select support")
    mu=f.mean(0);x=f-mu
    # full orthogonal completion makes the 64D fallback lossless,
    # even when the number of fit examples is less than 64.
    _,sing,basis=np.linalg.svd(x,full_matrices=True)
    var=np.zeros(WIDTH);var[:len(sing)]=sing**2/max(1,len(f)-1)
    scale=max(float(var.mean()),1e-9)
    centered=s-mu;norm=np.sum(centered**2,axis=1)
    for k in RANKS:
        residual=centered-(centered@basis[:k].T)@basis[:k]
        rel=np.divide(np.sum(residual**2,axis=1),norm,out=np.zeros(len(s)),where=norm>1e-24)
        worst=float(rel.max())
        if worst<=max_residual or k==WIDTH:break
    return LocalGeometry(label,tuple(mu),tuple(map(tuple,basis)),tuple(var),k,scale,worst)

def _scores(geometries,rows,mode):
    if mode not in ("euclidean","adaptive"):raise ValueError("metric")
    a=np.asarray([x.point for x in rows]);m=np.stack([g.score(a,mode) for g in geometries],axis=1)
    order=np.argsort(m,axis=1,kind="stable")
    i=np.arange(len(rows));first=m[i,order[:,0]];second=m[i,order[:,1]]
    margin=(second-first)/np.maximum(second,1e-12)
    return [(geometries[j].label,float(d),float(gap)) for j,d,gap in zip(order[:,0],first,margin)]

def _counts(rows,scores,cut,gap):
    accepted={};correct=wrong=denied=0
    for e,(label,d,m) in zip(rows,scores):
        if d<=cut and m>=gap and m>0:
            ok=e.label==label
            accepted[e.group]=accepted.get(e.group,True) and ok
            correct+=ok;wrong+=not ok
        else:denied+=1
    n=len(accepted);errors=sum(not v for v in accepted.values())
    return dict(n=len(rows),known=sum(e.label is not None for e in rows),correct=correct,wrong=wrong,
                unknown=denied,accepted_groups=n,error_groups=errors,upper95=upper_binomial(errors,n))

def _select(rows,scores):
    # Thresholds predeclared via select quantiles; never inspect cal or held.
    vals=np.asarray([d for _,d,_ in scores])
    best=None
    for q in (.10,.25,.40,.55,.70,.85,1.):
        cut=float(np.quantile(vals,q))
        for gap in (0.,.05,.10,.20,.35,.50,.70):
            c=_counts(rows,scores,cut,gap)
            # no false admissions on selection preferred; zero admission
            # stays unqualified on independent calibration.
            key=(-c["wrong"],c["correct"],c["accepted_groups"],gap,-cut)
            if best is None or key>best[0]:best=(key,cut,gap,c)
    return best[1:]

@dataclass(frozen=True)
class Profile:
    geometries:tuple
    metric:str
    cutoff:float
    margin:float
    qualified:bool
    compression_verified:bool
    evidence_sha:str
    max_residual:float
    def digest(self):return _sha(asdict(self))
    def route(self,point):
        row=Evidence("query","0"*64,None,point)
        label,d,gap=_scores(self.geometries,(row,),self.metric)[0]
        if not self.qualified:return {"status":"unqualified","label":None,"profile_sha":self.digest()}
        if d>self.cutoff or gap<self.margin or gap<=0:
            return {"status":"unknown","label":None,"profile_sha":self.digest()}
        return {"status":"candidate","label":label,"score":d,"margin":gap,"profile_sha":self.digest()}
    def project(self,label,point):
        # Advisory reconstruction only. Per-query residual check; never
        # overwrite historical chart or memory. Full width fallback on novel residual.
        p=np.asarray(_vec(point))
        g=next((x for x in self.geometries if x.label==label),None)
        if g is None:raise ValueError("unknown geometry label")
        z,_,rel=g.values(p[None,:])
        if not self.qualified or not self.compression_verified or rel[0]>self.max_residual:
            return {"width":WIDTH,"point":tuple(p),"reason":"full_width_fallback"}
        decoded=np.asarray(g.center)+z[0]@np.asarray(g.basis)[:g.rank]
        return {"width":g.rank,"point":tuple(decoded),"relative_residual":float(rel[0]),"reason":"diagnostic_projection"}

def train(fit,select,cal,*,max_residual=.12,risk=.25,min_groups=12):
    fit,select,cal=partition((fit,select,cal))
    if not 0<max_residual<1 or not 0<risk<1 or min_groups<8:raise ValueError("policy")
    labels=sorted({e.label for e in fit if e.label is not None})
    if not 2<=len(labels)<=64 or any(e.label is not None and e.label not in labels for e in select+cal):
        raise ValueError("known label set")
    models=tuple(_fit_local(l,fit,select,max_residual) for l in labels)
    choices={}
    for mode in ("euclidean","adaptive"):
        scores=_scores(models,select,mode)
        cutoff,gap,count=_select(select,scores)
        choices[mode]=(cutoff,gap,count)
    # freeze selected metric before calibration; tie favors simpler Euclidean
    mode=max(choices,key=lambda k:(-choices[k][2]["wrong"],choices[k][2]["correct"],k=="euclidean"))
    cutoff,gap,selection=choices[mode]
    calibration=_counts(cal,_scores(models,cal,mode),cutoff,gap)
    residuals={}
    for g in models:
        a=np.asarray([e.point for e in cal if e.label==g.label])
        if not len(a):raise ValueError("missing local calibration class")
        residuals[g.label]=float(g.values(a)[2].max())
    compressed=all(v<=max_residual for v in residuals.values())
    qualified=calibration["accepted_groups"]>=min_groups and calibration["upper95"]<=risk
    receipt=_sha([[asdict(e) for e in p] for p in (fit,select,cal)])
    profile=Profile(models,mode,cutoff,gap,qualified,compressed,receipt,max_residual)
    report=dict(metric=mode,rank={g.label:g.rank for g in models},select_worst_residual={g.label:g.select_worst_residual for g in models},
                cal_worst_residual=residuals,selection=selection,calibration=calibration,qualified=qualified,
                compression_verified=compressed,profile_sha=profile.digest(),risk_limit=risk,
                select_controls={k:v[2] for k,v in choices.items()})
    return profile,report

def evaluate(profile,fit,select,cal,held):
    fit,select,cal,held=partition((fit,select,cal,held))
    if profile.evidence_sha!=_sha([[asdict(e) for e in p] for p in (fit,select,cal)]):
        raise ValueError("profile evidence mismatch")
    scores=_scores(profile.geometries,held,profile.metric)
    raw=_counts(held,scores,profile.cutoff,profile.margin)
    actual=raw if profile.qualified else _counts(held,scores,-1.,1.)
    controls={}
    for mode in ("euclidean","adaptive"):
        c,g,_=_select(select,_scores(profile.geometries,select,mode))
        sc=_scores(profile.geometries,held,mode)
        controls[mode]={"raw_known_correct":sum(e.label==l for e,(l,_,_) in zip(held,sc) if e.label is not None),
                        "select_gated_held":_counts(held,sc,c,g)}
    a=np.asarray([e.point for e in fit if e.label is not None]);labels=[e.label for e in fit if e.label is not None]
    controls["nearest_fit_correct"]=sum(labels[np.argmin(np.sum((a-np.asarray(e.point))**2,axis=1))]==e.label for e in held if e.label is not None)
    held_res={g.label:float(g.values(np.asarray([e.point for e in held if e.label==g.label]))[2].max())
              for g in profile.geometries if any(e.label==g.label for e in held)}
    return {"actual":actual,"ungated_by_calibration":raw,"controls":controls,"held_worst_residual":held_res,
            "projection_fallback":sum(profile.project(e.label,e.point)["width"]==WIDTH for e in held if e.label is not None)}
