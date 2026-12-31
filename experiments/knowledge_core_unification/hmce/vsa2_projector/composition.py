"""Ordered, factorial-evidence composition. Detached candidates, not fact writes."""
from __future__ import annotations
from dataclasses import dataclass,asdict,replace
from functools import cached_property
import numpy as np
from .semantic_atlas import _sha,_vec,_text,Ref,Catalog
from .experience import _hex
from .intrinsic import upper_binomial

@dataclass(frozen=True,order=True)
class Frame:
    namespace:str
    space:int
    revision:int
    sha:str
    def __post_init__(self):
        _text(self.namespace);_hex(self.sha)
        if any(type(x) is not int or x<1 for x in (self.space,self.revision)):raise ValueError("positive frame revision")

def chart_frame(catalog,ref):
    if type(catalog) is not Catalog or type(ref) is not Ref:raise ValueError("catalog chart")
    return Frame(catalog.namespace,ref.space,ref.version,_sha(asdict(catalog.chart(ref))))

@dataclass(frozen=True)
class Signature:
    left:Frame
    right:Frame
    target:Frame
    context:str
    relation:str
    def __post_init__(self):
        if any(type(x) is not Frame for x in (self.left,self.right,self.target)):raise ValueError("exact frame references")
        if len({x.namespace for x in (self.left,self.right,self.target)})!=1:raise ValueError("mixed namespace")
        _text(self.context);_text(self.relation)

@dataclass(frozen=True)
class Quartet:
    """One matched independent group: left0/1 x right0/1, outcomes 00,01,10,11."""
    signature:Signature
    group:str
    sources:tuple
    left:tuple
    right:tuple
    outcomes:tuple
    origin:str="observed"
    def __post_init__(self):
        if type(self.signature) is not Signature or self.origin!="observed":raise ValueError("observed matched group")
        _text(self.group)
        sources=tuple(self.sources)
        if len(sources)!=8 or len(set(sources))!=8:raise ValueError("eight distinct observation receipts")
        for s in sources:_hex(s)
        object.__setattr__(self,"sources",sources)
        for k,n in (("left",2),("right",2),("outcomes",4)):
            p=tuple(_vec(x) for x in getattr(self,k))
            if len(p)!=n:raise ValueError("complete factorial evidence")
            object.__setattr__(self,k,p)
        if self.left[0]==self.left[1] or self.right[0]==self.right[1]:raise ValueError("distinct intervention levels")

def validate(parts,signature):
    parts=tuple(tuple(r) for r in parts);groups=set();sources=set()
    for part in parts:
        if not 8<=len(part)<=256:raise ValueError("8..256 independent groups per part")
        for q in part:
            if type(q) is not Quartet or q.signature!=signature or q.group in groups or sources.intersection(q.sources):
                raise ValueError("scope/group/source reuse")
            groups.add(q.group);sources.update(q.sources)
    return parts

def rows(groups):
    l=[];r=[];y=[]
    for q in groups:
        for i in range(2):
            for j in range(2):
                l.append(q.left[i]);r.append(q.right[j]);y.append(q.outcomes[i*2+j])
    return np.asarray(l),np.asarray(r),np.asarray(y)

@dataclass(frozen=True)
class Local:
    center:tuple
    basis:tuple
    scales:tuple
    radius:float
    residual_limit:float=.15
    @cached_property
    def arrays(self):
        # Immutable byte-backed arrays: callers cannot turn writeability back on.
        a=tuple(np.asarray(x,dtype=float) for x in (self.center,self.basis,self.scales))
        return tuple(np.frombuffer(x.tobytes(),dtype=float).reshape(x.shape) for x in a)
    def encode(self,x):
        m,b,s=self.arrays;d=np.asarray(x)-m;z=d@b.T
        residual=np.sum((d-z@b)**2,axis=-1)/np.maximum(np.sum(d*d,axis=-1),1e-12)
        z=z/s
        supported=(residual<=self.residual_limit)&(np.linalg.norm(z,axis=-1)<=self.radius)
        return z,supported
    def decode(self,z):
        m,b,s=self.arrays
        return m+(np.asarray(z)*s)@b

def local(fit,select,rank):
    m=fit.mean(0);x=fit-m
    _,sv,v=np.linalg.svd(x,full_matrices=True)
    # Mathematical width does not license unobserved null directions.
    numeric=int(np.sum(sv>max(x.shape)*np.finfo(float).eps*sv[0]))
    if numeric<1:raise ValueError("unidentifiable constant operand")
    k=min(rank,numeric);b=v[:k];s=np.maximum(np.sqrt(np.sum((x@b.T)**2,axis=0)/len(x)),1e-5)
    z=(select-m)@b.T/s
    # Fit/select-only support, bounded relaxation; not an intrinsic rank claim.
    f=(x@b.T)/s;radius=min(float(np.max(np.linalg.norm(z,axis=1))*1.12),float(np.max(np.linalg.norm(f,axis=1))*1.5))
    return Local(tuple(m),tuple(map(tuple,b)),tuple(s),max(radius,1e-9))

def features(l,r,mode):
    l=np.atleast_2d(l);r=np.atleast_2d(r)
    cols=[np.ones((len(l),1)),l,r]
    if mode=="bilinear":cols.append((l[:,:,None]*r[:,None,:]).reshape(len(l),-1))
    return np.concatenate(cols,axis=1)

@dataclass(frozen=True)
class Model:
    left:Local
    right:Local
    mode:str
    weights:tuple
    scale:float
    @cached_property
    def w(self):
        a=np.asarray(self.weights,dtype=float);return np.frombuffer(a.tobytes(),dtype=float).reshape(a.shape)
    def predict(self,l,r):
        a,ls=self.left.encode(l);b,rs=self.right.encode(r)
        z=features(a,b,self.mode)@self.w
        return z,(ls&rs)
    def inverse(self,known,target,side):
        # Conditional, not simultaneous factorization. Difference of
        # features gives exact affine Jacobian for fixed other component.
        unknown,other=(self.left,self.right) if side=="left" else (self.right,self.left)
        known_z,ok=other.encode(known);k=len(unknown.scales)
        if not bool(ok):return None,"other_outside_support"
        def f(z):
            return features(z,known_z,self.mode) if side=="left" else features(known_z,z,self.mode)
        zero=f(np.zeros(k))@self.w
        # known_z expanded across single perturbations, no finite-difference approximation
        a=np.concatenate([(f(e)@self.w-zero) for e in np.eye(k)],axis=0)
        s=np.linalg.svd(a,compute_uv=False)
        if len(s)!=k or s[-1]<1e-5 or s[0]/s[-1]>100:return None,"conditional_rank_or_condition"
        z=np.linalg.lstsq(a.T,np.asarray(target)-zero[0],rcond=None)[0]
        point=unknown.decode(z)
        restored,supported=self.predict(point,known) if side=="left" else self.predict(known,point)
        if not bool(supported) or np.linalg.norm(restored[0]-target)/self.scale>.12:return None,"inverse_residual_or_support"
        return tuple(point),"candidate"

def fit_model(fit,select,rank,mode):
    l,r,y=rows(fit);sl,sr,_=rows(select)
    lm=local(l,sl,rank);rm=local(r,sr,rank)
    a,_=lm.encode(l);b,_=rm.encode(r);f=features(a,b,mode)
    reg=np.eye(f.shape[1])*.01;reg[0,0]=1e-9
    w=np.linalg.solve(f.T@f+reg,f.T@y)
    scale=max(float(np.sqrt(np.mean(np.sum((y-y.mean(0))**2,axis=1)))),1e-8)
    return Model(lm,rm,mode,tuple(map(tuple,w)),scale)

def _effects(y):
    # Both conditional main effects and mixed second difference.
    return np.stack((y[:,2]-y[:,0],y[:,3]-y[:,1],y[:,1]-y[:,0],y[:,3]-y[:,2],y[:,3]-y[:,2]-y[:,1]+y[:,0]),axis=1)

def assess(model,groups):
    l,r,y=rows(groups);p,support=model.predict(l,r);Y=y.reshape(-1,4,64);P=p.reshape(-1,4,64)
    error=np.linalg.norm(P-Y,axis=2)/model.scale
    effects=_effects(Y);pred_effects=_effects(P)
    ee=np.linalg.norm(effects-pred_effects,axis=2)/model.scale
    interaction=np.linalg.norm(effects[:,-1],axis=1)/model.scale
    good=support.reshape(-1,4).all(1)&(error.max(1)<=.12)&(ee.max(1)<=.20)
    n=len(groups);ok=int(good.sum())
    return {"groups":n,"pass":ok,"supported":int(support.reshape(-1,4).all(1).sum()),
            "outcome_rmse":float(np.sqrt(np.mean(error**2))),"effect_rmse":float(np.sqrt(np.mean(ee**2))),
            "interaction_rmse":float(np.sqrt(np.mean(ee[:,-1]**2))),"interaction_nonzero":int((interaction>.05).sum()),
            "upper95":upper_binomial(n-ok,n)}

def inverse_assess(model,groups,side):
    passed=0
    for q in groups:
        ok=True
        for i in range(2):
            for j in range(2):
                u,k=(q.left[i],q.right[j]) if side=="left" else (q.right[j],q.left[i])
                p,_=model.inverse(k,q.outcomes[2*i+j],side)
                radius=max(np.linalg.norm(np.asarray(u)-np.asarray((model.left if side=="left" else model.right).center)),1e-8)
                ok=ok and p is not None and np.linalg.norm(np.asarray(p)-u)/radius<=.15
        passed+=int(ok)
    n=len(groups)
    return {"n":n,"pass":passed,"upper95":upper_binomial(n-passed,n)}

@dataclass(frozen=True)
class Operator:
    signature:Signature
    model:Model
    revision:int
    qualified:bool
    interaction_qualified:bool
    inverse_left:bool
    inverse_right:bool
    cal_error:float
    cal_upper:float
    groups:tuple
    sources:tuple
    receipt:str
    @cached_property
    def digest(self):return _sha(asdict(self))
    def compose(self,left,right):
        if not self.qualified:return {"status":"unqualified","point":None}
        p,ok=self.model.predict(_vec(left),_vec(right))
        if not bool(ok):return {"status":"outside_support","point":None}
        return {"status":"candidate","point":_vec(p[0]),"operator":self.digest,"frame":asdict(self.signature.target),"origin":"inferred"}
    def decompose(self,known,target,side):
        if side not in ("left","right"):raise ValueError("conditional inverse side")
        if not self.qualified or not (self.inverse_left if side=="left" else self.inverse_right):
            return {"status":"inverse_unqualified","point":None}
        p,status=self.model.inverse(_vec(known),_vec(target),side)
        return {"status":status,"point":p,"operator":self.digest,"origin":"inferred"}

def learn(signature,fit,select,cal,revision=1):
    fit,select,cal=validate((fit,select,cal),signature)
    if type(revision) is not int or revision<1:raise ValueError("revision")
    models=[]
    for rank in (2,4,8,16,64):
        for mode in ("additive","bilinear"):
            if mode=="bilinear" and rank>8:continue
            m=fit_model(fit,select,rank,mode);r=assess(m,select);models.append((rank,mode,m,r))
    def key(item):
        rank,mode,m,r=item
        return (-r["pass"],-r["supported"],r["outcome_rmse"]+r["effect_rmse"],rank)
    base=min((x for x in models if x[1]=="additive"),key=key)
    bi=min((x for x in models if x[1]=="bilinear"),key=key)
    # Complexity is justified by selection improvement, not cal/test retuning.
    selected=bi if (bi[3]["pass"]>=base[3]["pass"] and bi[3]["outcome_rmse"]<=.8*base[3]["outcome_rmse"]
                    and bi[3]["interaction_rmse"]<=.8*base[3]["interaction_rmse"]) else base
    rank,mode,model,sel=selected
    cr=assess(model,cal);br=assess(base[2],cal)
    qualified=len(cal)>=12 and cr["upper95"]<=.25
    interaction=mode=="bilinear" and cr["interaction_nonzero"]>=len(cal)//2 and cr["interaction_rmse"]<=.8*br["interaction_rmse"]
    if mode=="bilinear" and not interaction:qualified=False
    inv={s:inverse_assess(model,cal,s) for s in ("left","right")}
    rec=_sha([[asdict(q) for q in part] for part in (fit,select,cal)])
    op=Operator(signature,model,revision,qualified,qualified and interaction,
                qualified and inv["left"]["upper95"]<=.25,qualified and inv["right"]["upper95"]<=.25,
                cr["outcome_rmse"],cr["upper95"],tuple(q.group for p in (fit,select,cal) for q in p),
                tuple(s for p in (fit,select,cal) for q in p for s in q.sources),rec)
    return op,{"mode":mode,"rank":rank,"left_rank":len(model.left.scales),"right_rank":len(model.right.scales),"qualified":qualified,"interaction_qualified":op.interaction_qualified,
               "select":sel,"cal":cr,"additive_cal":br,"inverse_cal":inv,"operator_sha":op.digest,
               "controls":[{"rank":r,"mode":m,"select":s} for r,m,_,s in models]},base[2]

def held_report(op,base,held):
    held=tuple(held)
    validate((held,),op.signature)
    if set(op.groups)&{q.group for q in held} or set(op.sources)&{s for q in held for s in q.sources}:raise ValueError("held evidence overlap")
    r=assess(op.model,held)
    return {"actual":r if op.qualified else {"groups":len(held),"pass":0,"status":"unqualified"},
            "raw":r,"additive":assess(base,held),
            "inverse":{s:inverse_assess(op.model,held,s) for s in ("left","right")},
            "inverse_admitted":{s:getattr(op,"inverse_"+s) for s in ("left","right")}}
