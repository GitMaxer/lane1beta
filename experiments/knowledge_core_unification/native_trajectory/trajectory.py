"""RFC21 bounded source-conditioned residual plasticity, detached only."""
from dataclasses import dataclass
import hashlib
import json
import numpy as np

MAX_D=4096
MAX_DOCS=128
TICKS=5
RANK=8
RIDGE=.25
MARGIN=.05

def digest(o):
    return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def readonly(x):
    a=np.ascontiguousarray(x,dtype=np.float64)
    return np.frombuffer(a.tobytes(),dtype=np.float64).reshape(a.shape)

def require(cond,why):
    if not cond: raise ValueError(why)

@dataclass(frozen=True,eq=False)
class Episode:
    cohort:str
    document:str
    source_pin:str
    group:tuple
    role:str
    path:tuple
    template:int
    ticks:tuple
    state:np.ndarray

    def __post_init__(self):
        require(type(self.cohort) is str and 0<len(self.cohort)<=256,"cohort")
        for pin in (self.document,self.source_pin):
            require(type(pin) is str and len(pin)==64 and all(c in "0123456789abcdef" for c in pin),"pin")
        require(type(self.group) is tuple and len(self.group)==2 and len(set(self.group))==2
                and self.group==tuple(sorted(self.group)) and all(type(v) is str and 0<len(v)<=256 for v in self.group),"entity pair")
        require(self.role in ("giver","receiver") and type(self.path) is tuple and len(self.path)==3
                and len(set(self.path))==3 and all(type(v) is str and 0<len(v)<=32 for v in self.path),"source labels")
        require(type(self.template) is int and self.template in (0,1,2),"template")
        require(type(self.ticks) is tuple and len(self.ticks)==TICKS and all(type(t) is int and t>0 for t in self.ticks)
                and all(b==a+1 for a,b in zip(self.ticks,self.ticks[1:])),"consecutive measured ticks")
        a=np.asarray(self.state,dtype=np.float64)
        require(a.ndim==2 and a.shape[0]==TICKS and 1<=a.shape[1]<=MAX_D and np.isfinite(a).all()
                and np.max(np.abs(a))<=1e6,"bounded finite measured states")
        object.__setattr__(self,"state",readonly(a))

    def record(self):
        return {k:getattr(self,k) for k in ("cohort","document","source_pin","group","role","path","template","ticks")}|{"state":self.state.tolist()}

def _validate(*sets,group_disjoint=False):
    require(all(sets) and sum(map(len,sets))<=MAX_DOCS,"empty/oversized evidence")
    all_ep=sum(map(tuple,sets),())
    require(all(type(e) is Episode for e in all_ep),"episode type")
    require(len({e.cohort for e in all_ep})==1 and len({e.state.shape for e in all_ep})==1,"mixed cohort/space")
    require(len({e.document for e in all_ep})==len(all_ep) and len({e.source_pin for e in all_ep})==len(all_ep),"replayed document or receipt")
    if group_disjoint:
        seen=set()
        for s in sets:
            entities={v for e in s for v in e.group}
            require(not seen&entities,"shared entity across hold split")
            seen|=entities

def _basis(a):
    # SVD only in the small observation subspace, never allocate d*d.
    _,s,vt=np.linalg.svd(a,full_matrices=False)
    rank=min(RANK,int(np.count_nonzero(s>max(1e-12,s[0]*1e-8))) if len(s) else 0)
    return readonly(vt[:rank].T)

def _ridge(x,y):
    # Fixed ridge penalty, observation-count normalized; fit only.
    return readonly(np.linalg.solve(x.T@x/len(x)+RIDGE*np.eye(x.shape[1]),x.T@y/len(x)))

class Bank:
    def __init__(self,fit):
        self.fit=tuple(fit); _validate(self.fit)
        self.d=self.fit[0].state.shape[1]; self.cohort=self.fit[0].cohort
        self.paths=tuple(sorted({e.path for e in self.fit}));self.roles=tuple(sorted({e.role for e in self.fit}))
        x=np.concatenate([e.state[:-1] for e in self.fit]); y=np.concatenate([e.state[1:] for e in self.fit]); delta=y-x
        self.origin=readonly(x.mean(0));self.scale=max(1e-10,float(np.sqrt(np.mean(np.sum((x-self.origin)**2,axis=1)))))
        self.ds=max(1e-10,float(np.sqrt(np.mean(np.sum(delta**2,axis=1)))))
        self.c=_basis((x-self.origin)/self.scale); self.b=_basis(delta/self.ds)
        self.cap=1.25*float(np.max(np.linalg.norm(delta,axis=1)))
        self.mean=readonly(np.mean(np.stack([np.diff(e.state,axis=0) for e in self.fit]),axis=0))
        self.w={}
        # Fixed source label permutation across docs, not target-aware.
        paths=[e.path for e in self.fit]
        perm=np.random.default_rng(21021).permutation(len(paths))
        for mode in ("state","source","shuffle"):
            xx=[]; yy=[]
            for i,e in enumerate(self.fit):
                path=paths[int(perm[i])] if mode=="shuffle" else e.path
                for p in range(TICKS-1):
                    xx.append(self.features(e.state[p],p,e.role,path,mode!="state"))
                    yy.append((e.state[p+1]-e.state[p])@self.b/self.ds)
            self.w[mode]=_ridge(np.stack(xx),np.stack(yy))
        # Norm-preserving RFC20-style comparator in train-only state subspace.
        # Rotate only the observed subspace; outside it preserve exact x.
        self.rot=[]
        for p in range(TICKS-1):
            u=np.stack([e.state[p] for e in self.fit])@self.c
            v=np.stack([e.state[p+1] for e in self.fit])@self.c
            if self.c.shape[1]:
                a,_,bt=np.linalg.svd(u.T@v,full_matrices=False)
                # Degenerate null directions must not be arbitrary rotation.
                r=np.linalg.matrix_rank(u.T@v)
                m=a@bt if r==self.c.shape[1] else np.eye(self.c.shape[1])
            else:m=np.empty((0,0))
            self.rot.append(readonly(m))

    def features(self,x,p,role,path,conditioned):
        z=(x-self.origin)@self.c/self.scale
        ph=np.eye(TICKS-1)[p]
        common=np.r_[1.,z,ph]
        if not conditioned:return common
        # Both path and role are observed source categories, no identity ID.
        k=np.array([float(path==v) for v in self.paths]+[float(role==v) for v in self.roles])
        return np.r_[common,k,np.outer(k,ph).ravel()]

    def supports(self,role,path):
        return role in self.roles and path in self.paths

    def hop(self,x,p,role,path,mode):
        x=np.asarray(x,dtype=np.float64)
        require(x.shape==(self.d,) and np.isfinite(x).all() and type(p) is int and 0<=p<TICKS-1,"invalid prediction")
        if mode=="persistence" or (mode in ("source","shuffle") and not self.supports(role,path)):return x.copy()
        if mode=="phase":delta=self.mean[p]
        elif mode=="orthogonal":
            u=x@self.c
            return x+(u@self.rot[p]-u)@self.c.T
        elif mode in self.w:
            f=self.features(x,p,role,path,mode!="state")
            delta=(f@self.w[mode])@self.b.T*self.ds
        else: raise ValueError("unknown mode")
        n=float(np.linalg.norm(delta))
        if n>self.cap and n>0:delta=delta*(self.cap/n)
        return x+delta

    def coefficients(self):
        # Deployment storage (source model, excluding baselines/observations).
        return int(self.origin.size+self.c.size+self.b.size+self.w["source"].size+3)

    def predict(self,e,mode):
        require(e.cohort==self.cohort and e.state.shape[1]==self.d,"foreign coordinate/cohort")
        closed=[e.state[0]]; one=[]
        for t in range(TICKS-1):
            one.append(self.hop(e.state[t],t,e.role,e.path,mode))
            closed.append(self.hop(closed[-1],t,e.role,e.path,mode))
        return np.stack(one),np.stack(closed[1:])

MODES=("persistence","phase","state","orthogonal","shuffle","source")
CONTROLS=MODES[:-1]

def evaluate(bank,episodes,mode):
    docs={}
    for e in episodes:
        one,closed=bank.predict(e,mode)
        y=e.state[1:]
        docs[e.document]={"one":float(np.mean(np.sum((one-y)**2,axis=1))),
                         "roll":float(np.mean(np.sum((closed-y)**2,axis=1)))}
    return {k:float(np.mean([v[k] for v in docs.values()])) for k in ("one","roll")}|{"docs":docs}

def comparison(bank,episodes):
    return {m:evaluate(bank,episodes,m) for m in MODES}

def qualify(bank,cal):
    _validate(bank.fit,cal)
    metrics=comparison(bank,cal)
    # Choose the strongest controls separately by metric on calibration
    # only. Strong per-document constraint against each winning control.
    winners={k:min(CONTROLS,key=lambda m:(metrics[m][k],m)) for k in ("one","roll")}
    candidate=metrics["source"]
    cover=all(bank.supports(e.role,e.path) for e in cal)
    promote=cover and all(candidate[k]<(1-MARGIN)*metrics[winners[k]][k]-1e-12
                         and all(d[k]<=(1+MARGIN)*metrics[winners[k]]["docs"][h][k]+1e-12
                                 for h,d in candidate["docs"].items()) for k in winners)
    return bool(promote),{"accepted":bool(promote),"coverage":float(np.mean([bank.supports(e.role,e.path) for e in cal])),
                         "best_control":winners,"metrics":metrics}

class Plasticity:
    """All updates are detached transactions; no native writer or live lease."""
    def __init__(self,fit,cal):
        self.fit=tuple(fit);self.cal=tuple(cal)
        _validate(self.fit,self.cal)
        self.bank=Bank(self.fit)
        self.accepted,self.admission=qualify(self.bank,self.cal)
        self.version=0;self.attempted=False;self.audit=[]
        self.protected=self.cal; self.initial=(self.fit,self.cal); self.seen=self.fit+self.cal; self.staged=None

    def update(self,new_fit,new_cal):
        new_fit,new_cal=tuple(new_fit),tuple(new_cal)
        require(not self.attempted,"one staged update per disposable bank")
        _validate(self.fit,self.cal,new_fit,new_cal)
        shadow=Bank(self.fit+new_fit)
        accepted,receipt=qualify(shadow,new_cal)
        protected_new=evaluate(shadow,self.protected,"source")
        incumbent=evaluate(self.bank,self.protected,"source" if self.accepted else "persistence")
        protected_ok=all(protected_new[k]<=(1+MARGIN)*incumbent[k]+1e-12
                         and all(v[k]<=(1+MARGIN)*incumbent["docs"][h][k]+1e-12
                                 for h,v in protected_new["docs"].items()) for k in ("one","roll"))
        # Requalify all current calibration documents; never fit them.
        union_ok,union=qualify(shadow,self.cal+new_cal)
        promote=bool(accepted and protected_ok and union_ok)
        item={"promoted":promote,"new_cal":receipt,"protected_ok":protected_ok,
              "protected_new":protected_new,"protected_incumbent":incumbent,"all_cal":union,
              "version_before":self.version,"version_after":self.version+int(promote)}
        if promote:
            self.fit+=new_fit;self.cal+=new_cal;self.bank=shadow;self.accepted=True
            self.admission=union;self.version+=1
        self.seen+=new_fit+new_cal;self.staged=(new_fit,new_cal);self.attempted=True;self.audit.append(item)
        return item

    def hold(self,episodes,*,disjoint_entities=False):
        episodes=tuple(episodes)
        # Rejected update windows are also reserved forever.
        _validate(self.seen,episodes)
        if disjoint_entities:
            # Even a rejected update exposed its entities to selection; a
            # later same-group shadow diagnostic is not an unseen-entity hold.
            require(not {i for e in self.seen for i in e.group}&{i for e in episodes for i in e.group},"entity hold leakage")
        metrics=comparison(self.bank,episodes)
        # A calibrated law in one identity-pair domain is not evidence that
        # its dynamics survives a domain shift. Unseen groups get persistence;
        # raw shadow metrics still reveal true zero-shot transfer or harm.
        calibrated={(e.group,e.role,e.path) for e in self.cal}
        docs={}; coverage=0
        for e in episodes:
            # Marginal role/path support and a known group do not establish
            # that the joint source slot was independently calibrated.
            allowed=self.accepted and (e.group,e.role,e.path) in calibrated and self.bank.supports(e.role,e.path)
            coverage+=int(allowed)
            docs[e.document]=metrics["source" if allowed else "persistence"]["docs"][e.document]
        effective={k:float(np.mean([v[k] for v in docs.values()])) for k in ("one","roll")}|{"docs":docs}
        return {"admitted":self.accepted,"coverage":coverage/len(episodes),
                "metrics":metrics,"effective":effective,"coefficients":self.bank.coefficients(),
                "state_rank":self.bank.c.shape[1],"residual_rank":self.bank.b.shape[1]}

    def checkpoint(self):
        payload={"schema":1,"fit":[e.record() for e in self.initial[0]],
                 "cal":[e.record() for e in self.initial[1]],
                 "staged":None if self.staged is None else [[e.record() for e in seq] for seq in self.staged],
                 "version":self.version,"attempted":self.attempted}
        return {"payload":payload,"sha256":digest(payload)}

    @classmethod
    def replay(cls,checkpoint,expected):
        p=checkpoint["payload"]
        require(checkpoint["sha256"]==expected==digest(p) and p["schema"]==1,"checkpoint pin")
        require(type(p["version"]) is int and p["version"] in (0,1) and type(p["attempted"]) is bool
                and (p["version"]==0 or p["attempted"]),"checkpoint disposition")
        def unpack(a):
            require(len(a)<=MAX_DOCS,"checkpoint cap")
            return tuple(Episode(**(r|{k:tuple(r[k]) for k in ("group","path","ticks")})) for r in a)
        # Detached observation replay requalifies; cannot restore live trust.
        b=cls(unpack(p["fit"]),unpack(p["cal"]))
        if p["staged"] is not None:
            require(type(p["staged"]) is list and len(p["staged"])==2,"staged checkpoint")
            b.update(*[unpack(seq) for seq in p["staged"]])
        require(b.version==p["version"] and b.attempted==p["attempted"],"replay disposition mismatch")
        return b
