"""RFC25 bounded source-indexed causal response charts (research only).

A chart is a finite, state-bound response dictionary, not a Jacobian or a
certificate of global impossibility. All predicted actions require a new
physical receipt. No decoder or organism weights are modified here.
"""
from dataclasses import dataclass
import hashlib
import itertools
import json
import numpy as np

T, W, Z, N, D = 6, 64, 3, 128, 4
PHASES=(1,2,3)
ROLES=("agent","recipient")
BUDGET=.36
GOAL_T=4
EPS=1e-6
VALID_MAX=.50
PRED_MAX=.40
REAL_MAX=.50
CONTRAST=.15
DEV=(2551,2557)
HOLD=(2579,2591,2609,2617)
SHAPES={"input":W,"router":W,"gates":Z,"afferents":Z*W,"mesh":N,"source":N,
        "spikes":Z*N,"pre_refr":Z*N,"pre_energy":Z*N,"pre_soma":Z*N,
        "zone_atp":Z,"zone_ado":Z}
KEYS=tuple((axis,sign) for axis in range(D) for sign in (-1,1))
MIX=np.array([.25,-.25,.25,-.25])*BUDGET*.80


def need(ok,msg):
    if not ok: raise ValueError(msg)


def pin(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def ispin(s):return type(s) is str and len(s)==64 and all(c in "0123456789abcdef" for c in s)


def arr(v,shape):
    a=np.asarray(v,dtype="<f8")
    need(a.shape==shape and np.isfinite(a).all() and np.max(np.abs(a))<=1e9,"finite shaped observation")
    return np.frombuffer(np.ascontiguousarray(a).tobytes(),dtype="<f8").reshape(shape)


def rms(a):return float(np.sqrt(np.mean(np.asarray(a)**2)))


def fp(a):
    a=arr(a,np.asarray(a).shape)
    return hashlib.sha256(str(a.shape).encode()+b"\0"+a.tobytes()).hexdigest()


def schedule(phase,u):
    u=arr(u,(D,));need(phase in PHASES and np.sum(np.abs(u))<=BUDGET+1e-10,"bounded action")
    x=np.zeros((T,W));x[phase-1,:D]=u
    return x


def axis_action(phase,i,sign):
    need(type(i) is int and 0<=i<D and sign in (-1,1),"signed axis")
    u=np.zeros(D);u[i]=BUDGET*sign;return schedule(phase,u)


@dataclass(frozen=True)
class Source:
    source_id:str
    revision:int
    raw:str
    tokens:tuple
    role_ids:tuple
    text_sha:str
    q:np.ndarray
    role_vectors:np.ndarray
    verb_vector:np.ndarray

    def __post_init__(self):
        # This is explicit fixture annotation, never autonomous language
        # parsing, and must bind to actual observed codec input.
        words=self.raw.split()
        need(type(self.source_id) is str and bool(self.source_id) and self.revision==0 and
             len(words)==4 and words[0].startswith("scene") and words[2] in ("gives","shows") and
             words[1] in ("alpha","beta","gamma","delta") and words[3] in ("alpha","beta","gamma","delta") and words[1]!=words[3],
             "supported explicit source")
        need(self.text_sha==hashlib.sha256(self.raw.encode()).hexdigest() and
             type(self.tokens) is tuple and len(self.tokens)==4 and
             all(type(t) is int and 0<=t<31 for t in self.tokens) and
             self.role_ids==(self.tokens[1],self.tokens[3]) and self.role_ids[0]!=self.role_ids[1],
             "exact source/role token binding")
        expected={"alpha":1,"beta":2,"gamma":3,"delta":4,"gives":8,"shows":9}
        need(words[0] in [f"scene{i}" for i in range(8)] and
             self.tokens==(20+int(words[0][5:]),expected[words[1]],expected[words[2]],expected[words[3]]),
             "exact stand-in codec round trip")
        for k,shape in (("q",(W,)),("role_vectors",(2,W)),("verb_vector",(W,))):
            a=arr(getattr(self,k),shape)
            need(np.linalg.norm(a)>EPS,"nonzero native source vector")
            object.__setattr__(self,k,a)

    def record(self):
        return {"source_id":self.source_id,"revision":self.revision,"raw":self.raw,
                "tokens":list(self.tokens),"role_ids":list(self.role_ids),"text_sha":self.text_sha,
                "q":self.q.tolist(),"role_vectors":self.role_vectors.tolist(),"verb_vector":self.verb_vector.tolist()}

    @property
    def witness(self):
        # Exact source ID/revision/raw/codec, stable across independent owners.
        return pin({k:v for k,v in self.record().items() if k not in ("q","role_vectors","verb_vector")})

    @staticmethod
    def decode(r):
        return Source(r["source_id"],r["revision"],r["raw"],tuple(r["tokens"]),tuple(r["role_ids"]),
                      r["text_sha"],r["q"],r["role_vectors"],r["verb_vector"])

    def reference(self,role,phase):
        # Actual source-derived, off-grid bounded reference input. The inverse
        # planner receives the observed output only, not this vector or phase.
        i=ROLES.index(role);v=self.role_vectors[i,:D];w=self.verb_vector[:D]
        need(np.linalg.norm(v)>EPS and np.linalg.norm(w)>EPS,"nonzero projected source")
        v=v/np.linalg.norm(v);w=w/np.linalg.norm(w)
        z=.80*v+.20*w;need(np.linalg.norm(z)>EPS,"role reference vector")
        return schedule(phase,z/np.sum(np.abs(z))*(.84*BUDGET))


@dataclass(frozen=True,eq=False)
class Trace:
    owner:int
    root:str
    anchor:str
    witness:str
    restored:str
    end:str
    ticks:tuple
    action:np.ndarray
    layers:tuple

    def __post_init__(self):
        need(type(self.owner) is int and all(ispin(x) for x in (self.root,self.anchor,self.witness,self.restored,self.end))
             and self.restored==self.anchor,"exact owner restore")
        need(type(self.ticks) is tuple and len(self.ticks)==T and all(type(t) is int for t in self.ticks)
             and self.ticks==tuple(range(self.ticks[0],self.ticks[0]+T)),"clock receipt")
        a=arr(self.action,(T,W))
        need(np.all(a[:,D:]==0) and np.all(a[3:]==0) and np.sum(np.abs(a))<=BUDGET+1e-10
             and np.count_nonzero(np.any(a!=0,axis=1))<=1,"one bounded pulse")
        need(tuple(k for k,_ in self.layers)==tuple(SHAPES),"complete layer receipt")
        ll=tuple((k,arr(v,(T,SHAPES[k]))) for k,v in self.layers);b=dict(ll)
        need(np.all(np.isin(b["source"],[-2,-1,0,1,2])) and np.all(np.isin(b["spikes"],[0,1])),
             "native categorical evidence")
        need(np.min(b["input"])>=0 and np.max(b["input"])<=1.000001 and np.min(b["pre_refr"])>=0,
             "input/physiology bounds")
        object.__setattr__(self,"action",a);object.__setattr__(self,"layers",ll)

    def layer(self,k):return dict(self.layers)[k]

    @property
    def phase(self):
        idx=np.flatnonzero(np.any(self.action!=0,axis=1))
        return int(idx[0]+1) if len(idx) else None

    @property
    def cost(self):return float(np.sum(self.action**2))

    def grounded(self):
        s=self.layer("source");m=self.layer("mesh")
        # Ground the output in *same-tick native final source*. Recurrent-only
        # and silent categories are excluded; no source is inferred from q.
        return (m[:,None,:]*(s[:,None,:]==np.arange(Z)[None,:,None])).reshape(T,Z*N)

    def record(self):
        return {"owner":self.owner,"root":self.root,"anchor":self.anchor,"witness":self.witness,
                "restored":self.restored,"end":self.end,"ticks":list(self.ticks),"action":self.action.tolist(),
                "layers":{k:v.tolist() for k,v in self.layers},"grounded_pin":fp(self.grounded())}

    @staticmethod
    def decode(r):
        t=Trace(r["owner"],r["root"],r["anchor"],r["witness"],r["restored"],r["end"],tuple(r["ticks"]),
                r["action"],tuple((k,r["layers"][k]) for k in SHAPES))
        need(fp(t.grounded())==r["grounded_pin"] and set(r["layers"])==set(SHAPES),"grounded receipt pin")
        return t


def match(z,t,a):
    need((z.owner,z.root,z.anchor,z.witness,z.ticks)==(t.owner,t.root,t.anchor,t.witness,t.ticks),
         "same physical owner/source/clock")
    need(z.phase is None and np.array_equal(t.action,a),"program receipt")
    need(np.allclose(t.layer("input"),z.layer("input")+a,atol=6e-8,rtol=0),"actual sensory input")
    n=t.phase-1 if t.phase else T
    need(all(np.array_equal(z.layer(k)[:n],t.layer(k)[:n]) for k in SHAPES),"same unactuated prefix")
    # Include the observed pre-step physiology at the exact action tick.
    for k in ("pre_refr","pre_energy","pre_soma"):
        need(np.array_equal(z.layer(k)[:n+1],t.layer(k)[:n+1]),"pre-step state binding")
    if t.phase is None:
        need(z.end==t.end,"zero-action exact end receipt")


def effect(z,t):
    return (t.grounded()[:GOAL_T]-z.grounded()[:GOAL_T]).ravel()


def full_effect(z,t):
    return rms(t.layer("mesh")[:GOAL_T]-z.layer("mesh")[:GOAL_T])


def sv_rank(a):
    s=np.linalg.svd(np.asarray(a)/np.sqrt(a.shape[0]),compute_uv=False)
    threshold=max(EPS,.01*float(s[0])) if len(s) else EPS
    return int(np.count_nonzero(s>threshold)),s.tolist(),threshold


def project_residual(matrix,target):
    # Local measured-span diagnostic only; not a global impossibility proof.
    U,s,_=np.linalg.svd(matrix,full_matrices=False)
    cutoff=max(EPS*np.sqrt(matrix.shape[0]),.01*float(s[0])) if len(s) else EPS
    b=U[:,s>cutoff];n=np.linalg.norm(target)
    return float(np.linalg.norm(target-b@(b.T@target))/n) if n>EPS*np.sqrt(len(target)) else None


def predict(columns,u):
    u=arr(u,(D,));need(np.sum(np.abs(u))<=BUDGET+1e-10,"predictor input budget")
    return sum((abs(u[i])/BUDGET)*columns[:,2*i+int(u[i]>=0)] for i in range(D))


def fit_inverse(columns,target):
    """Bounded piecewise-linear inverse; enumerate sign orthants / active sets.

    Each orthant uses one signed ray per input axis, never simultaneous +/-.
    Nonnegative coefficients sum <=1. Enumerate unconstrained and sum=1
    faces; choose minimum physical residual. This is a finite model estimate.
    """
    C=np.asarray(columns,dtype=float);g=np.asarray(target,dtype=float)
    need(C.ndim==2 and C.shape==(g.size,2*D) and np.isfinite(C).all() and np.isfinite(g).all(),"inverse shape")
    scale=max(float(np.linalg.norm(C)),float(np.linalg.norm(g)),1e-12)
    C=C/scale;g=g/scale
    best=(round(float(g@g),12),0.,tuple([0.]*D))
    for signs in itertools.product((-1,1),repeat=D):
        B=C[:,[2*i+int(s==1) for i,s in enumerate(signs)]]
        G=B.T@B;h=B.T@g
        for indices in itertools.chain.from_iterable(itertools.combinations(range(D),k) for k in range(1,D+1)):
            ix=list(indices);A=G[np.ix_(ix,ix)];rhs=h[ix]
            v=np.linalg.lstsq(A,rhs,rcond=1e-12)[0]
            m=len(ix);K=np.block([[A,np.ones((m,1))],[np.ones((1,m)),np.zeros((1,1))]])
            v1=np.linalg.lstsq(K,np.r_[rhs,1.],rcond=1e-12)[0][:-1]
            for p in (v,v1):
                if np.min(p)<-1e-8 or np.sum(p)>1+1e-8:continue
                p=np.maximum(p,0);p=p/max(1.,float(np.sum(p)))
                u=np.zeros(D);u[ix]=p*np.asarray(signs)[ix]*BUDGET
                w=np.zeros(D);w[ix]=p
                e=float(np.sum((B@w-g)**2))
                cand=(round(e,12),round(float(np.sum(u*u)),12),tuple(float(x) for x in np.round(u,12)))
                if cand<best:best=cand
    u=np.array(best[2]);need(np.sum(np.abs(u))<=BUDGET+1e-10,"solver domain")
    return u


def atlas(z,probes,validation):
    charts={}
    for phase in PHASES:
        C=np.stack([effect(z,probes[(phase,i,s)]) for i,s in KEYS],axis=1)
        rank,sv,threshold=sv_rank((C[:,1::2]-C[:,::2])/(2*BUDGET))
        dr,ds,dt=sv_rank(C)
        v=effect(z,validation[phase]);pred=predict(C,MIX)
        rel=rms(pred-v)/rms(v) if rms(v)>EPS else None
        charts[phase]={"C":C,"rank":rank,"singular":sv,"rank_eps":threshold,"dictionary_rank":dr,
             "dictionary_singular":ds,"dictionary_eps":dt,"validation_effect":rms(v),"validation_relative":rel,
             "validated":bool(dr>0 and rel is not None and rel<=VALID_MAX),
             "pre_state":pin({k:z.layer(k)[phase-1].tolist() for k in ("pre_refr","pre_energy","pre_soma")})}
    return charts


def plan(charts,target,mode):
    target=np.asarray(target)
    n=rms(target)
    if n<=EPS:return {"phase":None,"u":[0.]*D,"pred_relative":None,"span_residual":None,"permit":False,"reason":"null_grounded_reference"}
    def row(phase,C,valid):
        u=fit_inverse(C,target);pred=predict(C,u);rel=rms(pred-target)/n
        return {"phase":int(phase),"u":u.tolist(),"pred_relative":float(rel),"span_residual":project_residual(C,target),
                "permit":bool(valid and rel<=PRED_MAX and np.linalg.norm(u)>EPS),
                "reason":"qualified_projection" if valid and rel<=PRED_MAX and np.linalg.norm(u)>EPS else "unresolved_measured_fiber"}
    if mode=="local":
        rr=[row(p,c["C"],c["validated"]) for p,c in charts.items()]
        return min(rr,key=lambda v:(not v["permit"],v["pred_relative"],sum(x*x for x in v["u"]),v["phase"]))
    if mode=="pooled":
        C=np.mean([c["C"] for c in charts.values()],axis=0)
        # Shared unconditional dictionary and target-blind most responsive phase.
        p=max(PHASES,key=lambda i:(rms(charts[i]["C"]),-i))
        return row(p,C,False)
    need(mode=="fixed3","mode")
    return row(3,charts[3]["C"],charts[3]["validated"])


def action_for(p):
    return schedule(p["phase"],p["u"]) if p["phase"] is not None else np.zeros((T,W))


def swap_action(a,b):
    # Opposite role direction at the OWN phase and identical squared L2 dose.
    # No uncontrolled rescale above L1 bound; if unavailable, abstain.
    u=np.asarray(a["u"]);v=np.asarray(b["u"])
    if a["phase"] is None or np.linalg.norm(u)<=EPS or np.linalg.norm(v)<=EPS:return None
    d=v*np.linalg.norm(u)/np.linalg.norm(v)
    if np.sum(np.abs(d))>BUDGET+1e-10:return None
    return schedule(a["phase"],d)


def metrics(z,t,target):
    e=effect(z,t);n=rms(target)
    return {"grounded_effect":rms(e),"full_mesh_effect":full_effect(z,t),
            "relative":rms(e-target)/n if n>EPS else None,"cost":t.cost,
            "protected":rms(t.layer("mesh")[GOAL_T:]-z.layer("mesh")[GOAL_T:]),
            "atp_deficit":float(np.maximum(0,z.layer("zone_atp")-t.layer("zone_atp")).mean()),
            "ado_change":rms(t.layer("zone_ado")-z.layer("zone_ado")),
            "spike_changes":int(np.count_nonzero(t.layer("spikes")!=z.layer("spikes"))),
            "source_changes":int(np.count_nonzero(t.layer("source")!=z.layer("source")))}


def role_gate(p,own,wrong,reference_effect,repeat_equal):
    # Strict source-indexed role gate, including same-dose, same-phase swap.
    if wrong is None or own["relative"] is None or wrong["relative"] is None:return False
    return bool(p["permit"] and reference_effect>EPS and repeat_equal and
                own["grounded_effect"]>EPS and own["relative"]<=REAL_MAX and
                wrong["relative"]-own["relative"]>=CONTRAST and
                abs(own["cost"]-wrong["cost"])<=1e-10 and
                own["protected"]<=.10 and own["atp_deficit"]<=.05)


class ShadowLedger:
    """Immutable evidence-qualified *research sidecar*, never a native write."""
    def __init__(self):
        self.rows={};self.revoked=set()
    def digest(self):return pin({"rows":self.rows,"revoked":sorted(self.revoked)})
    def lookup(self,witness):
        return None if witness in self.revoked or witness not in self.rows else json.loads(json.dumps(self.rows[witness]))
    def revoke(self,witness):
        need(ispin(witness),"source witness");self.revoked.add(witness)
    def admit(self,source,records,fault=False):
        w=source.witness
        need(w not in self.revoked,"revoked source")
        need(type(records) is list and all(r["witness"]==w and r["receipt"]==pin({k:v for k,v in r.items() if k!="receipt"}) for r in records),"source evidence binding")
        # Require both role decisions from at least two independent held owners.
        good=[r for r in records if r["seed"] in HOLD and r["pair_gate"] is True]
        owners={r["root"] for r in good};seeds={r["seed"] for r in good}
        if len(owners)<2 or len(seeds)<2:return False
        need(len(owners)==len(seeds)==len(good) and all(ispin(r["root"]) and ispin(r["receipt"]) for r in good),"independent held evidence")
        candidate={"source":w,"roles":list(ROLES),"owners":sorted(owners),"seeds":sorted(seeds),
                   "evidence":sorted(r["receipt"] for r in good),"runtime_authority":False}
        next_rows=dict(self.rows);need(w not in next_rows,"immutable source row");next_rows[w]=candidate
        if fault:raise RuntimeError("before shadow commit")
        self.rows=next_rows
        return True
