"""State-conditioned causal covectors, constrained Jacobian transport.

Stored rank-one receivers live in standardized comparator-margin space,
not conductance space. Deployment receives only antecedent state. The
diagonal metric/KKT system acts in the current physical tangent fiber.
"""
from dataclasses import dataclass
import hashlib,json
import numpy as np
from receptor import Receiver,orthogonal_chart,role_feature
from geometry import ROLE,ANGLE_LADDER
from consolidation import Witness
from agn10_manifold import Point,Tube,TURNS,EPS,CAPACITY

VERSION="agn10b-covector-state-v1"
RIDGE_FRACTION=.10
ROLE_CONFIDENCE=.05
ARMS=("base","learned","pullback","frozen","shuffled","static","legacy")
MATCHED=ARMS[1:-1]

@dataclass(frozen=True)
class Covector:
    receiver:Receiver
    risk:np.ndarray
    role:np.ndarray
    def __post_init__(self):
        if self.receiver.rank>1 or self.receiver.norm>.4+1e-10:raise ValueError("rank-one margin atom")
        for key in ("risk","role"):
            a=np.array(getattr(self,key),bool,copy=True)
            if a.shape!=(self.receiver.n,):raise ValueError("witness shape")
            a.flags.writeable=False;object.__setattr__(self,key,a)
    @property
    def n(self):return self.receiver.n
    @property
    def nbytes(self):return self.receiver.nbytes+self.risk.nbytes+self.role.nbytes
    def state(self):return dict(map=self.receiver.state(),risk=self.risk.astype(int).tolist(),role=self.role.astype(int).tolist())
    @classmethod
    def from_state(cls,s):
        if set(s)!={"map","risk","role"} or any(type(v) is not int or v not in (0,1) for k in ("risk","role") for v in s[k]):raise ValueError("covector schema")
        return cls(Receiver.from_state(s["map"]),s["risk"],s["role"])

@dataclass(frozen=True)
class Stable:
    n:int
    atoms:tuple=()
    witness:Witness|None=None
    def __post_init__(self):
        if type(self.n) is not int or self.n<2 or type(self.atoms) is not tuple or len(self.atoms)>CAPACITY or any(not isinstance(a,Covector) or a.n!=self.n for a in self.atoms):raise ValueError("bounded covector memory")
        if self.witness is None:object.__setattr__(self,"witness",Witness.empty())
        elif not isinstance(self.witness,Witness):raise ValueError("witness")
    @property
    def rank(self):return sum(a.receiver.rank for a in self.atoms)
    @property
    def nbytes(self):return sum(a.nbytes for a in self.atoms)+self.witness.nbytes
    @property
    def risk(self):
        r=np.zeros(self.n,bool)
        for a in self.atoms:r|=a.risk
        return r
    @property
    def role(self):
        r=np.zeros(self.n,bool)
        for a in self.atoms:r|=a.role
        return r
    def append(self,a,witness):
        q=self.witness.basis
        if not isinstance(witness,Witness) or np.linalg.norm(q-witness.basis@(witness.basis.T@q))>1e-9 or np.linalg.norm((a.receiver.left@a.receiver.right.T)@q)>1e-10:raise ValueError("prior feature action is not sealed")
        return Stable(self.n,self.atoms+(a,),witness)
    def state(self):return dict(version=VERSION,n=self.n,atoms=[a.state() for a in self.atoms],witness=self.witness.basis.tolist())
    @classmethod
    def from_state(cls,s):
        if set(s)!={"version","n","atoms","witness"} or s["version"]!=VERSION or not isinstance(s["atoms"],list):raise ValueError("state schema")
        return cls(s["n"],tuple(Covector.from_state(x) for x in s["atoms"]),Witness(s["witness"]))
    def digest(self):return hashlib.sha256(json.dumps(self.state(),sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

@dataclass(frozen=True)
class Candidate:
    stable:Stable
    atom:Covector
    mode:str
    def __post_init__(self):
        if self.atom.n!=self.stable.n or self.mode not in ARMS[1:]:raise ValueError("candidate")
    @property
    def n(self):return self.stable.n
    @property
    def rank(self):return self.stable.rank+self.atom.receiver.rank

@dataclass(frozen=True)
class JacobianPoint(Point):
    derivative:object
    def with_direction(self,d):
        return JacobianPoint(self.u,self.c,d,self.center,self.scale,self.feature,self.weights,
            self.static,self.opened,self.cert,self.sd,self.metabolic,self.expected,self.derivative)
    @property
    def width(self):return np.sqrt(self.sd**2+.025**2)
    def jacobian(self):
        j=np.asarray(self.derivative(self.physical(self.direction)),float)*self.scale/self.width
        if j.shape!=self.direction.shape or not np.isfinite(j).all():raise ValueError("conditional Jacobian")
        # A non-monotone, closed, or zero-derivative coordinate does not
        # earn direct margin credit; compensation can still be geometric.
        return np.where(self.opened&self.cert&(j>1e-10),j,0.)

def activation(q):return min(1.,float(np.linalg.norm(q))/.15)

def guard_for(p,q,risk,role):
    """Preserve old context and currently aligned role margins.

    A role-witness cell can be a new crossing target only when the stored
    covector has directional evidence opposing its conditional mean.
    Context risk always dominates, including uncertainty/closed locks.
    """
    mean=np.asarray(p.expected(p.physical(p.direction)),float)
    confident=abs(q)>ROLE_CONFIDENCE*max(float(np.max(abs(q),initial=0.)),EPS)
    role_guard=role&(~confident|(q*mean>=0))
    return Tube(p,risk|role_guard),int(np.count_nonzero(role_guard&~risk))

def metric_step(fiber,j,q):
    """Solve constrained ridge quadratic in V intersect v-perpendicular.

    max q^T J x - 1/2 x^T (lambda I + J^T J) x,
    subject to A^T x=0 on the actual free support. A has <=4 columns.
    Returns unnormalized physical tangent and KKT diagnostics.
    """
    n=len(fiber.d);j=np.asarray(j,float);q=np.asarray(q,float)
    if j.shape!=(n,) or q.shape!=(n,) or not np.isfinite(np.r_[j,q]).all():raise ValueError("metric ABI")
    x=np.zeros(n);info=dict(ridge=0.,constraint_error=0.,stationarity_error=0.,objective=0.)
    if not fiber.active:return x,info
    ids=fiber.ids;y=j[ids];a=np.column_stack([fiber.U,fiber.axis[ids]])
    active=y[y>EPS]
    if not len(active):return x,info
    ridge=max(1e-6,RIDGE_FRACTION*float(np.median(active**2)))
    h=y*y+ridge;inv=1./h;b=y*q[ids]
    gram=a.T@(inv[:,None]*a)
    lm=np.linalg.solve(gram,a.T@(inv*b))
    z=inv*(b-a@lm)
    x[ids]=z
    ce=float(np.linalg.norm(a.T@z));se=float(np.linalg.norm(h*z+a@lm-b))
    if ce>1e-8*max(1.,np.linalg.norm(z)) or se>1e-8*max(1.,np.linalg.norm(b)):raise RuntimeError("constrained Jacobian stationarity")
    info.update(ridge=ridge,constraint_error=ce,stationarity_error=se,objective=float(b@z-.5*(h*z)@z))
    return x,info

def steering(tube,j,q,mode,raw=None):
    f=tube.fiber;eff=np.asarray(q,float)*tube.p.weights
    if mode in ("learned","shuffled"):
        x,info=metric_step(f,j,eff)
        return f.steer(x),info
    if mode=="pullback":return f.steer(j*eff),{}
    if mode=="frozen":return f.steer(eff),{}
    if mode in ("static","legacy"):return tube.steer(raw),{}
    raise ValueError("transport control")

def utility(tube,q,d):
    y=tube.p.physical(d)
    m=np.asarray(tube.p.expected(y),float)
    return float((q*tube.p.weights)@((m-tube.mean)/tube.p.width))

def apply_atom(p,atom,risk,role):
    q=atom.receiver.respond(p.feature);act=activation(q)
    if atom.receiver.rank==0 or act<=EPS or p.metabolic<.05:return p,dict(chord=0.,utility=0.)
    tube,_=guard_for(p,q,risk,role);j=p.jacobian();w,_=steering(tube,j,q,"learned")
    if w is None or not tube.fiber.active:return p,dict(chord=0.,utility=0.)
    for t in TURNS:
        chord=tube.max_chord(t,act);d=tube.check(w,chord)
        if d is not None:
            v=utility(tube,q,d)
            if v>1e-10:return p.with_direction(d),dict(chord=chord,utility=v)
    return p,dict(chord=0.,utility=0.)

def apply_stable(p,state):
    risk=np.zeros(state.n,bool);role=risk.copy()
    for a in state.atoms:
        risk|=a.risk;role|=a.role
        p,_=apply_atom(p,a,risk,role)
    return p

def empty_stats():
    return dict(chord=0.,legacy_matched=False,free=0,role_guard=0,jacobian_nonzero=0,
        constraint_error=0.,stationarity_error=0.,expected_utility={k:0. for k in ARMS[1:]},
        reason="zero_rank")

def cohort(p,base,maps):
    if set(maps)!=set(ARMS):raise ValueError("matched arms")
    a=maps["learned"].atom;stats=empty_stats();dirs={k:p.direction for k in maps}
    if any(v.stable is not base or v.mode!=k or not np.array_equal(v.atom.risk,a.risk)
        or not np.array_equal(v.atom.role,a.role) for k,v in maps.items() if k!="base"):raise ValueError("common guards")
    if a.receiver.rank==0 or p.metabolic<.05:return dirs,stats
    q=a.receiver.respond(p.feature);act=activation(q)
    if act<=EPS:stats["reason"]="zero_response";return dirs,stats
    tube,rg=guard_for(p,q,base.risk|a.risk,base.role|a.role);j=p.jacobian()
    stats.update(free=int(tube.fiber.free.sum()),role_guard=rg,jacobian_nonzero=int(np.count_nonzero(j)),reason="support")
    if not tube.fiber.active:return dirs,stats
    ws={}
    for k in MATCHED:
        qq=maps[k].atom.receiver.respond(p.feature) if k=="shuffled" else q
        ws[k],info=steering(tube,j,qq,k,p.static)
        if k=="learned":stats.update(constraint_error=info["constraint_error"],stationarity_error=info["stationarity_error"])
    if any(w is None for w in ws.values()):return dirs,stats
    stats["reason"]="joint_bounds_or_utility"
    for t in TURNS:
        chord=tube.max_chord(t,act)
        yy={k:tube.check(w,chord) for k,w in ws.items()}
        if any(v is None for v in yy.values()):continue
        uu={k:utility(tube,q,v) for k,v in yy.items()}
        if uu["learned"]<=1e-10:continue
        dirs.update(yy);stats["expected_utility"].update(uu)
        # Exact AGN-10 original learned conductance map, if available.
        # It is an additional comparator, never silently counted as matched.
        old=maps["legacy"].atom.receiver
        legacy_tube=Tube(p,base.risk|a.risk)
        h=legacy_tube.check(legacy_tube.steer(old.respond(p.feature)),chord) if old.rank else None
        if h is not None:
            dirs["legacy"]=h;stats["expected_utility"]["legacy"]=utility(tube,q,h)
        stats.update(chord=float(chord),legacy_matched=h is not None,reason="active")
        break
    return dirs,stats

def pack(g,alpha,branch,ff,contacts,weights,maps,opened,cert,sd,metabolic,expected,derivative):
    g=np.asarray(g,float);n=len(g)
    alpha,branch,ff,contacts,weights,sd=(np.asarray(x,float) for x in (alpha,branch,ff,contacts,weights,sd))
    if (g.shape!=(n,) or alpha.shape!=(n,7) or branch.shape!=(7,) or ff.shape!=(n,64)
        or contacts.shape!=(7,64) or weights.shape!=(n,) or np.shape(opened)!=(n,) or np.shape(cert)!=(n,) or sd.shape!=(n,)
        or not all(np.isfinite(x).all() for x in (g,alpha,branch,ff,contacts,weights,sd))
        or np.any((g<0)|(g>8)) or np.any((weights<0)|(weights>1)) or np.any(sd<0) or not 0<=metabolic<=1):raise ValueError("native covector ABI")
    u,rho,d,Q=orthogonal_chart(g,alpha,branch,ff,contacts,weights)
    f=role_feature(branch,contacts);diag=dict(feature=f,basis=Q,radius=float(rho),angle=0.,residual_norm={},point=None,stats=empty_stats())
    base={k:g.astype(np.float32) for k in maps}
    if any(x.n!=n for x in maps.values()):raise ValueError("zone shape")
    if Q.shape[1]!=3 or rho<EPS:return base,0.,{},diag
    for angle in ANGLE_LADDER:
        center=g.mean()+rho*np.cos(angle)*u;scale=float(rho*np.sin(angle))
        if np.any((center+scale*d<0)|(center+scale*d>8)):continue
        p=JacobianPoint(u,Q[:,2],d,center,scale,f,weights,alpha[:,list(ROLE)]@branch[list(ROLE)],
            np.asarray(opened,bool),np.asarray(cert,bool),sd,float(metabolic),expected,derivative)
        if all(isinstance(m,Stable) for m in maps.values()):
            pts={k:apply_stable(p,m) for k,m in maps.items()};dirs={k:v.direction for k,v in pts.items()};diag["point"]=pts["base"]
        else:
            stable=apply_stable(p,maps["base"]);dirs,s=cohort(stable,maps["base"],maps);diag.update(point=stable,stats=s)
        ys={k:p.physical(v) for k,v in dirs.items()}
        for y in ys.values():
            v=y.astype(float)
            if np.any((v<0)|(v>8)) or not np.isclose(v.sum(),g.sum(),rtol=2e-7,atol=2e-6) or not np.isclose(v@v,g@g,rtol=2e-7,atol=2e-6):raise RuntimeError("native conductance invariant")
        if diag["stats"]["chord"]>0:
            norms=[np.linalg.norm(ys[k].astype(float)-ys["base"]) for k in MATCHED]
            if max(norms)-min(norms)>3e-6:raise RuntimeError("unmatched covector dose")
            if diag["stats"]["legacy_matched"] and abs(np.linalg.norm(ys["legacy"].astype(float)-ys["base"])-norms[0])>3e-6:raise RuntimeError("unmatched legacy dose")
        diag.update(angle=angle,residual_norm={k:float(np.linalg.norm(v-d)) for k,v in dirs.items()})
        return ys,angle,{k:float(np.linalg.norm(y.astype(float)-g)) for k,y in ys.items()},diag
    return base,0.,{},diag
