"""AGN-10: adaptive comparator tubes and composable spherical receptors.

The live operator reads antecedent physiology only; the stochastic event,
token targets, and FIT teacher never enter deployment. Risk tubes protect
the CONDITIONAL mean comparator (not an absolute guarantee of future noise).
"""
from dataclasses import dataclass
import hashlib,json
import numpy as np
from receptor import Receiver,orthogonal_chart,role_feature
from geometry import ROLE,ANGLE_LADDER
from sealed_fiber import Fiber
from consolidation import Witness

TURNS=(.45,.30,.15,.075)
K_SIGMA=2.
FLOOR=.025
EPS=1e-10
CAPACITY=3
VERSION="agn10-local-manifold-v1"

@dataclass(frozen=True)
class Atom:
    receiver:Receiver
    risk:np.ndarray
    def __post_init__(self):
        a=np.array(self.risk,bool,copy=True)
        if a.shape!=(self.receiver.n,) or self.receiver.rank>1 or self.receiver.norm>.4+1e-10:raise ValueError("rank-one local atom")
        a.flags.writeable=False;object.__setattr__(self,"risk",a)
    @property
    def n(self):return self.receiver.n
    @property
    def nbytes(self):return self.receiver.nbytes+self.risk.nbytes
    def state(self):return dict(map=self.receiver.state(),risk=self.risk.astype(int).tolist())
    @classmethod
    def from_state(cls,s):
        if set(s)!={"map","risk"} or any(type(x) is not int or x not in (0,1) for x in s["risk"]):
            raise ValueError("atom schema")
        return cls(Receiver.from_state(s["map"]),s["risk"])

@dataclass(frozen=True)
class Stable:
    n:int
    atoms:tuple=()
    witness:Witness|None=None
    def __post_init__(self):
        if type(self.n) is not int or self.n<2 or type(self.atoms) is not tuple or len(self.atoms)>CAPACITY or any(not isinstance(a,Atom) or a.n!=self.n for a in self.atoms):
            raise ValueError("bounded local memory")
        if self.witness is None:object.__setattr__(self,"witness",Witness.empty())
        elif not isinstance(self.witness,Witness):raise ValueError("memory witness")
    @property
    def rank(self):return sum(a.receiver.rank for a in self.atoms)
    @property
    def nbytes(self):return sum(a.nbytes for a in self.atoms)+self.witness.nbytes
    @property
    def risk(self):
        r=np.zeros(self.n,bool)
        for a in self.atoms:r|=a.risk
        return r
    def append(self,a,witness):
        q=self.witness.basis
        if not isinstance(witness,Witness) or np.linalg.norm(q-witness.basis@(witness.basis.T@q))>1e-9 or np.linalg.norm((a.receiver.left@a.receiver.right.T)@q)>1e-10:
            raise ValueError("prior feature action is not sealed")
        return Stable(self.n,self.atoms+(a,),witness)
    def state(self):return dict(version=VERSION,n=self.n,atoms=[a.state() for a in self.atoms],witness=self.witness.basis.tolist())
    @classmethod
    def from_state(cls,s):
        if set(s)!={"version","n","atoms","witness"} or s["version"]!=VERSION or not isinstance(s["atoms"],list):
            raise ValueError("manifold state schema")
        return cls(s["n"],tuple(Atom.from_state(a) for a in s["atoms"]),Witness(s["witness"]))
    def digest(self):return hashlib.sha256(json.dumps(self.state(),sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

@dataclass(frozen=True)
class Candidate:
    stable:Stable
    atom:Atom
    mode:str
    def __post_init__(self):
        if self.atom.n!=self.stable.n or self.mode not in ("learned","shuffled","static","hard","unlocked"):
            raise ValueError("comparison atom")
    @property
    def n(self):return self.stable.n
    @property
    def rank(self):return self.stable.rank+self.atom.receiver.rank

@dataclass(frozen=True)
class Point:
    u:np.ndarray
    c:np.ndarray
    direction:np.ndarray
    center:np.ndarray # mean(g)+rho*cos(theta)*u
    scale:float      # rho*sin(theta)
    feature:np.ndarray
    weights:np.ndarray
    static:np.ndarray
    opened:np.ndarray
    cert:np.ndarray
    sd:np.ndarray
    metabolic:float
    expected:object # deterministic conditional mean, no event draw
    def physical(self,d):
        return (self.center+self.scale*d).astype(np.float32)
    def with_direction(self,d):
        return Point(self.u,self.c,d,self.center,self.scale,self.feature,self.weights,
                     self.static,self.opened,self.cert,self.sd,self.metabolic,self.expected)

class Tube:
    """One local feasible manifold at a fixed native angle.

    On context-sensitive coordinates: freeze low-confidence margins, or
    spend at most half the reserve above k*conditional_sd+floor.
    All candidates are checked jointly on actual FP32 conductance vectors.
    """
    def __init__(self,p,risk,mode="learned"):
        self.p=p;self.risk=np.asarray(risk,bool)
        if self.risk.shape!=p.direction.shape:raise ValueError("risk mask")
        self.base=p.physical(p.direction)
        self.mean=np.asarray(p.expected(self.base),float)
        self.reserve=np.abs(self.mean)-K_SIGMA*p.sd-FLOOR
        if not np.isfinite(self.mean).all() or not np.isfinite(p.sd).all():raise ValueError("finite conditional physiology")
        # No movement on closed or uncertified cells.
        free=p.opened&p.cert
        if mode=="hard":free&=~self.risk
        elif mode!="unlocked":free&=~(self.risk&(self.reserve<=0))
        self.fiber=Fiber(p.direction,p.u,p.c,free)
        self.guarded=self.risk&free if mode!="unlocked" else np.zeros_like(free)
        self.minimum=np.abs(self.mean)-.5*np.maximum(self.reserve,0)
        self.released=int(self.guarded.sum())
        self.mode=mode

    def steer(self,raw):
        return self.fiber.steer(np.asarray(raw,float)*self.p.weights)

    def max_chord(self,turn,activation=1.):
        return 2*self.fiber.radius*np.sin(turn*min(1.,self.p.metabolic/.5)*activation/2)

    def check(self,w,chord):
        b=self.fiber
        if not b.active or w is None or chord<=EPS or chord>self.max_chord(TURNS[0])+1e-12:return None
        d=b.rotate(w,chord);g=self.p.physical(d)
        if np.any((g<0)|(g>8)):return None
        if not np.array_equal(g[~b.free],self.base[~b.free]):raise RuntimeError("locked coordinate moved")
        if abs(np.linalg.norm(d)-1)>1e-8 or abs(self.p.u@(d-self.p.direction))>1e-8 or abs(self.p.c@(d-self.p.direction))>1e-8 or abs((d-self.p.direction).sum())>1e-8:
            raise RuntimeError("manifold invariant")
        if self.guarded.any():
            m=np.asarray(self.p.expected(g),float)
            if not np.isfinite(m).all():raise RuntimeError("conditional comparator")
            # Tolerance is far below the .025 margin floor; no sign waiver.
            if np.any((np.sign(self.mean)*m+2e-6<self.minimum)&self.guarded):return None
        return d

    def choose(self,raw,activation=1.):
        w=self.steer(raw)
        if self.p.scale<=EPS or self.p.metabolic<.05 or w is None or activation<=EPS:return self.p.direction,0.
        for t in TURNS:
            chord=self.max_chord(t,activation);d=self.check(w,chord)
            if d is not None:return d,chord
        return self.p.direction,0.

def response_activation(atom,f):
    # A tiny off-manifold response receives a tiny rather than unit dose.
    # The .15 response scale is fixed prior to all physical experiments.
    return min(1.,float(np.linalg.norm(atom.receiver.respond(f)))/.15)

def apply_atom(p,atom,risk,mode="learned"):
    if atom.receiver.rank==0:return p,dict(chord=0.,released=0,free=0)
    tube=Tube(p,risk,mode)
    raw=p.static if mode=="static" else atom.receiver.respond(p.feature)
    d,chord=tube.choose(raw,response_activation(atom,p.feature))
    return p.with_direction(d),dict(chord=chord,released=tube.released,free=int(tube.fiber.free.sum()))

def apply_stable(p,state):
    risk=np.zeros(state.n,bool);stats=[]
    for a in state.atoms:
        risk|=a.risk
        p,s=apply_atom(p,a,risk);stats.append(s)
    return p,stats

def match_cohort(p,base,maps):
    """Match learned/static/shuffled/unlocked on the same correction chord.
    Hard-lock control uses that chord if possible, otherwise abstains (and
    explicitly reports the unmatched denominator). No clipping or renorm.
    """
    keys=("learned","static","shuffled","unlocked")
    if set(maps)!=set(keys)|{"hard","base"}:raise ValueError("cohort schema")
    risk=base.risk|maps["learned"].atom.risk
    if any(v.stable is not base or v.mode!=k or not np.array_equal(v.atom.risk,maps["learned"].atom.risk) for k,v in maps.items() if k!="base"):
        raise ValueError("common immutable baseline")
    ds={k:p.direction for k in maps};stats=dict(chord=0.,released=0,free=0,hard_matched=False,hard_free=0)
    if maps["learned"].atom.receiver.rank==0 or p.metabolic<.05:return ds,stats
    activation=response_activation(maps["learned"].atom,p.feature)
    if activation<=EPS:return ds,stats
    # Three guarded arms share exactly the same geometry and tube.
    guard=Tube(p,risk);hard=Tube(p,risk,"hard");unlocked=Tube(p,risk,"unlocked")
    tubes=dict(learned=guard,static=guard,shuffled=guard,unlocked=unlocked)
    w={k:tubes[k].steer(p.static if k=="static" else maps[k].atom.receiver.respond(p.feature)) for k in keys}
    stats.update(released=guard.released,free=int(guard.fiber.free.sum()),hard_free=int(hard.fiber.free.sum()))
    if any(w[k] is None or not tubes[k].fiber.active for k in keys):return ds,stats
    for t in TURNS:
        chord=min(tubes[k].max_chord(t,activation) for k in keys)
        ys={k:tubes[k].check(w[k],chord) for k in keys}
        if any(v is None for v in ys.values()):continue
        ds.update(ys)
        h=hard.check(hard.steer(maps["hard"].atom.receiver.respond(p.feature)),chord)
        if h is not None:ds["hard"]=h
        stats.update(chord=float(chord),hard_matched=h is not None)
        break
    return ds,stats

def pack(g,alpha,branch,ff,contacts,weights,maps,opened,cert,sd,metabolic,expected):
    g=np.asarray(g,float);n=len(g)
    alpha,branch,ff,contacts,weights,sd=(np.asarray(x,float) for x in (alpha,branch,ff,contacts,weights,sd))
    if (g.shape!=(n,) or alpha.shape!=(n,7) or branch.shape!=(7,) or ff.shape!=(n,64)
        or contacts.shape!=(7,64) or weights.shape!=(n,) or np.shape(opened)!=(n,) or np.shape(cert)!=(n,) or sd.shape!=(n,)
        or not all(np.isfinite(x).all() for x in (g,alpha,branch,ff,contacts,weights,sd))
        or np.any((g<0)|(g>8)) or np.any((weights<0)|(weights>1)) or np.any(sd<0) or not 0<=metabolic<=1):
        raise ValueError("native manifold ABI")
    u,rho,d,Q=orthogonal_chart(g,alpha,branch,ff,contacts,weights)
    f=role_feature(branch,contacts);diag=dict(feature=f,basis=Q,radius=float(rho),angle=0.,residual_norm={},point=None,
        stats=dict(chord=0.,released=0,free=0,hard_matched=False,hard_free=0))
    base={k:g.astype(np.float32) for k in maps}
    if any(x.n!=n for x in maps.values()):raise ValueError("map shape")
    if Q.shape[1]!=3 or rho<EPS:return base,0.,{},diag
    # Choose the native angle once from the unadapted dual chart. A comparison,
    # candidate or promoted block cannot change a previous atom's dose.
    for angle in ANGLE_LADDER:
        center=g.mean()+rho*np.cos(angle)*u;scale=float(rho*np.sin(angle))
        b=center+scale*d
        if np.any((b<0)|(b>8)):continue
        p=Point(u,Q[:,2],d,center,scale,f,np.asarray(weights,float),
            np.asarray(alpha,float)[:,list(ROLE)]@np.asarray(branch,float)[list(ROLE)],
            np.asarray(opened,bool),np.asarray(cert,bool),np.asarray(sd,float),float(metabolic),expected)
        if isinstance(maps["base"],Stable) and all(isinstance(m,Stable) for m in maps.values()):
            pts={k:apply_stable(p,m)[0] for k,m in maps.items()}
            dirs={k:v.direction for k,v in pts.items()};diag["point"]=pts["base"]
        else:
            stable,stat=apply_stable(p,maps["base"])
            dirs,s=match_cohort(stable,maps["base"],maps);diag.update(point=stable,stats=s)
        ys={k:p.physical(v) for k,v in dirs.items()}
        for y in ys.values():
            v=y.astype(float)
            if np.any((v<0)|(v>8)) or not np.isclose(v.sum(),g.sum(),rtol=2e-7,atol=2e-6) or not np.isclose(v@v,g@g,rtol=2e-7,atol=2e-6):
                raise RuntimeError("native conductance invariant")
        if diag["stats"]["chord"]>0:
            norms=[np.linalg.norm(ys[k].astype(float)-ys["base"]) for k in ("learned","static","shuffled","unlocked")]
            if max(norms)-min(norms)>3e-6:raise RuntimeError("unmatched adaptive dose")
            if diag["stats"]["hard_matched"] and abs(np.linalg.norm(ys["hard"].astype(float)-ys["base"])-norms[0])>3e-6:
                raise RuntimeError("unmatched hard dose")
        diag.update(angle=angle,residual_norm={k:float(np.linalg.norm(v-d)) for k,v in dirs.items()})
        return ys,angle,{k:float(np.linalg.norm(y.astype(float)-g)) for k,y in ys.items()},diag
    return base,0.,{},diag
