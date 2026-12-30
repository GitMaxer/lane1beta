"""RFC27: immutable source-role addresses, state-conditioned response transport.
Research-only finite observation operator; no production writes or event oracle.
"""
from pathlib import Path
import sys,itertools
import numpy as np
from dataclasses import dataclass
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"nonlinear_fiber_morphogenesis"))
from morphogenesis import (T,W,D,Z,BUDGET,EPS,ROLES,SHAPES,CONTRAST,REAL_MAX,PRED_MAX,VALID_MAX,
    Source,ThresholdTape,need,arr,rms,pin,ispin,fp,schedule,shared_actions,fixed_actions,
    validation_actions,node_u,event_distance,effect,metrics,tape_match,role_gate,LinearAtlas,l1)

P=2
CORNERS={"base":(0.,0.),"atp":(1.,0.),"ado":(0.,1.),"both":(1.,1.)}
INTERIOR={"mid":(.5,.5),"asym":(.75,.25)}
STATES={**CORNERS,**INTERIOR}
DEV=(2711,)
HOLD=(2713,2719,2729)
SOURCE_ID="hold7"
SCENE="scene7 gamma shows beta"
MODES=("stale","bilinear","sparse_local","transport","event_transport")
SIGMA=.36
RIDGE=.01
EVENT_SCALE=.06
EVENT_FLOOR=.15
DETECT=.001  # engineering RMS floor, not estimated biological noise
DOSE=.18**2
NOVEL=.025
CERT_RADIUS=.35
# 6 non-OFF target probes, subset of same corner coordinates.
SPARSE=("p2:half:0:-1","p2:half:1:1","p2:half:2:-1","p2:half:3:1","fixed:1","fixed:4")

@dataclass(frozen=True)
class Address:
    witness:str
    role:str
    token:int
    def __post_init__(self):
        need(ispin(self.witness) and self.role in ROLES and type(self.token) is int and 0<=self.token<31,"address")
    @property
    def digest(self):return pin({"source":self.witness,"role":self.role,"token":self.token})
    @classmethod
    def from_source(cls,source,role):return cls(source.witness,role,source.role_ids[ROLES.index(role)])

def state_weights(x):
    a,b=arr(x,(2,))
    need(0<=a<=1 and 0<=b<=1,"no chemistry extrapolation")
    return np.array([(1-a)*(1-b),a*(1-b),(1-a)*b,a*b])

def factors(s):
    need(s in STATES,"declared state");a,b=STATES[s];return 1-.15*a,.12*b

def action_rows():
    return dict(shared_actions(P)[1:]+[(f"fixed:{i}",a) for i,a in enumerate(fixed_actions(P))])

def calibration_keys(s):
    return tuple(action_rows()) if s in CORNERS else SPARSE

def kzero(X,Y):
    """Gaussian kernel conditioned on exact zero at OFF."""
    X=np.atleast_2d(X)/BUDGET;Y=np.atleast_2d(Y)/BUDGET
    d=np.sum((X[:,None]-Y[None])**2,axis=2)
    a=np.exp(-np.sum(X*X,axis=1)/(2*SIGMA**2))
    b=np.exp(-np.sum(Y*Y,axis=1)/(2*SIGMA**2))
    return np.exp(-d/(2*SIGMA**2))-a[:,None]*b[None]

def query_rows(U):
    X=np.asarray(U,dtype=float)
    need(X.ndim==2 and X.shape[1]==D and len(X)>0 and np.isfinite(X).all()
         and np.all(np.sum(np.abs(X),axis=1)<=BUDGET+1e-10),"bounded query matrix")
    return X

class Residual:
    def __init__(self,U,Y):
        self.U=query_rows(U).copy();Y=np.asarray(Y,dtype=float)
        need(Y.ndim==2 and Y.shape[0]==len(self.U) and np.isfinite(Y).all(),"residual evidence")
        self.coef=np.linalg.solve(kzero(self.U,self.U)+RIDGE*np.eye(len(self.U)),Y)
        self.U.flags.writeable=False;self.coef.flags.writeable=False
    def query(self,U):return kzero(query_rows(U),self.U)@self.coef

class Corner:
    """Signed-ray backbone and anchored nonlinear residual."""
    def __init__(self,z,nodes):
        self.linear=LinearAtlas(z,[z]+[nodes[k] for k,_ in shared_actions(P)[1:]],P)
        U=np.stack([node_u(t,P) for t in nodes.values()])
        Y=np.stack([effect(z.trace,t.trace) for t in nodes.values()])
        self.residual=Residual(U,Y-self.backbone(U))
    def backbone(self,U):
        U=query_rows(U)
        S=np.stack([np.maximum(-U,0),np.maximum(U,0)],axis=2).reshape(len(U),2*D)/BUDGET
        return S@self.linear.C.T
    def query(self,U):
        U=query_rows(U);return self.backbone(U)+self.residual.query(U)

class Transport:
    """Only paired calibration event distances modulate corner weights.
    No test/reference/realized outcome or unknown-action event is consulted.
    """
    def __init__(self,x,corners,U,Y,event):
        self.bary=state_weights(x);self.corners=tuple(corners)
        need(len(self.corners)==4,"four ordered corners")
        self.U=query_rows(U).copy();Y=np.asarray(Y,dtype=float)
        self.event=arr(event,(len(self.U),4))
        need(np.all((self.event>=0)&(self.event<=1)),"measured distance domain")
        self.local=Residual(self.U,Y)
        self.uniform=Residual(self.U,Y-self.prior(self.U,False))
        self.soft=Residual(self.U,Y-self.prior(self.U,True))
        self.U.flags.writeable=False;self.bary.flags.writeable=False
    def weights(self,U,soft=True):
        U=query_rows(U);n=len(U)
        if not soft:return np.repeat(self.bary[None],n,axis=0)
        dist=np.sum(((U[:,None]-self.U[None])/BUDGET)**2,axis=2)
        log=-dist/(2*SIGMA**2);local=np.exp(log-log.max(axis=1,keepdims=True));local/=local.sum(axis=1,keepdims=True)
        divergence=local@self.event
        reliability=EVENT_FLOOR+(1-EVENT_FLOOR)*np.exp(-divergence/EVENT_SCALE)
        w=reliability*self.bary
        return w/w.sum(axis=1,keepdims=True)
    def prior(self,U,soft):
        U=query_rows(U);Y=np.stack([m.query(U) for m in self.corners],axis=1)
        return np.einsum("nk,nkf->nf",self.weights(U,soft),Y)
    def query(self,U,mode):
        U=query_rows(U)
        if mode=="stale":return self.corners[0].query(U)
        if mode=="bilinear":return self.prior(U,False)
        if mode=="sparse_local":return self.local.query(U)
        if mode=="transport":return self.prior(U,False)+self.uniform.query(U)
        need(mode=="event_transport","declared model")
        return self.prior(U,True)+self.soft.query(U)

def catalogue():
    """Target-blind, shared exact squared-norm shell; no per-mode rescaling."""
    banned=[a[P-1,:D] for a in list(action_rows().values())+validation_actions(P)]
    rows=[]
    for perm in itertools.permutations((1,2,3,4)):
        for ss in itertools.product((-1,1),repeat=D):
            u=np.array(perm)*np.array(ss)*(.18/np.sqrt(30))
            if min(l1(u,b) for b in banned)>=NOVEL:rows.append(u)
    U=query_rows(rows)
    need(len(U)>128 and np.allclose(np.sum(U*U,axis=1),DOSE,rtol=0,atol=1e-14),"equal-dose catalogue")
    return U

def reference_action(src,role):
    # Same reference direction as RFC25; exact common dose, independent of catalogue.
    u=src.reference(role,P)[P-1,:D];u=u*(.18/np.linalg.norm(u));return schedule(P,u)

def plan(U,Y,target,valid,ref_norm):
    U=query_rows(U);Y=np.asarray(Y);g=np.asarray(target)
    need(Y.shape==(len(U),g.size) and np.isfinite(Y).all() and np.isfinite(g).all(),"plan shape")
    absolute=np.sqrt(np.mean((Y-g)**2,axis=1))
    # No target-relative division for selection; stable tie-break by catalogue index.
    i=int(np.argmin(absolute));n=ref_norm
    cert=any(v["qualified"] and l1(v["u"],U[i])<=CERT_RADIUS for v in valid)
    rel=float(absolute[i]/n) if n>EPS else None
    permit=bool(n>=DETECT and cert and rel is not None and rel<=PRED_MAX)
    return {"phase":P,"u":U[i].tolist(),"index":i,"pred_relative":rel,"pred_absolute":float(absolute[i]),
            "detectable":bool(n>=DETECT),"certificate":bool(cert),"permit":permit}

def state_receipt(r,base,s):
    need(r["state"]==s and all(r[k]==base[k] for k in ("root","witness","start","masked_sha")),"same owner/source/clock/nonchemistry")
    need(all(ispin(r[k]) for k in ("root","witness","anchor","masked_sha")),"receipt pins")
    f,g=factors(s);a=arr(r["atp"],(Z,));d=arr(r["ado"],(Z,))
    need(np.allclose(a,np.asarray(base["atp"])*f,atol=1e-12,rtol=0) and
         np.allclose(d,np.asarray(base["ado"])+g,atol=1e-12,rtol=0),"chemical coordinates")
    need((r==base) if s=="base" else (r["anchor"]!=base["anchor"]),"anchor distinction")

def exact_repeat(a,b):
    return a.trace.end==b.trace.end and np.array_equal(a.physical,b.physical) and all(
        np.array_equal(a.trace.layer(k),b.trace.layer(k)) for k in SHAPES)

def err_row(u,y,g):
    n=rms(g);ab=rms(y-g);rel=ab/n if n>EPS else None
    return {"u":u.tolist(),"target_rms":n,"absolute":ab,"relative":rel,
            "qualified":bool(n>=DETECT and rel is not None and rel<=VALID_MAX)}

def weighted(rows):
    n=np.linalg.norm([x["target_rms"] for x in rows]);e=np.linalg.norm([x["absolute"] for x in rows])
    return float(e/n) if n>EPS else None

def gain(a,b):return float(1-a/b) if a is not None and b is not None and b>EPS else None
