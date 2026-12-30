"""RFC26: budgeted, event-conditioned nonlinear causal cells.

Research-only finite atlas. Physical threshold evidence is measured at
calibration nodes, never queried for an unknown action. No native writes.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"causal_fiber_atlas"))
from fiber import (T,W,Z,N,D,PHASES,BUDGET,GOAL_T,EPS,ROLES,PRED_MAX,REAL_MAX,CONTRAST,
                   VALID_MAX,Trace,Source,need,arr,rms,pin,fp,axis_action,schedule,
                   match,effect,metrics,role_gate,swap_action,predict,ispin,SHAPES)
from dataclasses import dataclass
import itertools
import numpy as np

DEV26=(2657,2663)
HOLD26=(2671,2677,2683)
SCENES26={
 "dev4":("scene4 alpha shows gamma",1),"dev5":("scene5 beta gives delta",3),
 "hold6":("scene6 delta gives alpha",1),"hold7":("scene7 gamma shows beta",3),
}
EXTRA=6
RADIUS=.045 # event distance, frozen from prior RFC25 categorical scale, not fitted to RFC26
VALID_RADIUS=.35 # normalized L1 action distance to independent successful validation
SUPPORT_RESIDUAL=.30
NEIGHBORS=6
NOVEL=.025
CATALOG=128
MODES=("adaptive","fixed","ungated","linear")
DKEY=("active","finite","supra","refr","metabolic","emitted","near","gap")

def contexts(seed):
    need(seed in DEV26+HOLD26,"declared owner")
    return ("dev4","dev5") if seed in DEV26 else ("hold6","hold7")

@dataclass(frozen=True,eq=False)
class ThresholdTape:
    trace:Trace
    physical:np.ndarray # [T,Z,8] with native comparator counts and telemetry
    def __post_init__(self):
        a=arr(self.physical,(T,Z,len(DKEY)))
        active=a[:,:,0];finite,supra,ref,met,emit=(a[:,:,i] for i in range(1,6))
        need(np.all(np.isin(active,[0,1])) and np.all(finite==active*N),"native zone validity")
        need(np.all(a[:,:,:6]==np.floor(a[:,:,:6])) and np.all(a[:,:,:6]>=0),"integer comparator evidence")
        need(np.all(supra<=finite) and np.all(ref<=supra) and np.all(met<=supra) and np.all(emit<=supra),"threshold count bounds")
        actual=self.trace.layer("spikes").reshape(T,Z,N).sum(axis=2)
        need(np.array_equal(emit,actual),"native emitted-spike parity")
        need(np.all(a[active==0]==0) and np.all((a[:,:,6]>=0)&(a[:,:,6]<=1)),"inactive/near threshold evidence")
        object.__setattr__(self,"physical",a)
    def record(self):
        return {"trace":self.trace.record(),"physical":self.physical.tolist(),"physical_sha":fp(self.physical)}
    @staticmethod
    def decode(r):
        t=ThresholdTape(Trace.decode(r["trace"]),r["physical"]);need(fp(t.physical)==r["physical_sha"],"physical receipt pin")
        return t

def tape_match(z,t,a):
    match(z.trace,t.trace,a)
    n=t.trace.phase-1 if t.trace.phase else T
    need(np.array_equal(z.physical[:n],t.physical[:n]),"same native threshold prefix")

def l1(a,b):return float(np.sum(np.abs(np.asarray(a)-np.asarray(b)))/BUDGET)

def event_parts(a,b,p):
    """Same-phase, measured endpoints only. No event oracle at inference."""
    sl=slice(p-1,GOAL_T)
    x,y=a.trace,b.trace
    spike=float(np.mean(x.layer("spikes")[sl]!=y.layer("spikes")[sl]))
    source=float(np.mean(x.layer("source")[sl]!=y.layer("source")[sl]))
    u,v=a.physical[sl],b.physical[sl]
    count=float(np.mean(np.abs(u[:,:,:6]-v[:,:,:6])/np.array([1,N,N,N,N,N])))
    near=float(np.mean(np.abs(u[:,:,6]-v[:,:,6])))
    gap=float(np.mean(np.minimum(np.abs(u[:,:,7]-v[:,:,7])/5,1.)))
    threshold=(count+near+gap)/3
    return (spike,source,threshold)

def event_distance(a,b,p):
    s,m,h=event_parts(a,b,p)
    return .50*s+.30*m+.20*h

def shared_actions(p):
    rows=[("off",np.zeros((T,W)))]
    for i in range(D):
        for s in (-1,1):
            rows.append((f"p{p}:axis:{i}:{s}",axis_action(p,i,s)))
            rows.append((f"p{p}:half:{i}:{s}",axis_action(p,i,s)*.5))
    return rows

def fixed_actions(p):
    # All six two-axis pairs, deterministic balanced signs, no observed events.
    rows=[]
    for k,(i,j) in enumerate(itertools.combinations(range(D),2)):
        u=np.zeros(D);u[i]=BUDGET*.5*(1 if (k+p)%2 else -1)
        u[j]=BUDGET*.5*(1 if (k//2+p)%2 else -1)
        rows.append(schedule(p,u))
    return rows

def validation_actions(p):
    # Independent mixed amplitudes never used as calibration samples.
    a=np.roll(np.array([.13,-.07,.06,-.04]),p-1)
    b=np.roll(np.array([-.08,.12,-.05,.08]),p-1)
    return [schedule(p,a),schedule(p,b)]

def node_u(t,p):return t.trace.action[p-1,:D]

def choose_refinement(nodes,p):
    """Bisect a physically divergent measured action edge, with novelty.

    Score is independent of future validation/role goals. Stable ordering
    rounds only the priority (no rounding of physical observations).
    """
    vv=np.stack([node_u(t,p) for t in nodes])
    candidates=[]
    banned=[a[p-1,:D] for a in validation_actions(p)]
    for i,j in itertools.combinations(range(len(nodes)),2):
        u=(vv[i]+vv[j])*.5
        if any(l1(u,b)<1e-10 for b in banned):continue
        novelty=float(np.min(np.sum(np.abs(vv-u),axis=1))/BUDGET)
        if novelty<NOVEL:continue
        s,m,h=event_parts(nodes[i],nodes[j],p)
        d=.5*s+.3*m+.2*h
        # The discontinuity initiates morphogenesis; an action distance floor
        # prevents chasing tiny noisy subdivisions.
        score=novelty*(.25+min(d/RADIUS,4.0))
        candidates.append((-round(score,12),-round(novelty,12),i,j,u,s,m,h,d))
    need(bool(candidates),"refinement budget exhaustion")
    x=min(candidates,key=lambda v:v[:4]);_,_,i,j,u,s,m,h,d=x
    return schedule(p,u),{"parents":[i,j],"score":-x[0],"novelty":-x[1],"event":d,
                          "spike":s,"source":m,"threshold":h}

def simplex_weights(X,u):
    """Convex, local regularized input reconstruction by Frank-Wolfe.
    X and u are normalized by BUDGET. No fitting on outcome targets.
    """
    X=np.asarray(X)/BUDGET;u=np.asarray(u)/BUDGET
    k=len(X);need(1<=k<=NEIGHBORS,"local cell support")
    w=np.zeros(k);w[0]=1.
    lam=.001
    for _ in range(32):
        resid=w@X-u;g=X@resid+lam*w
        j=int(np.argmin(g));d=-w.copy();d[j]+=1
        z=d@X;den=float(z@z+lam*(d@d));num=float(-g@d)
        if den<=1e-18 or num<=1e-14:break
        w+=float(np.clip(num/den,0,1))*d
    need(np.min(w)>=-1e-12 and abs(np.sum(w)-1)<1e-10,"local convex weights")
    return w

class CellAtlas:
    def __init__(self,z,nodes,p,event=True):
        self.z=z;self.nodes=list(nodes);self.phase=p;self.event=event
        self.U=np.stack([node_u(t,p) for t in nodes]);self.Y=np.stack([effect(z.trace,t.trace) for t in nodes])
        self.E=np.zeros((len(nodes),len(nodes)))
        for i,j in itertools.combinations(range(len(nodes)),2):
            self.E[i,j]=self.E[j,i]=event_distance(nodes[i],nodes[j],p)
        # Exact node graph, independent of target. Count connected components
        # as a diagnostic only; selection always uses pivot-local compatibility.
        parent=list(range(len(nodes)))
        def root(i):
            while parent[i]!=i:i=parent[i]
            return i
        for i,j in itertools.combinations(range(len(nodes)),2):
            if self.E[i,j]<=RADIUS:parent[root(j)]=root(i)
        self.components=len({root(i) for i in range(len(nodes))})
    def query(self,u):
        u=arr(u,(D,));need(np.sum(np.abs(u))<=BUDGET+1e-10,"query budget")
        distances=np.sum(np.abs(self.U-u),axis=1)/BUDGET
        order=np.argsort(distances,kind="stable");pivot=int(order[0])
        if distances[pivot]<1e-10:
            return self.Y[pivot],{"pivot":pivot,"members":[pivot],"weights":[1.],"input_residual":0.,
                                 "nearest":float(distances[pivot]),"supported":True}
        members=[pivot]
        for j in order[1:]:
            j=int(j)
            if not self.event or all(self.E[j,k]<=RADIUS for k in members):members.append(j)
            if len(members)==NEIGHBORS:break
        ww=simplex_weights(self.U[members],u)
        res=l1(ww@self.U[members],u)
        good=bool(np.count_nonzero(ww>1e-5)>=2 and res<=SUPPORT_RESIDUAL and distances[pivot]<=.70)
        return ww@self.Y[members],{"pivot":pivot,"members":members,"weights":ww.tolist(),
                                  "input_residual":res,"nearest":float(distances[pivot]),"supported":good}
    def compatible(self,a,b):return not self.event or self.E[a,b]<=RADIUS

class LinearAtlas:
    """RFC25 signed finite rays, evaluated on exactly the same catalogue."""
    def __init__(self,z,nodes,p):
        self.phase=p
        ix=[i for i,t in enumerate(nodes) if np.isclose(np.abs(node_u(t,p)).sum(),BUDGET) and np.count_nonzero(node_u(t,p))==1]
        # shared_actions order axis negative,positive per dimension.
        self.C=np.stack([effect(z.trace,nodes[i].trace) for i in ix],axis=1)
        need(self.C.shape[1]==2*D,"signed rays")
        self.components=1
    def query(self,u):return predict(self.C,u),{"pivot":None,"members":[],"weights":[],"input_residual":0.,"nearest":None,"supported":True}
    def compatible(self,a,b):return True

def build_models(z,shared,fixed,adaptive,p):
    return {"adaptive":CellAtlas(z,shared+adaptive,p,True),
            "fixed":CellAtlas(z,shared+fixed,p,True),
            "ungated":CellAtlas(z,shared+fixed,p,False),
            "linear":LinearAtlas(z,shared,p)}

def validations(model,tapes,z,p):
    rows=[]
    for t in tapes:
        u=node_u(t,p);y=effect(z.trace,t.trace);pred,meta=model.query(u)
        norm=rms(y);rel=rms(pred-y)/norm if norm>EPS else None
        rows.append({"u":u.tolist(),"relative":rel,"absolute":rms(pred-y),"target_rms":norm,
                     "meta":meta,"qualified":bool(meta["supported"] and rel is not None and rel<=VALID_MAX)})
    return rows

def local_certificate(model,meta,u,valid):
    # Both action-nearness and inferred event compatibility are required;
    # neither validator's actual signature is queried for the planned action.
    return bool(meta["supported"] and any(v["qualified"] and l1(v["u"],u)<=VALID_RADIUS and
        model.compatible(meta["pivot"],v["meta"]["pivot"]) for v in valid))

def catalogue(p,all_nodes):
    """Target-blind, shared off-grid search catalogue with novel actions only."""
    rng=np.random.default_rng(260026+p)
    seen=set();rows=[];banned=[node_u(t,p) for t in all_nodes]+[a[p-1,:D] for a in validation_actions(p)]
    attempts=0
    while len(rows)<CATALOG:
        attempts+=1;need(attempts<=10000,"bounded catalogue generation")
        a=rng.integers(1,13,size=D);sign=rng.choice([-1,1],size=D)
        # Rational L1 dose 7/16..16/16 and four nonzero coordinates.
        u=a*sign*(BUDGET*int(rng.integers(7,17))/(16*int(a.sum())))
        key=tuple(float(x) for x in u)
        if key in seen or min(l1(u,b) for b in banned)<NOVEL:continue
        seen.add(key);rows.append(u)
    return rows

def predict_catalogue(models,valid,cat,p):
    out={}
    for m,model in models.items():
        rr=[]
        for i,u in enumerate(cat):
            y,meta=model.query(u)
            rr.append((i,u,y,meta,local_certificate(model,meta,u,valid[m])))
        out[m]=rr
    return out

def inverse(catalogues,goal,mode):
    n=rms(goal)
    if n<=EPS:return {"phase":None,"u":[0.]*D,"pred_relative":None,"permit":False,"reason":"null_grounded_reference","certificate":False}
    rows=[]
    for p,r in catalogues.items():
        for i,u,y,meta,cert in r[mode]:
            rel=rms(y-goal)/n
            permit=bool(cert and rel<=PRED_MAX)
            rows.append((not permit,round(rel,12),round(float(u@u),12),p,i,u,meta,cert,rel))
    x=min(rows,key=lambda a:a[:5]);_,_,_,p,i,u,meta,cert,rel=x
    return {"phase":p,"u":u.tolist(),"candidate":i,"pred_relative":rel,"permit":not x[0],
            "reason":"qualified_local_prediction" if not x[0] else "unresolved_local_prediction",
            "certificate":cert,"meta":meta}
def action_for_plan(row):
    return schedule(row["phase"],row["u"]) if row["phase"] is not None else np.zeros((T,W))

def shadow_consolidate(rows,fault=False):
    """No production authority. A source qualifies only with two distinct
    held roots carrying a full adaptive pair gate and exact assessment receipts.
    """
    result={}
    for sid in ("hold6","hold7"):
        chosen=[]
        for r in rows:
            if r["source_id"]!=sid or r["seed"] not in HOLD26:continue
            need(r["receipt"]==pin({k:v for k,v in r.items() if k!="receipt"}),"verified row pin")
            if r["pair_gate"]["adaptive"]:
                need(ispin(r["root"]) and ispin(r["witness"]),"source/owner evidence")
                chosen.append(r)
        if len(chosen)<2:continue
        need(len({r["seed"] for r in chosen})==len({r["root"] for r in chosen})==len(chosen),"independent owners")
        need(len({r["witness"] for r in chosen})==1,"same source")
        result[sid]={"witness":chosen[0]["witness"],"owners":[r["root"] for r in chosen],
                     "evidence":[r["receipt"] for r in chosen],"cell_receipts":[r["adaptive_cell_sha"] for r in chosen],
                     "runtime_authority":False}
    if fault:raise RuntimeError("before shadow stage published")
    return result
