"""RFC23 experimental threshold-aware actuator: bounded tape and FIT-only atlas."""
from dataclasses import dataclass
import hashlib
import json
import numpy as np

FIT=(2301,2303,2307,2311)
CAL=(2321,2323,2327,2333)
HOLD=(2341,2347,2351,2357)
ROLES=("A","B")
DIM=4
T=6
AMPS=(.12,.30,.60)
DWELLS=(1,3)
DIRECTIONS=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],dtype=float)/2
DIRECTIONS.setflags(write=False)
LAYER_TOL={"router":1e-7,"gates":1e-7,"afferents":1e-7,"somatic":1e-5,
           "basal":1e-5,"apical":1e-5,"threshold":1e-5,"refractory":0.,"ff_current":1e-6,"energy":1e-7,"spikes":0.,"mesh":1e-6,"source":0.}
SHAPES={"router":8,"gates":2,"afferents":16,"somatic":64,"basal":64,"apical":64,"threshold":64,"refractory":64,"ff_current":64,"energy":64,
        "spikes":64,"mesh":32,"source":32}
NEAR=1e-8


def need(ok,msg):
    if not ok: raise ValueError(msg)


def pin(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def frozen(x,shape):
    a=np.asarray(x,dtype="<f8")
    need(a.shape==shape and np.isfinite(a).all() and np.max(np.abs(a))<=1e6,"finite trace shape")
    a=np.ascontiguousarray(np.where(a==0,0.,a),dtype="<f8")
    return np.frombuffer(a.tobytes(),dtype="<f8").reshape(shape)


def fingerprint(x):
    a=frozen(x,np.asarray(x).shape)
    return hashlib.sha256(json.dumps(a.shape).encode()+b"\0"+a.tobytes()).hexdigest()


def ispin(s):return type(s) is str and len(s)==64 and all(c in "0123456789abcdef" for c in s)


def rms(x):return float(np.sqrt(np.mean(np.asarray(x)**2)))


def pulse(direction,amp,dwell):
    d=frozen(direction,(DIM,))
    need(np.isfinite(amp) and 0<=amp<=.60 and type(dwell) is int and 1<=dwell<=3,"dose/dwell")
    need(abs(np.linalg.norm(d)-1.)<=1e-12,"unit direction")
    x=np.zeros((T,8));x[:dwell,:DIM]=amp*d
    return frozen(x,(T,8))


@dataclass(frozen=True,order=True)
class Program:
    axis:int
    sign:int
    amp:float
    dwell:int

    def __post_init__(self):
        need(type(self.axis) is int and 0<=self.axis<4 and type(self.sign) is int and self.sign in (-1,1)
             and self.amp in AMPS and type(self.dwell) is int and self.dwell in DWELLS,"program family")

    @property
    def key(self):return f"{self.axis}:{self.sign}:{self.amp:.2f}:{self.dwell}"
    @property
    def cost(self):return self.amp**2*self.dwell
    def schedule(self):return pulse(self.sign*DIRECTIONS[self.axis],self.amp,self.dwell)
    def opposite(self):return Program(self.axis,-self.sign,self.amp,self.dwell)
    def wrong(self,other):return Program(other.axis,other.sign,self.amp,self.dwell)
    def record(self):return {"axis":self.axis,"sign":self.sign,"amp":self.amp,"dwell":self.dwell,"cost":self.cost}


PROGRAMS=tuple(Program(i,s,a,d) for i in range(4) for s in (-1,1) for a in AMPS for d in DWELLS)
BY_KEY={p.key:p for p in PROGRAMS}


def reference(role):
    need(role in ROLES,"unknown fixture task")
    direction=np.array([.5,.5,.5,-.5] if role=="A" else [.5,-.5,-.5,-.5])
    return pulse(direction,.48,2)


def off():return frozen(np.zeros((T,8)),(T,8))


@dataclass(frozen=True,eq=False)
class Trace:
    owner:int
    anchor:str
    restored:str
    end:str
    ticks:tuple
    schedule:np.ndarray
    layers:tuple

    def __post_init__(self):
        need(type(self.owner) is int and all(ispin(p) for p in (self.anchor,self.restored,self.end)),"owner pins")
        need(self.anchor==self.restored,"exported owner/RNG rollback")
        need(type(self.ticks) is tuple and len(self.ticks)==T and all(type(t) is int and t>0 for t in self.ticks)
             and self.ticks==tuple(range(self.ticks[0],self.ticks[0]+T)),"clock continuity")
        a=frozen(self.schedule,(T,8))
        need(np.all(a[-1]==0) and np.all(a[:,DIM:]==0) and np.max(np.linalg.norm(a,axis=1))<=1.6,"bounded schedule")
        need(type(self.layers) is tuple and tuple(k for k,_ in self.layers)==tuple(SHAPES),"layer schema")
        vals=tuple((k,frozen(v,(T,SHAPES[k]))) for k,v in self.layers)
        by=dict(vals)
        need(np.min(by["router"])>=0 and np.max(by["router"])<=1.000001,"router input domain")
        need(np.all(np.isin(by["source"],[-2,-1,0,1])),"categorical source")
        need(np.all(np.isin(by["spikes"],[0,1])),"physical binary spikes")
        need(np.min(by["energy"])>=-1e-7 and np.max(by["energy"])<=1.000001,"normalized local energy")
        object.__setattr__(self,"schedule",a);object.__setattr__(self,"layers",vals)

    def layer(self,key):return dict(self.layers)[key]
    def record(self):
        return {"owner":self.owner,"anchor":self.anchor,"restored":self.restored,"end":self.end,
                "ticks":list(self.ticks),"schedule":self.schedule.tolist(),
                "layers":{k:v.tolist() for k,v in self.layers},
                "mesh_sha256":fingerprint(self.layer("mesh"))}

    @staticmethod
    def from_record(r):
        a=Trace(r["owner"],r["anchor"],r["restored"],r["end"],tuple(r["ticks"]),r["schedule"],
                tuple((k,r["layers"][k]) for k in SHAPES))
        need(fingerprint(a.layer("mesh"))==r["mesh_sha256"],"mesh receipt SHA")
        return a


def match(z,t,schedule):
    need(type(z) is Trace and type(t) is Trace and z.owner==t.owner and z.anchor==t.anchor
         and z.ticks==t.ticks,"matched same-owner/clock")
    need(np.array_equal(z.schedule,off()) and np.array_equal(t.schedule,schedule),"schedule receipt")
    need(np.allclose(t.layer("router"),z.layer("router")+schedule,rtol=0,atol=6e-8),"consumed input mismatch")


def repeat(z,r):
    match(z,r,off())
    need(z.end==r.end and all(np.array_equal(z.layer(k),r.layer(k)) for k in SHAPES),"OFF exact replay")


def layer_delta(z,a):
    rows={}
    for k,tol in LAYER_TOL.items():
        d=np.abs(a.layer(k)-z.layer(k));by=d.max(axis=1)
        ix=np.flatnonzero(by>tol)
        rows[k]={"max_abs":float(by.max()),"first_tick":int(ix[0]+1) if len(ix) else None,
                 "changed":bool(len(ix))}
    return rows


def metrics(z,a,ref):
    m0=z.layer("mesh");m=a.layer("mesh");goal=ref.layer("mesh")
    e0=rms(m0[:-1]-goal[:-1]);e=rms(m[:-1]-goal[:-1])
    return {"off_error":e0,"error":e,"relative":float(e/e0) if e0>1e-6 else None,
            "effect":rms(m[:-1]-m0[:-1]),"protected_drift":rms(m[-1]-m0[-1]),
            "energy_deficit":float(np.maximum(0,z.layer("energy")-a.layer("energy")).mean()),
            "spike_delta":float(a.layer("spikes").sum()-z.layer("spikes").sum())}


def gate(rows,controls):
    if len(rows)!=4 or any(r["relative"] is None for r in rows):
        return False,None
    mean=float(np.mean([r["relative"] for r in rows]))
    passed=(sum(r["effect"]>1e-6 for r in rows)>=3 and mean<=.90
            and all(r["relative"]<=1.+1e-12 and r["protected_drift"]<=.10 and r["energy_deficit"]<=.05 for r in rows))
    for control in controls:
        if len(control)!=4 or any(r["relative"] is None for r in control):return False,mean
        c=float(np.mean([r["relative"] for r in control]))
        passed=passed and c>1e-12 and mean<=.95*c
    return bool(passed),mean


def check_fit(fit):
    need(set(fit)==set(FIT),"FIT only")
    anchors=set()
    for seed,rec in fit.items():
        z=rec["off"];need(z.owner==seed and z.anchor not in anchors,"independent FIT owner")
        anchors.add(z.anchor);repeat(z,rec["repeat"])
        need(set(rec["programs"])==set(BY_KEY),"complete fixed grid")
        for p in PROGRAMS:match(z,rec["programs"][p.key],p.schedule())
        need(set(rec["references"])==set(ROLES),"reference tasks")
        for role in ROLES:match(z,rec["references"][role],reference(role))
    return tuple(sorted(anchors))


def fit_policy(fit):
    anchors=check_fit(fit);chosen={};atlas={}
    for role in ROLES:
        scored=[]
        for p in PROGRAMS:
            rows=[metrics(r["off"],r["programs"][p.key],r["references"][role]) for r in fit.values()]
            sham=[metrics(r["off"],r["programs"][p.opposite().key],r["references"][role]) for r in fit.values()]
            ok,e=gate(rows,[sham])
            scored.append({"key":p.key,"cost":p.cost,"qualified":ok,"mean_relative":e})
        allowed=[a for a in scored if a["qualified"]]
        chosen[role]=min(allowed,key=lambda a:(a["cost"],a["mean_relative"],a["key"]))["key"] if allowed else None
        atlas[role]=scored
    policy={"schema":"rfc23-detached-threshold-policy-v1","fit_anchors":list(anchors),"programs":chosen,"runtime_authority":False}
    return policy,atlas


def selected(policy,role):
    need(role in ROLES and policy["runtime_authority"] is False,"unknown task or authority")
    key=policy["programs"][role];need(key is None or key in BY_KEY,"frozen program")
    return None if key is None else BY_KEY[key]


def schedules(policy,role):
    p=selected(policy,role);other=selected(policy,ROLES[1-ROLES.index(role)])
    # If no candidate, still actually measure the target; no fabricated control.
    return {"off":off(),"repeat":off(),"candidate":p.schedule() if p else off(),
            "sham":p.opposite().schedule() if p else off(),
            "wrong":p.wrong(other).schedule() if p and other else off(),"reference":reference(role)}


def run_evaluation(policy,groups):
    need(set(groups) in (set(CAL),set(HOLD)),"CAL/HOLD exact seeds")
    rows={r:[] for r in ROLES};anchors=set()
    for seed,panel in groups.items():
        need(set(panel)==set(ROLES),"complete role panel")
        a0=panel["A"]["off"]
        need(a0.owner==seed and a0.anchor not in anchors and a0.anchor not in policy["fit_anchors"],"disjoint owners")
        anchors.add(a0.anchor)
        for role,arms in panel.items():
            ds=schedules(policy,role)
            need(set(arms)==set(ds),"complete matched panel")
            z=arms["off"];need(z.anchor==a0.anchor,"role/owner mismatch")
            repeat(a0,z)
            for name,d in ds.items():match(z,arms[name],d)
            repeat(z,arms["repeat"])
            p=selected(policy,role);other=selected(policy,ROLES[1-ROLES.index(role)])
            other_ref=panel[ROLES[1-ROLES.index(role)]]["reference"]
            costs={k:float(np.sum(arms[k].schedule**2)) for k in ("candidate","sham","wrong")}
            rows[role].append({"seed":seed,"arms":{k:metrics(z,arms[k],arms["reference"]) for k in ("candidate","sham","wrong")},
                               "same_cost":max(costs.values())-min(costs.values())<=1e-10,
                               "costs":costs,
                               "different_directions":bool(p and other and (p.axis,p.sign)!=(other.axis,other.sign)),
                               "source_separation":rms(arms["reference"].layer("mesh")[:-1]-other_ref.layer("mesh")[:-1])})
    report={}
    for role,rr in rows.items():
        ok,mean=gate([r["arms"]["candidate"] for r in rr],[[r["arms"][k] for r in rr] for k in ("sham","wrong")])
        ok=ok and all(r["same_cost"] and r["different_directions"] and r["source_separation"]>1e-6 for r in rr)
        report[role]={"accepted":bool(ok),"mean_relative":mean,"groups":rr}
    return {"accepted":all(r["accepted"] for r in report.values()),"anchors":sorted(anchors),"roles":report}


def physical_independence(fit,cal,hold):
    pools={"fit":fit,"cal":cal,"hold":hold};result={}
    for key in ("off","A","B"):
        def get(split,rec):
            if split=="fit":return rec["off"] if key=="off" else rec["references"][key]
            return rec["A"]["off"] if key=="off" else rec[key]["reference"]
        data={s:[(seed,get(s,r).layer("mesh")) for seed,r in p.items()] for s,p in pools.items()}
        result[key]={"unique":{s:len({fingerprint(v) for _,v in p}) for s,p in data.items()},"collisions":[]}
        for a,b in (("fit","cal"),("fit","hold"),("cal","hold")):
            for j,x in data[a]:
                for k,y in data[b]:
                    if np.max(np.abs(x-y))<=NEAR:result[key]["collisions"].append([a,j,b,k])
        result[key]["independent"]=not result[key]["collisions"] and all(n==4 for n in result[key]["unique"].values())
    # Cross-task references in different splits must also be novel.
    cross=[]
    for a,b in (("fit","cal"),("fit","hold"),("cal","hold")):
        for j,r in pools[a].items():
            for k,s in pools[b].items():
                for x,y in (("A","B"),("B","A")):
                    ar=r["references"][x] if a=="fit" else r[x]["reference"]
                    br=s[y]["reference"]
                    if np.max(np.abs(ar.layer("mesh")-br.layer("mesh")))<=NEAR:cross.append([a,j,x,b,k,y])
    return {"channels":result,"cross_task_collisions":cross,"independent":all(v["independent"] for v in result.values()) and not cross}


def diagnostics(fit):
    out={}
    for seed,r in fit.items():
        z=r["off"];programs={}
        for p in PROGRAMS:
            t=r["programs"][p.key];programs[p.key]={"cost":p.cost,"layers":layer_delta(z,t)}
        extra={name:layer_delta(z,t) for name,t in r["diagnostics"].items()}
        minima={}
        for layer in SHAPES:
            hit=[v["cost"] for v in programs.values() if v["layers"][layer]["changed"]]
            minima[layer]=min(hit) if hit else None
        out[str(seed)]={"programs":programs,"diagnostics":extra,"minimum_observed_cost":minima}
    return out


def evaluate_tape(fit,cal,held,scope):
    policy,atlas=fit_policy(fit);before=pin(policy)
    c=run_evaluation(policy,cal);h=run_evaluation(policy,held)
    need(before==pin(policy),"policy drift")
    physics=physical_independence(fit,cal,held)
    independent=physics["independent"] and not set(c["anchors"])&set(h["anchors"])
    accepted=bool(all(policy["programs"].values()) and c["accepted"] and h["accepted"] and independent)
    raw={}
    for s,r in fit.items():
        raw[str(s)]={"off":r["off"].record(),"repeat":r["repeat"].record(),
                     **{k:{n:t.record() for n,t in r[k].items()} for k in ("programs","references","diagnostics")}}
    for cohort in (cal,held):
        for s,p in cohort.items():raw[str(s)]={r:{n:t.record() for n,t in a.items()} for r,a in p.items()}
    report={"scope":scope,"policy":policy,"fit_atlas":atlas,"layer_atlas":diagnostics(fit),"calibration":c,"held":h,
            "physical_independence":physics,"independent":bool(independent),"component_qualification":accepted,
            "runtime_promotion":False,"raw":raw}
    report["checkpoint"]={"policy_sha256":before,"evidence_sha256":pin(report),"status":"qualified-component-only" if accepted else "rejected","runtime_authority":False}
    return report


def experiment(factory,scope):
    fit={}
    for seed in FIT:
        p=factory(seed);z=p.run(off())
        r={"off":z,"repeat":p.run(off()),"programs":{pr.key:p.run(pr.schedule()) for pr in PROGRAMS},
           "references":{role:p.run(reference(role)) for role in ROLES},"diagnostics":{}}
        for i in range(DIM):
            for sign in (-1,1):r["diagnostics"][f"axis:{i}:{sign}"]=p.run(pulse(sign*np.eye(DIM)[i],.12,1))
        d=np.zeros((T,8));d[0,:DIM]=np.array([.75,0,0,0])-z.layer("router")[0,:DIM]
        r["diagnostics"]["contrast"]=p.run(d)
        # Bind every diagnostic to the same owner and actual input receipt.
        for n,t in r["diagnostics"].items():
            if n=="contrast":match(z,t,d)
            else:
                _,i,sign=n.split(":");match(z,t,pulse(int(sign)*np.eye(DIM)[int(i)],.12,1))
        fit[seed]=r
    policy,_=fit_policy(fit);sets=[]
    for seeds in (CAL,HOLD):
        groups={}
        for seed in seeds:
            p=factory(seed);groups[seed]={r:{n:p.run(d) for n,d in schedules(policy,r).items()} for r in ROLES}
        sets.append(groups)
    return evaluate_tape(fit,*sets,scope)


def verify_report(report):
    """Reconstruct detached decisions; externally pin the artifact separately."""
    raw=report["raw"];fit={};sets=[]
    need(set(raw)=={str(s) for s in FIT+CAL+HOLD},"complete tape seeds")
    for s in FIT:
        r=raw[str(s)];fit[s]={"off":Trace.from_record(r["off"]),"repeat":Trace.from_record(r["repeat"]),
                            **{k:{n:Trace.from_record(t) for n,t in r[k].items()} for k in ("programs","references","diagnostics")}}
        z=fit[s]["off"]
        need(set(fit[s]["diagnostics"])=={f"axis:{i}:{sign}" for i in range(DIM) for sign in (-1,1)}|{"contrast"},"diagnostic inventory")
        for n,t in fit[s]["diagnostics"].items():
            d=np.zeros((T,8))
            if n=="contrast":d[0,:DIM]=np.array([.75,0,0,0])-z.layer("router")[0,:DIM]
            else:
                _,i,sgn=n.split(":");d=pulse(int(sgn)*np.eye(DIM)[int(i)],.12,1)
            match(z,t,d)
    for seeds in (CAL,HOLD):
        sets.append({s:{r:{n:Trace.from_record(t) for n,t in a.items()} for r,a in raw[str(s)].items()} for s in seeds})
    rebuilt=evaluate_tape(fit,*sets,report["scope"])
    need(report["checkpoint"]["policy_sha256"]==pin(report["policy"]),"policy hash")
    need(report["checkpoint"]["evidence_sha256"]==pin({k:v for k,v in report.items() if k!="checkpoint"}),"tape hash")
    need(rebuilt["policy"]==report["policy"] and rebuilt["component_qualification"]==report["component_qualification"]
         and rebuilt["independent"]==report["independent"] and report["runtime_promotion"] is False
         and rebuilt["checkpoint"]["status"]==report["checkpoint"]["status"] and report["checkpoint"]["runtime_authority"] is False,"detached replay")
    def near_equal(a,b):
        if type(a) is dict:return type(b) is dict and set(a)==set(b) and all(near_equal(a[k],b[k]) for k in a)
        if type(a) is list:return type(b) is list and len(a)==len(b) and all(near_equal(x,y) for x,y in zip(a,b))
        if type(a) is float:return type(b) in (float,int) and abs(a-b)<=1e-10*max(1.,abs(a),abs(b))
        return type(a) is type(b) and a==b
    for k in ("fit_atlas","layer_atlas","calibration","held","physical_independence"):
        need(near_equal(rebuilt[k],report[k]),"recomputed "+k)
    return rebuilt
