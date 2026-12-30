"""RFC24: detached, budget-matched contextual causal geometry.

A program is an input-space direction and a causal timing rule. The geometry
of interest is its measured displacement in a native recurrent Mesh trajectory,
not the angle between the input vectors. No production authority is granted.
"""
from dataclasses import dataclass
import hashlib
import itertools
import json
import numpy as np

FIT = (2401, 2407, 2411, 2417)
CAL = (2423, 2437, 2441, 2447)
HOLD = (2459, 2467, 2473, 2477)
CONTEXTS = ("c0", "c1")
ROLES = ("A", "B")
T, N, WIDTH, WINDOW, AMP = 8, 64, 8, 4, .36
EPS = 1e-6
SHAPES = {"router":8, "gates":2, "afferents":16, "mesh":32, "source":32,
          "spikes":64, "somatic":64, "basal":64, "apical":64, "threshold":64,
          "refractory":64, "ff_current":64, "energy":64, "ca":64, "ado":64}
REF_AXIS = {"c0":{"A":0, "B":2}, "c1":{"A":2, "B":0}}


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def pin(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",",":"),
                                     allow_nan=False).encode()).hexdigest()


def ispin(s):
    return type(s) is str and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def array(x, shape):
    a = np.asarray(x, dtype="<f8")
    need(a.shape == shape and np.isfinite(a).all() and np.max(np.abs(a)) <= 1e6,
         "finite, bounded observation shape")
    return np.frombuffer(np.ascontiguousarray(a).tobytes(), dtype="<f8").reshape(shape)


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x)**2)))


def fp(x):
    a = array(x, np.asarray(x).shape)
    return hashlib.sha256(str(a.shape).encode()+b"\0"+a.tobytes()).hexdigest()


def group(axis):
    need(type(axis) is int and 0 <= axis < 4, "axis")
    return np.r_[axis*8:axis*8+8, 32+axis*8:32+axis*8+8]


def ready_count(refr, energy, axis):
    r, e = array(refr,(N,)), array(energy,(N,))
    need(np.min(r)>=0 and np.min(e)>=0 and np.max(e)<=1.000001, "readiness state")
    ix = group(axis)
    return int(np.count_nonzero((r[ix] <= 0) & (e[ix] >= .72)))


@dataclass(frozen=True, order=True)
class Program:
    mode: str
    axis: int
    sign: int
    rule: int

    def __post_init__(self):
        need(self.mode in ("E","F","R") and type(self.axis) is int and 0<=self.axis<4
             and type(self.sign) is int and self.sign in (-1,1) and type(self.rule) is int
             and self.rule in {"E":(6,10), "F":(1,2,3,4), "R":(8,)}[self.mode],
             "program family")
        need(self.mode!="R" or self.sign==1, "reference sign")

    @property
    def key(self):
        return f"{self.mode}:{self.axis}:{self.sign}:{self.rule}"

    def direction(self):
        d = np.zeros(WIDTH)
        d[self.axis] = self.sign
        if self.mode == "R":
            d[self.axis] = .96
            d[self.axis+1] = .28
        return d

    def decision(self, tick, fired, refr, energy):
        """One irreversible decision per arm, using only observations available now."""
        if fired or tick >= WINDOW:
            return False
        return tick+1 == self.rule if self.mode=="F" else ready_count(refr,energy,self.axis)>=self.rule

    def schedule(self, pre_refr, pre_energy):
        r, e = array(pre_refr,(T,N)), array(pre_energy,(T,N))
        d = np.zeros((T,WIDTH)); fired = False
        for t in range(T):
            if self.decision(t,fired,r[t],e[t]):
                d[t] = AMP*self.direction()
                fired = True
        return d


PROGRAMS = tuple(Program(m,i,s,k) for m in ("E","F") for i in range(4)
                 for s in (-1,1) for k in ((6,10) if m=="E" else (1,2,3,4)))
BY_KEY = {p.key:p for p in PROGRAMS}


def reference(context, role):
    return Program("R",REF_AXIS[context][role],1,8)


@dataclass(frozen=True, eq=False)
class Trace:
    owner: int
    context: str
    anchor: str
    restored: str
    end: str
    ticks: tuple
    delta: np.ndarray
    pre_refr: np.ndarray
    pre_energy: np.ndarray
    layers: tuple

    def __post_init__(self):
        need(type(self.owner) is int and self.context in CONTEXTS and
             all(ispin(v) for v in (self.anchor,self.restored,self.end)) and self.anchor==self.restored,
             "owner / rollback pins")
        need(type(self.ticks) is tuple and len(self.ticks)==T and
             all(type(t) is int and t>0 for t in self.ticks) and
             self.ticks==tuple(range(self.ticks[0],self.ticks[0]+T)), "clock continuity")
        d = array(self.delta,(T,WIDTH)); r = array(self.pre_refr,(T,N)); e = array(self.pre_energy,(T,N))
        need(np.all(d[WINDOW:]==0) and np.all(d[:,4:]==0) and
             np.count_nonzero(np.any(d!=0,axis=1))<=1 and
             np.sum(d*d)<=AMP**2+1e-12, "one pulse / budget")
        need(type(self.layers) is tuple and tuple(k for k,_ in self.layers)==tuple(SHAPES),"layer schema")
        vals=tuple((k,array(v,(T,SHAPES[k]))) for k,v in self.layers); b=dict(vals)
        need(np.array_equal(r[1:],b["refractory"][:-1]) and
             np.array_equal(e[1:],b["energy"][:-1]), "pre/post event continuity")
        need(np.min(r)>=0 and np.min(b["refractory"])>=0 and np.min(e)>=0 and
             np.min(b["energy"])>=0 and np.max(e)<=1.000001 and np.max(b["energy"])<=1.000001,
             "refractory / local energy range")
        need(np.all(np.isin(b["spikes"],[0,1])) and np.all(np.isin(b["source"],[-2,-1,0,1])),
             "physical spike / source categories")
        need(np.min(b["router"])>=0 and np.max(b["router"])<=1.000001, "router domain")
        for k,v in (("delta",d),("pre_refr",r),("pre_energy",e),("layers",vals)):
            object.__setattr__(self,k,v)

    def layer(self,k):
        return dict(self.layers)[k]

    @property
    def fire_tick(self):
        i=np.flatnonzero(np.any(self.delta!=0,axis=1))
        return int(i[0]+1) if len(i) else None

    @property
    def cost(self):
        return float(np.sum(self.delta**2))

    def record(self):
        return {"owner":self.owner,"context":self.context,"anchor":self.anchor,
                "restored":self.restored,"end":self.end,"ticks":list(self.ticks),
                "delta":self.delta.tolist(),"pre_refr":self.pre_refr.tolist(),
                "pre_energy":self.pre_energy.tolist(),"layers":{k:v.tolist() for k,v in self.layers},
                "mesh_sha256":fp(self.layer("mesh"))}

    @staticmethod
    def decode(r):
        need(set(r)=={"owner","context","anchor","restored","end","ticks","delta","pre_refr","pre_energy",
                     "layers","mesh_sha256"} and set(r["layers"])==set(SHAPES), "receipt inventory")
        t=Trace(r["owner"],r["context"],r["anchor"],r["restored"],r["end"],tuple(r["ticks"]),
                r["delta"],r["pre_refr"],r["pre_energy"],tuple((k,r["layers"][k]) for k in SHAPES))
        need(fp(t.layer("mesh"))==r["mesh_sha256"],"mesh receipt SHA")
        return t


def match(z,t,p):
    need(z.owner==t.owner and z.context==t.context and z.anchor==t.anchor and z.ticks==t.ticks,
         "same physical owner/context/clock")
    need(z.fire_tick is None and np.array_equal(z.pre_refr[0],t.pre_refr[0]) and
         np.array_equal(z.pre_energy[0],t.pre_energy[0]), "shared initial event state")
    expected = np.zeros((T,WIDTH)) if p is None else p.schedule(t.pre_refr,t.pre_energy)
    need(np.array_equal(t.delta,expected),"causal actuator schedule")
    need(np.allclose(t.layer("router"),z.layer("router")+expected,rtol=0,atol=6e-8),
         "actual consumed router input")
    # The entire prefix before the pulse must be identical to OFF, not merely
    # a receipt asserting the correct final energy. Abstention is exact OFF.
    n = (t.fire_tick-1) if t.fire_tick is not None else T
    need(all(np.array_equal(z.layer(k)[:n],t.layer(k)[:n]) for k in SHAPES) and
         np.array_equal(z.pre_refr[:n+1],t.pre_refr[:n+1]) and
         np.array_equal(z.pre_energy[:n+1],t.pre_energy[:n+1]), "identical unactuated prefix")
    if t.fire_tick is None:
        need(t.end==z.end,"abstention must be OFF-equivalent")


def paired(z,a,b,ra,rb):
    """Both actions and both targets observed against the same OFF trajectory."""
    ms=[t.layer("mesh")[:-2] for t in (z,a,b,ra,rb)]
    base, x, y, u, v=ms
    err0=[rms(u-base),rms(v-base)]
    rel=lambda p,q,i: rms(p-q)/err0[i] if err0[i]>EPS else None
    own=[rel(x,u,0),rel(y,v,1)]; wrong=[rel(y,u,0),rel(x,v,1)]
    dv=u-v; dx=x-y; sep=rms(dx); ref_sep=rms(dv)
    denom=float(np.linalg.norm(dv)*np.linalg.norm(dx))
    return {"own":own,"wrong":wrong,"effect":[rms(x-base),rms(y-base)],
            "reference_effect":err0,"separation":sep,"reference_separation":ref_sep,
            "separation_ratio":sep/ref_sep if ref_sep>EPS else None,
            "alignment":float(np.clip(np.sum(dx*dv)/denom,-1,1)) if denom>EPS else None,
            "matched_budget":all(abs(t.cost-AMP**2)<=1e-12 for t in (a,b,ra,rb)),
            "protected":[rms(t.layer("mesh")[-2:]-z.layer("mesh")[-2:]) for t in (a,b)],
            "energy_deficit":[float(np.maximum(0,z.layer("energy")-t.layer("energy")).mean()) for t in (a,b)],
            "spike_delta":[int(t.layer("spikes").sum()-z.layer("spikes").sum()) for t in (a,b)],
            "source_changed":[int(np.count_nonzero(t.layer("source")!=z.layer("source"))) for t in (a,b)],
            "ticks":[t.fire_tick for t in (a,b,ra,rb)]}


def gate(rows):
    if len(rows)!=4 or any(not r["matched_budget"] or
                           any(v is None for v in r["own"]+r["wrong"]+[r["separation_ratio"],r["alignment"]])
                           for r in rows):
        return False
    own=np.array([r["own"] for r in rows]); wrong=np.array([r["wrong"] for r in rows])
    return bool(np.all(own.mean(axis=0)<=.90) and np.all(own<=1+1e-12) and
                np.all((wrong-own).mean(axis=0)>=.10) and
                np.all(np.sum(np.array([r["effect"] for r in rows])>EPS,axis=0)>=3) and
                sum(r["separation"]>EPS for r in rows)>=3 and
                np.mean([r["separation_ratio"] for r in rows])>=.25 and
                np.mean([r["alignment"] for r in rows])>=.25 and
                max(max(r["protected"]) for r in rows)<=.10 and
                max(max(r["energy_deficit"]) for r in rows)<=.05)


def get_pair(rows, keys):
    return [paired(x["off"],x["arms"][keys[0]],x["arms"][keys[1]],*x["refs"]) for x in rows]


def rank(rows):
    # Deterministic FIT-only ordering. Invalid observations cannot beat a valid
    # matched pair. Diagnostic selection is explicitly not qualification.
    valid=all(r["matched_budget"] and all(v is not None for v in r["own"]+r["wrong"]+
              [r["alignment"],r["separation_ratio"]]) for r in rows)
    penalty=0. if valid else 1000.
    own=np.array([[10. if v is None else v for v in r["own"]] for r in rows])
    contrast=np.array([[0. if x is None or y is None else y-x for x,y in zip(r["own"],r["wrong"])] for r in rows])
    align=np.mean([r["alignment"] if r["alignment"] is not None else -1. for r in rows])
    return penalty+float(own.mean()+.25*own.max()+.25*(1-align)+.25*np.maximum(0,.10-contrast.mean(axis=0)).sum())


def freeze(fit):
    need(set(fit)==set(FIT),"FIT only")
    out={}
    for c in CONTEXTS:
        rows=[fit[s][c] for s in FIT]
        need(all(set(x["arms"])==set(BY_KEY) for x in rows),"complete FIT candidate library")
        out[c]={}
        for mode in ("E","F"):
            keys=[p.key for p in PROGRAMS if p.mode==mode]
            best=None
            for a,b in itertools.product(keys,repeat=2):
                if BY_KEY[a].axis==BY_KEY[b].axis: continue
                rr=get_pair(rows,(a,b))
                item=(not gate(rr),rank(rr),a,b)
                if best is None or item<best: best=item
            need(best is not None,"joint search")
            g=[]
            for role in range(2):
                options=[]
                for k in keys:
                    r=get_pair(rows,(k,k))
                    vals=[x["own"][role] for x in r]
                    valid=all(x["matched_budget"] and v is not None for x,v in zip(r,vals))
                    options.append((not valid,float(np.mean([10. if v is None else v for v in vals])),k))
                g.append(min(options)[2])
            out[c][mode]={"joint":[best[2],best[3]],"fit_qualified":not best[0],"greedy":g}
    return {"schema":"rfc24-detached-context-policy-v1","fit_anchors":[fit[s]["c0"]["off"].anchor for s in FIT],
            "contexts":out,"runtime_authority":False}


def hold_keys(policy,c):
    other=CONTEXTS[1-CONTEXTS.index(c)]
    return sorted({k for ctx in (c,other) for mode in ("E","F") for tag in ("joint","greedy")
                   for k in policy["contexts"][ctx][mode][tag]})


def stage(decoded,seeds,policy):
    need(set(decoded)==set(seeds),"stage owner inventory")
    out={}
    for c in CONTEXTS:
        other=CONTEXTS[1-CONTEXTS.index(c)]
        data=[decoded[s][c] for s in seeds]
        out[c]={}
        for mode in ("E","F"):
            keys=policy["contexts"][c][mode]["joint"]
            rows=get_pair(data,keys)
            greedy=get_pair(data,policy["contexts"][c][mode]["greedy"])
            context_wrong=get_pair(data,policy["contexts"][other][mode]["joint"])
            context_gate=bool(gate(rows) and all(w["matched_budget"] and
                all(x is not None for x in w["own"]) for w in context_wrong) and
                np.all(np.mean(np.array([w["own"] for w in context_wrong])-np.array([r["own"] for r in rows]),axis=0)>=.10))
            out[c][mode]={"joint":rows,"greedy":greedy,"wrong_context":context_wrong,
                          "pair_qualified":gate(rows),"context_qualified":context_gate}
    return out


def decode_stage(tape,seeds,policy=None):
    need(set(tape)=={str(s) for s in seeds},"stage tape owner set")
    result={}; anchors=set()
    for s in seeds:
        rr=tape[str(s)]
        need(set(rr)==set(CONTEXTS),"context set")
        result[s]={}
        for c in CONTEXTS:
            x=rr[c]; need(set(x)=={"off","repeat","refs","arms"},"arm schema")
            z=Trace.decode(x["off"]); q=Trace.decode(x["repeat"])
            need(z.owner==s and z.context==c,"owner/context label")
            match(z,z,None); match(z,q,None)
            need(set(x["refs"])==set(ROLES),"reference set")
            refs=[Trace.decode(x["refs"][r]) for r in ROLES]
            for r,t in zip(ROLES,refs):match(z,t,reference(c,r))
            expected=set(BY_KEY) if policy is None else set(hold_keys(policy,c))
            need(set(x["arms"])==expected," exact candidate inventory")
            arms={k:Trace.decode(v) for k,v in x["arms"].items()}
            for k,t in arms.items():match(z,t,BY_KEY[k])
            result[s][c]={"off":z,"refs":refs,"arms":arms}
        need(result[s]["c0"]["off"].anchor==result[s]["c1"]["off"].anchor,"contexts share anchor")
        anchor=result[s]["c0"]["off"].anchor
        need(anchor not in anchors,"independent owner anchors")
        anchors.add(anchor)
    return result


def summarize(stages,policy,decoded):
    counts={"arms":0,"ticks":0,"rollback":0}; baseline=[]
    for d in decoded:
        for s,xx in d.items():
            for c,x in xx.items():
                z=x["off"]; n=4+len(x["arms"])
                counts["arms"]+=n; counts["ticks"]+=n*T; counts["rollback"]+=n
                spikes=z.layer("spikes").sum(axis=1)
                baseline.append({"seed":s,"context":c,"anchor":z.anchor,"mesh_sha256":fp(z.layer("mesh")),
                    "spike_counts":[int(v) for v in spikes],
                    "partial_spike_ticks":int(np.count_nonzero((spikes>0)&(spikes<N))),
                    "ready_counts":[[ready_count(z.pre_refr[t],z.pre_energy[t],i) for i in range(4)] for t in range(T)],
                    "mesh_reference_effect":[rms(t.layer("mesh")[:-2]-z.layer("mesh")[:-2]) for t in x["refs"]]})
    independent=(len({r["anchor"] for r in baseline})==12 and
                 all(len({r["mesh_sha256"] for r in baseline if r["context"]==c})==12 for c in CONTEXTS))
    heterogeneous=all(r["partial_spike_ticks"]>=2 and any(len(set(v))>1 for v in r["ready_counts"]) for r in baseline)
    for mode in ("E","F"):
        for c in CONTEXTS:
            need(policy["contexts"][c][mode]["joint"][0]!=policy["contexts"][c][mode]["joint"][1],"distinct joint policy")
    qualifications={}
    for m in ("E","F"):
        pair=independent and heterogeneous and all(x[c][m]["pair_qualified"] for x in stages.values() for c in CONTEXTS)
        contextual=pair and all(x[c][m]["context_qualified"] for x in stages.values() for c in CONTEXTS)
        qualifications[m]={"fixture_pair":bool(pair),"fixture_context":bool(contextual)}
    # Superiority needs all held/cal matched budgets; no claiming savings from abstention.
    comparisons={}
    for stage_name in ("cal","hold"):
        for c in CONTEXTS:
            vals={}
            for m in ("E","F"):
                rr=stages[stage_name][c][m]["joint"]
                vals[m]=float(np.mean([r["own"] for r in rr])) if all(r["matched_budget"] and
                    all(v is not None for v in r["own"]) for r in rr) else None
            comparisons[stage_name+":"+c]=vals
    advantage=qualifications["E"]["fixture_context"] and all(v["E"] is not None and v["F"] is not None
                     and v["F"]>EPS and v["E"]<=.95*v["F"] for v in comparisons.values())
    return {"counts":counts,"baselines":baseline,"independent":bool(independent),"heterogeneous":bool(heterogeneous),
            "qualification":qualifications,"event_vs_fixed":comparisons,"event_advantage":bool(advantage),
            "source_semantic_authority":False,"runtime_promotion":False}


def collect(factory,seeds,policy=None):
    tape={}
    for seed in seeds:
        p=factory(seed); rr={}
        for c in CONTEXTS:
            keys=sorted(BY_KEY) if policy is None else hold_keys(policy,c)
            rr[c]={"off":p.run(c,None).record(),"repeat":p.run(c,None).record(),
                   "refs":{r:p.run(c,reference(c,r)).record() for r in ROLES},
                   "arms":{k:p.run(c,BY_KEY[k]).record() for k in keys}}
        tape[str(seed)]=rr
    return tape


def experiment(factory,scope):
    fit=collect(factory,FIT)
    f=decode_stage(fit,FIT)
    policy=freeze(f); frozen_policy_sha=pin(policy)
    cal=collect(factory,CAL,policy); held=collect(factory,HOLD,policy)
    tape={"fit":fit,"cal":cal,"hold":held}
    report={"scope":scope,"tape":tape,"policy":policy,"policy_sha256":frozen_policy_sha}
    report.update(recompute(report,fit_decoded=f))
    report["sha256"]=pin(report)
    return report


def recompute(report,fit_decoded=None):
    need(set(report["tape"])=={"fit","cal","hold"},"complete stages")
    tape=report["tape"]; f=decode_stage(tape["fit"],FIT) if fit_decoded is None else fit_decoded
    p=freeze(f)
    need(pin(p)==report["policy_sha256"]==pin(report["policy"]),"FIT-only policy pin")
    c=decode_stage(tape["cal"],CAL,p); h=decode_stage(tape["hold"],HOLD,p)
    stages={"fit":stage(f,FIT,p),"cal":stage(c,CAL,p),"hold":stage(h,HOLD,p)}
    return {"stages":stages,"result":summarize(stages,p,(f,c,h))}


def verify(report):
    need(report["sha256"]==pin({k:v for k,v in report.items() if k!="sha256"}),"report SHA")
    r=recompute(report)
    need(pin(r)==pin({"stages":report["stages"],"result":report["result"]}),"recomputed report")
    return r
