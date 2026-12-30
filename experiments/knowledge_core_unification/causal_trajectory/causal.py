"""RFC22: bounded, matched, read-only experimental causal operator bank."""
from dataclasses import dataclass
import hashlib
import json
import numpy as np

FIT=(2201,2203,2207,2213)
CAL=(2221,2227,2237,2239)
HOLD=(2243,2251,2267,2269)
ROLES=("A","B")
DIM=4
DOSE=.24
PROBE=.12
RIDGE=.02
NEAR=1e-8
PROTECTED=.10
ARMS=("off","repeat","candidate","sham","wrong","reference")


def need(ok,msg):
    if not ok: raise ValueError(msg)


def pin(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def frozen(x,shape=None):
    a=np.asarray(x,dtype="<f8")
    need(a.size>0 and a.size<=32768 and np.isfinite(a).all() and np.max(np.abs(a))<=1e6,"bounded finite observation")
    if shape is not None: need(a.shape==shape,"shape")
    # Canonicalize signed zero for physical identity.
    a=np.ascontiguousarray(np.where(a==0,0.,a),dtype="<f8")
    return np.frombuffer(a.tobytes(),dtype="<f8").reshape(a.shape)


def fingerprint(x):
    a=frozen(x)
    return hashlib.sha256(json.dumps(a.shape).encode()+b"\0"+a.tobytes()).hexdigest()


def replay_audit(parts):
    """Map named splits -> (id, physical trajectory) pairs, never use source labels as identity."""
    need(2<=len(parts)<=3 and sum(map(len,parts.values()))<=256,"bounded splits")
    ids=set(); data={}
    for split,rows in parts.items():
        need(rows,"empty split")
        data[split]=[]
        for key,x in rows:
            need(key not in ids,"duplicate receipt id")
            ids.add(key); a=frozen(x)
            data[split].append((key,a,fingerprint(a)))
    need(len({a.shape for rows in data.values() for _,a,_ in rows})==1,"mixed coordinate shape")
    result={}
    labels=list(data)
    for i,left in enumerate(labels):
        for right in labels[i+1:]:
            exact=[]; near=[]; initial=[]
            for key,a,h in data[right]:
                matches=[k for k,b,g in data[left] if h==g]
                close=[k for k,b,g in data[left] if h!=g and np.max(np.abs(a-b))<=NEAR]
                starts=[k for k,b,g in data[left] if np.array_equal(a[0],b[0])]
                if matches: exact.append([key,matches])
                if close: near.append([key,close])
                if starts: initial.append([key,starts])
            result[left+"->"+right]={"right_count":len(data[right]),"exact":exact,"near":near,
                                      "shared_initial_count":len(initial)}
    return {"independent":not any(r["exact"] or r["near"] for r in result.values()),
            "unique_per_split":{k:len({h for _,_,h in v}) for k,v in data.items()},"comparisons":result}


def bounded(x):
    a=frozen(x,(DIM,)); n=np.linalg.norm(a)
    return frozen(a*min(1.,DOSE/max(n,1e-30)),(DIM,))


def rms(a,b):
    return float(np.sqrt(np.mean((a-b)**2)))


def ispin(s):
    return type(s) is str and len(s)==64 and all(c in "0123456789abcdef" for c in s)


@dataclass(frozen=True,eq=False)
class Trace:
    owner:int
    anchor:str
    restored:str
    end:str
    ticks:tuple
    delta:np.ndarray
    inputs:np.ndarray
    mesh:np.ndarray

    def __post_init__(self):
        need(type(self.owner) is int and all(ispin(x) for x in (self.anchor,self.restored,self.end)),"owner pins")
        need(self.anchor==self.restored,"owner rollback mismatch")
        need(type(self.ticks) is tuple and len(self.ticks)==3 and all(type(t) is int and t>0 for t in self.ticks)
             and self.ticks==tuple(range(self.ticks[0],self.ticks[0]+3)),"physical ticks")
        d=frozen(self.delta,(DIM,)); x=frozen(self.inputs,(3,8)); m=frozen(self.mesh)
        need(m.ndim==2 and m.shape[0]==3 and 1<=m.shape[1]<=4096,"physical mesh")
        need(np.linalg.norm(d)<=DOSE+1e-12,"dose")
        for k,v in (("delta",d),("inputs",x),("mesh",m)):object.__setattr__(self,k,v)

    def record(self):
        return {"owner":self.owner,"anchor":self.anchor,"restored":self.restored,"end":self.end,
                "ticks":list(self.ticks),"delta":self.delta.tolist(),"inputs":self.inputs.tolist(),
                "mesh":self.mesh.tolist(),"physical_sha256":fingerprint(self.mesh)}


def match(off,arm,dose):
    need(type(off) is Trace and type(arm) is Trace,"traces")
    need(off.owner==arm.owner and off.anchor==arm.anchor and off.ticks==arm.ticks
         and off.mesh.shape==arm.mesh.shape,"unmatched intervention")
    need(np.array_equal(arm.delta,frozen(dose,(DIM,))),"dose receipt")
    x=off.inputs.copy();x[0,:DIM]+=dose
    # Actual router inputs are float32 in native execution.
    need(np.allclose(arm.inputs,x,rtol=0,atol=6e-8),"router input mismatch")


def same_repeat(off,repeat):
    match(off,repeat,np.zeros(DIM))
    need(off.end==repeat.end and np.array_equal(off.inputs,repeat.inputs)
         and np.array_equal(off.mesh,repeat.mesh),"nonreproducible OFF")


def fit_bank(fit):
    """Accept only FIT owner records; references are measured outputs, not actuator labels."""
    need(set(fit)==set(FIT),"FIT only")
    jac=[]; targets={r:[] for r in ROLES}; anchors=set()
    for seed,rec in sorted(fit.items()):
        off=rec["off"];need(off.owner==seed and np.all(off.delta==0),"FIT owner/off")
        need(off.anchor not in anchors,"duplicate FIT anchor");anchors.add(off.anchor)
        same_repeat(off,rec["repeat"])
        cols=[]
        for i in range(DIM):
            d=np.eye(DIM)[i]*PROBE
            plus,minus=rec["axes"][i]
            match(off,plus,d);match(off,minus,-d)
            cols.append(((plus.mesh[:2]-minus.mesh[:2])/(2*PROBE)).ravel())
        jac.append(np.stack(cols,axis=1))
        for r in ROLES:
            ref=rec["references"][r];match(off,ref,ref.delta)
            targets[r].append((ref.mesh[:2]-off.mesh[:2]).ravel())
    need(len({j.shape for j in jac})==1,"FIT dimension")
    j=np.mean(jac,axis=0)
    weights={}
    for r in ROLES:
        y=np.mean(targets[r],axis=0)
        weights[r]=bounded(np.linalg.solve(j.T@j+RIDGE*np.eye(DIM),j.T@y))
    return Bank(tuple((r,tuple(float(v) for v in weights[r])) for r in ROLES),tuple(sorted(anchors)),int(np.linalg.matrix_rank(j)))


@dataclass(frozen=True)
class Bank:
    weights:tuple
    fit_anchors:tuple
    rank:int

    def __post_init__(self):
        need(type(self.weights) is tuple and tuple(r for r,_ in self.weights)==ROLES,"bank roles")
        need(type(self.fit_anchors) is tuple and len(self.fit_anchors)==len(FIT)
             and len(set(self.fit_anchors))==len(FIT) and all(ispin(a) for a in self.fit_anchors),"bank FIT anchors")
        need(type(self.rank) is int and 0<=self.rank<=DIM,"response rank")
        for _,v in self.weights:
            need(type(v) is tuple and np.linalg.norm(frozen(v,(DIM,)))<=DOSE+1e-12,"bank dose")

    def delta(self,role):
        need(role in ROLES,"unknown source role")
        return frozen(dict(self.weights)[role],(DIM,))

    def record(self):
        return {"schema":"rfc22-disposable-actuator-v1","weights":dict(self.weights),
                "fit_anchors":self.fit_anchors,"response_rank":self.rank,"runtime_authority":False}


def controls(bank,role):
    d=bank.delta(role); w=bank.delta(ROLES[1-ROLES.index(role)])
    if np.linalg.norm(w)<=1e-12: wrong=np.zeros(DIM)
    else: wrong=w*(np.linalg.norm(d)/np.linalg.norm(w))
    # No substitute sham when wrong source is degenerate; gate rejects.
    return {"off":np.zeros(DIM),"repeat":np.zeros(DIM),"candidate":d,"sham":-d,"wrong":wrong}


def evaluate(bank,groups):
    """No mutation or adaptation; aggregate each role, including all harm cases."""
    need(set(groups) in (set(CAL),set(HOLD)),"CAL or HOLD only")
    rows={r:[] for r in ROLES}; anchors=set()
    for seed,roles in sorted(groups.items()):
        need(set(roles)==set(ROLES),"role panels")
        group_anchor=None
        for role,arms in sorted(roles.items()):
            need(set(arms)==set(ARMS),"complete counterfactual arms")
            off=arms["off"];ref=arms["reference"]
            need(off.owner==seed and off.anchor not in bank.fit_anchors,"held owner")
            if group_anchor is None:group_anchor=off.anchor
            need(off.anchor==group_anchor,"role anchor mismatch")
            doses=controls(bank,role)
            for name,d in doses.items():match(off,arms[name],d)
            match(off,ref,ref.delta);same_repeat(off,arms["repeat"])
            norms={n:float(np.linalg.norm(arms[n].delta)) for n in ("candidate","sham","wrong")}
            errors={n:rms(arms[n].mesh[:2],ref.mesh[:2]) for n in ("off","candidate","sham","wrong")}
            rows[role].append({"seed":seed,"errors":errors,"norms":norms,
                 "protected_drift":rms(arms["candidate"].mesh[2],off.mesh[2]),
                 "source_separation":rms(ref.mesh[:2],roles[ROLES[1-ROLES.index(role)]]["reference"].mesh[:2]),
                 "same_norm":max(norms.values())-min(norms.values())<=1e-10,
                 "off_sha":fingerprint(off.mesh),"ref_sha":fingerprint(ref.mesh)})
        need(group_anchor not in anchors,"duplicate evaluation anchor");anchors.add(group_anchor)
    report={}
    for role,rr in rows.items():
        means={n:float(np.mean([x["errors"][n] for x in rr])) for n in ("off","candidate","sham","wrong")}
        accepted=(all(x["same_norm"] and x["norms"]["candidate"]>1e-12 and
                      x["errors"]["off"]>1e-10 and x["source_separation"]>1e-8 and
                      x["errors"]["candidate"]<=x["errors"]["off"]+1e-12 and
                      x["protected_drift"]<=PROTECTED for x in rr)
                 and means["candidate"]<=.90*means["off"]
                 and means["candidate"]<=.95*min(means["sham"],means["wrong"]))
        report[role]={"accepted":bool(accepted),"mean_rmse":means,"groups":rr}
    return {"accepted":all(v["accepted"] for v in report.values()),"roles":report,"anchors":sorted(anchors)}


def experiment(factory,reference_pulses,*,scope):
    """Trusted evaluator; factory produces disposable owner with run(delta)->Trace."""
    need(set(reference_pulses)==set(ROLES),"references")
    need(all(np.linalg.norm(frozen(v,(DIM,)))<=DOSE+1e-12 for v in reference_pulses.values()),"reference cap")
    fit={}; sets={}; raw={}
    z=np.zeros(DIM)
    for seed in FIT:
        p=factory(seed)
        fit[seed]={"off":p.run(z),"repeat":p.run(z),
                   "axes":[(p.run(np.eye(DIM)[i]*PROBE),p.run(-np.eye(DIM)[i]*PROBE)) for i in range(DIM)],
                   "references":{r:p.run(reference_pulses[r]) for r in ROLES}}
        rec=fit[seed]
        raw[str(seed)]={"off":rec["off"].record(),"repeat":rec["repeat"].record(),
                        "axes":[[a.record(),b.record()] for a,b in rec["axes"]],
                        "references":{r:t.record() for r,t in rec["references"].items()}}
    bank=fit_bank(fit); frozen_pin=pin(bank.record())
    for name,seeds in (("cal",CAL),("hold",HOLD)):
        groups={}
        for seed in seeds:
            p=factory(seed);groups[seed]={}
            for r in ROLES:
                doses=controls(bank,r)|{"reference":reference_pulses[r]}
                groups[seed][r]={n:p.run(d) for n,d in doses.items()}
            raw[str(seed)]={r:{n:t.record() for n,t in a.items()} for r,a in groups[seed].items()}
        sets[name]=groups
    cal=evaluate(bank,sets["cal"]);hold=evaluate(bank,sets["hold"])
    need(frozen_pin==pin(bank.record()),"operator drift")
    audits={}
    for r in ROLES:
        for arm in ("off","reference"):
            def ft(rec):return rec["off"] if arm=="off" else rec["references"][r]
            audits[r+":"+arm]=replay_audit({
                "fit":[(str(s),ft(fit[s]).mesh) for s in FIT],
                **{k:[(str(s),rows[r][arm].mesh) for s,rows in g.items()] for k,g in sets.items()}})
    # A reference for one label must not recycle a physical trajectory from
    # another label in a different split either. Within-split identical OFF
    # is intentional (matched same-owner counterfactual).
    audits["cross-role:reference"]=replay_audit({
        "fit":[(f"{s}:{r}",fit[s]["references"][r].mesh) for s in FIT for r in ROLES],
        **{k:[(f"{s}:{r}",rows[r]["reference"].mesh) for s,rows in g.items() for r in ROLES]
           for k,g in sets.items()}})
    independent=(all(a["independent"] for a in audits.values())
                 and all(all(v==len(FIT) for v in a["unique_per_split"].values())
                         for k,a in audits.items() if k!="cross-role:reference")
                 and not set(cal["anchors"])&set(hold["anchors"]))
    accepted=bool(cal["accepted"] and hold["accepted"] and independent)
    payload=bank.record()|{"status":"qualified-component-candidate" if accepted else "rejected",
                           "bank_sha256":frozen_pin,"evidence_sha256":pin({"cal":cal,"hold":hold,"audits":audits,"raw":raw})}
    return {"scope":scope,"calibration":cal,"held":hold,"physical_replay":audits,
            "independent":independent,"component_consolidation":accepted,"runtime_promotion":False,
            "checkpoint":{"payload":payload,"sha256":pin(payload)},"raw":raw}


def replay_checkpoint(checkpoint,expected_sha,evidence):
    """Detached verification against externally pinned checkpoint and complete tape.
    This is not a trusted signature or a native write/lease authorization.
    """
    need(type(checkpoint) is dict and set(checkpoint)=={"payload","sha256"},"checkpoint envelope")
    p=checkpoint["payload"]
    need(ispin(expected_sha) and pin(p)==checkpoint["sha256"]==expected_sha,"checkpoint SHA")
    need(set(p)=={"schema","weights","fit_anchors","response_rank","runtime_authority","status","bank_sha256","evidence_sha256"}
         and p["schema"]=="rfc22-disposable-actuator-v1" and p["runtime_authority"] is False
         and p["status"] in ("qualified-component-candidate","rejected"),"checkpoint scope")
    need(pin(evidence)==p["evidence_sha256"],"evidence SHA")
    bank=Bank(tuple((r,tuple(p["weights"][r])) for r in ROLES),tuple(p["fit_anchors"]),p["response_rank"])
    need(pin(bank.record())==p["bank_sha256"],"bank SHA")
    return bank
