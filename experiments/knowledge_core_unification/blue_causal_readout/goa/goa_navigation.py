"""Read-only GOA seam atop NKB-1; no new HKB, facts, tokens or policy writes."""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from ziwago.memory.native_knowledge_core import digest
from ziwago.memory.native_knowledge_port import lanes

def seal(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def lid(l):
    return (l.record,l.kind,l.index,digest(l.values))

def delivery_id(row):
    return (row["record"],row["kind"],row["tile"],row["geometry"])

@dataclass(frozen=True)
class Probe:
    operation: str
    zone: int
    selected: tuple
    matched: tuple
    prior: str

class Navigator:
    """Only for exclusive native knowledge session; caller pins physical rollback.
    No extra physical step in this class. Candidate choice is an observation,
    never a fact assertion, and cannot authorize learning or a decoder answer.
    """
    def __init__(self,owner,session,prior_index=-1):
        if session.owner is not owner or not session.windows or session.ambiguous:
            raise ValueError("foreign, absent or nonlinear prior")
        if type(prior_index) is not int or not -len(session.windows)<=prior_index<len(session.windows):raise ValueError('prior index')
        self.s=session;self.owner=owner;self.index=prior_index%len(session.windows)
        self.bank=session.core;self.source=session.source.fingerprint
        self.window_count=len(session.windows);self.max_gain=session.max_gain
        if not math.isfinite(self.max_gain) or not 0<self.max_gain<=1:raise ValueError('invalid gain cap')
        self.bank_sha=self.bank.fingerprint()
        if self.bank_sha!=session.core_before:raise ValueError("HKB changed")
        self.prior=session.windows[self.index];self.sha=seal(self.prior)
        self.pos=self.prior["position"];self.end=self.prior["start"]+self.prior["ticks"]
        if not self.prior["frames"] or not self.prior["resonances"]:
            raise ValueError("no qualified prior evidence")
        if tuple(f["tick"] for f in self.prior["frames"])!=tuple(range(self.prior["start"]+1,self.end+1)):
            raise ValueError("noncontinuous prior")
        self.closed=False;self._issued=None

    def _guard(self):
        if self.closed or self.s.owner is not self.owner or self.s.source.fingerprint!=self.source:
            raise ValueError("foreign or closed route")
        if (self.s.ambiguous or self.s.core is not self.bank or self.s.core_before!=self.bank_sha
            or len(self.s.windows)!=self.window_count or self.s.max_gain!=self.max_gain
            or self.bank.fingerprint()!=self.bank_sha or seal(self.s.windows[self.index])!=self.sha):
            raise ValueError("stale bank or prior")

    def plan(self,operation,max_lanes=1):
        self._guard()
        if self._issued is not None:raise ValueError("one-shot plan")
        if operation not in {"fact","role","trajectory"} or type(max_lanes) is not int or not 1<=max_lanes<=2:
            raise ValueError("invalid operation or budget")
        # No externally selected record, role, target or trajectory.
        r=sorted(self.prior["resonances"],key=lambda x:(-x["score"]*x["weight"],x["record"]))[0]
        if r["score"]<=0 or r["zone"] not in self.prior["active"]:return None
        page=next((p for p in self.bank.pages if p.key==r["record"] and p.zone==r["zone"]),None)
        if page is None:return None
        z=r["zone"];w=self.prior["weights"][self.prior["active"].index(z)]
        pool=lanes(self.bank.layout,page.payload,page.key,min(1.,w*max(0.,r["score"])))
        seen={delivery_id(d) for d in self.prior["deliveries"] if d["zone"]==z and d["dose"]>0}
        available=[l for l in pool if lid(l) not in seen]
        if operation=="role":
            role=("object","relation","context")[min(range(3),key=lambda i:(r["fields"][i],i))]
            key=lambda l:(role not in l.kind,l.kind,l.index)
        elif operation=="trajectory":
            key=lambda l:("×" not in l.kind,l.kind,l.index)
        else:
            key=lambda l:("×" in l.kind,l.kind,l.index)
        n=2 if operation=="trajectory" else max_lanes
        items=sorted(available,key=key)
        if n>max_lanes or len(items)<2*n:return None
        chosen=tuple(items[:n]);control=tuple(items[-n:])
        self._issued=Probe(operation,z,chosen,control,self.sha)
        return self._issued

    def verify(self,p,rows,frames,*,control=False):
        # rows/frames must originate from local native port capture. Schema and
        # hash consistency do not authenticate caller-supplied payload/routing.
        self._guard()
        if p is not self._issued or p.prior!=self.sha:raise ValueError("foreign probe")
        self.closed=True
        selected=p.matched if control else p.selected
        # The adapter is one-shot. Must receive exactly the scheduled lanes,
        # chronological actual unique zone-tick, in later contiguous frames.
        if len(rows)!=len(selected) or not frames:return False
        frame_by={f["tick"]:f for f in frames}
        if tuple(frame_by)!=tuple(range(self.end+1,self.end+1+len(frames))) or len(frame_by)!=len(frames):
            return False
        ticks=[d["tick"] for d in rows]
        if ticks!=sorted(set(ticks)):return False
        for d,l in zip(rows,selected):
            f=frame_by.get(d["tick"])
            if (f is None or d["zone"]!=p.zone or p.zone not in f["active"] or delivery_id(d)!=lid(l)
                or not math.isfinite(d["dose"]) or d["dose"]<=0 or d["base"]==d["afferent"]
                or not math.isfinite(d["base_norm"]) or d["base_norm"]<=0
                or d["dose"]>self.max_gain*d["base_norm"]+1e-10
                or not all(f.get(k) for k in ("spikes","mesh","final_source"))):
                return False
        return True

def matched_cost(a,b,*,rtol=.05):
    """External physical receipts are a trust boundary.
    Compare only after both probes were verified with actual local capture.
    Parent is the exact pre-read state digest; owner is a stable owner identifier.
    This checks delivery/work parity, not a causal or physiological proof."""
    if not math.isfinite(rtol) or not 0<=rtol<=.1:raise ValueError("dose tolerance")
    for k in ("parent","owner","source","bank","prior"):
        if not isinstance(a.get(k),str) or not a[k] or a[k]!=b.get(k):return False
    if any(type(q.get("operator_calls"))is not int or q["operator_calls"]<0 for q in (a,b)) or a["operator_calls"]!=b.get("operator_calls"):return False
    if any(type(q.get("ticks"))is not int or q["ticks"]<1 for q in (a,b)) or a["ticks"]!=b.get("ticks"):return False
    if len(a["frames"])!=a["ticks"] or len(b["frames"])!=b["ticks"]:return False
    if len(a["rows"])!=len(b["rows"]) or not a["rows"]:return False
    for q in (a,b):
        ticks=[x.get("tick")for x in q["frames"]]
        if any(type(t)is not int or t<0 for t in ticks) or ticks!=list(range(ticks[0],ticks[0]+len(ticks))):return False
        pairs=[(x.get("tick"),x.get("zone"))for x in q["rows"]]
        if any(type(t)is not int or t not in ticks or type(z)is not int or z<0 for t,z in pairs) or len(set(pairs))!=len(pairs):return False
    if tuple(x["tick"] for x in a["frames"])!=tuple(x["tick"] for x in b["frames"]):return False
    for x,y in zip(a["rows"],b["rows"]):
        if (x["tick"],x["zone"])!=(y["tick"],y["zone"]):return False
        da,db=x["dose"],y["dose"]
        if not all(math.isfinite(z) and z>0 for z in (da,db)):return False
        if abs(da-db)>rtol*max(da,db):return False
    return True

