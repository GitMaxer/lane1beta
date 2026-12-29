"""Detached raw-source role compiler for the separately pinned Python KnowledgeCore.

No hidden response token, native owner, or grammar oracle enters ask().
Source witness groups are declared provenance; this is not cryptographic authority.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from copy import deepcopy
from collections import defaultdict
import json
import numpy as np
from knowledge_core import KnowledgeCore, Evidence, Cue

def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
def digest(x):
    return sha256(canonical(x).encode("utf-8")).hexdigest()
def name(x):
    if type(x) is not str or not x or len(x.encode("utf-8")) > 256:
        raise ValueError("identity")
    return x
def rawtext(x):
    if type(x) is not str or not x or len(x.encode("utf-8")) > 4096:
        raise ValueError("raw text")
    return x
def minimal_edit(a,b):
    i=0
    while i<min(len(a),len(b)) and a[i]==b[i]:i+=1
    j=0
    while j<min(len(a)-i,len(b)-i) and a[-1-j]==b[-1-j]:j+=1
    return (a[i:len(a)-j],b[i:len(b)-j],a[i-1] if i else "^",a[len(a)-j] if j else "$")
def inverse(s,d):
    old,new,left,right=d
    for i in range(len(s)-len(new)+1):
        if s[i:i+len(new)]!=new:continue
        if (s[i-1] if i else "^")!=left or (s[i+len(new)] if i+len(new)<len(s) else "$")!=right:continue
        yield s[:i]+old+s[i+len(new):]
@dataclass(frozen=True)
class Source:
    event: str
    witness: str
    group: str
    subject: str
    kind: str
    revision: int
    operation: str
    payload: dict

class RawRoleCore:
    def __init__(self,roles=("actor#0","actor#1","object#0","attribute#0","location#0"),max_sources=4096):
        self.roles=tuple(roles)
        if not 2<=len(self.roles)<=16 or len(set(self.roles))!=len(self.roles) or type(max_sources)is not int or not 1<=max_sources<=100000:raise ValueError("schema")
        for r in self.roles:name(r)
        self.max_sources=max_sources
        self._events={};self._latest={};self._history={};self._paths=[];self._anchors={};self.epoch=0;self._projection_cache=None
    def add_anchor(self,identity,vector):
        identity=name(identity);v=np.asarray(vector,dtype=np.float64)
        if v.shape!=(64,) or not np.isfinite(v).all() or not np.any(v):raise ValueError("anchor")
        v=v/np.max(np.abs(v));v=v/np.linalg.norm(v)
        raw=tuple(map(float,v))
        if identity in self._anchors:
            if self._anchors[identity]!=raw:raise ValueError("immutable anchor conflict")
            return
        if len(self._anchors)>=65536:raise ValueError("anchor cap")
        self._anchors[identity]=raw;self.epoch+=1
    def _check(self,s):
        if not isinstance(s,Source):raise TypeError("source receipt")
        for x in (s.event,s.witness,s.group,s.subject,s.kind):name(x)
        if s.kind not in ("ground","chart","fact","query") or s.operation not in ("append","replace","retract") or type(s.revision)is not int or s.revision<0 or type(s.payload)is not dict:raise ValueError("source schema")
        if s.operation=="retract":
            if s.payload:raise ValueError("retract payload")
            return
        p=s.payload
        fields={"ground":{"literal","anchor","kind"},"chart":{"raw","form","slots","destination","polarity","stage","spans"},"fact":{"raw","scope","spans"},"query":{"raw","spans"}}[s.kind]
        if set(p)!=fields:raise ValueError("source payload fields")
        if s.kind=="ground":
            rawtext(p["literal"]);name(p["anchor"])
            if p["kind"] not in ("identity","context") or p["anchor"] not in self._anchors:raise ValueError("ground kind")
        else:
            rawtext(p["raw"])
            if type(p["spans"]) is not list:raise ValueError("source spans")
            last=0;data=p["raw"].encode()
            for x in p["spans"]:
                if type(x)is not dict or set(x)!={"literal","byte_start","byte_end","anchor","kind"}:raise ValueError("span schema")
                a,b=x["byte_start"],x["byte_end"]
                if type(a)is not int or type(b)is not int or not last<=a<b<=len(data) or data[a:b].decode()!=x["literal"] or x["anchor"] not in self._anchors or x["kind"] not in ("identity","context"):raise ValueError("source byte span")
                last=b
        if s.kind=="fact":name(p["scope"])
        if s.kind=="chart":
            if p["form"] not in ("fact","query") or p["stage"] not in ("fit","cal","direct") or type(p["polarity"])is not int or p["polarity"] not in (-1,1):raise ValueError("chart kind")
            if type(p["slots"])is not list or not p["slots"] or len(set(p["slots"]))!=len(p["slots"]) or any(x not in self.roles+("context",) for x in p["slots"]):raise ValueError("chart slots")
            if p["form"]=="fact":
                if set(p["slots"])!=set(self.roles)|{"context"} or p["destination"] is not None:raise ValueError("fact chart")
            elif p["destination"] not in self.roles or p["destination"] in p["slots"] or not any(x in self.roles for x in p["slots"]):raise ValueError("query chart")
    def apply(self,s):
        self._check(s);p=deepcopy(s.payload)
        s=Source(s.event,s.witness,s.group,s.subject,s.kind,s.revision,s.operation,p)
        if s.event in self._events:
            if self._events[s.event]!=s:raise ValueError("event conflict")
            return False
        wk=s.witness
        prior=self._latest.get(wk)
        if len(self._events)>=self.max_sources:raise ValueError("history cap")
        if s.operation=="append":
            if prior is not None or s.revision!=0:raise ValueError("append conflict")
        elif prior is None or prior.operation=="retract" or s.revision!=prior.revision+1 or (s.kind,s.subject,s.group)!=(prior.kind,prior.subject,prior.group):raise ValueError("stale/foreign source")
        self._events[s.event]=s;self._latest[wk]=s;self._history[wk,s.revision]=s;self.epoch+=1
        return True
    def _active(self,kind):return [s for s in self._latest.values() if s.kind==kind and s.operation!="retract"]
    def _current(self,event):
        s=self._events.get(event)
        return s if s is not None and self._latest.get(s.witness)==s and s.operation!="retract" else None
    def _refs(self,rows):return tuple(sorted((s.event,s.witness,s.group,s.revision) for s in rows))
    def spans(self,raw):
        rawtext(raw);out=[]
        literals=defaultdict(list)
        for s in self._active("ground"):literals[s.payload["literal"]].append(s)
        for lit,rows in literals.items():
            pos=0
            while True:
                i=raw.find(lit,pos)
                if i<0:break
                pos=i+len(lit)
                if i and raw[i-1].isalnum() or pos<len(raw) and raw[pos].isalnum():continue
                ids={(r.payload["anchor"],r.payload["kind"]) for r in rows}
                if len(ids)!=1:return "ambiguous",()
                if len({r.group for r in rows})<2:return "insufficient_grounding",()
                anchor,kind=next(iter(ids));out.append(dict(literal=lit,start=i,end=pos,byte_start=len(raw[:i].encode()),byte_end=len(raw[:pos].encode()),anchor=anchor,kind=kind,refs=self._refs(rows)))
        out.sort(key=lambda x:(x["start"],-x["end"]));clean=[]
        for x in out:
            if clean and clean[-1]["end"]>x["start"]:
                q=clean[-1]
                if x["end"]<=q["end"] and (x["anchor"],x["kind"])==(q["anchor"],q["kind"]):continue
                return "ambiguous",()
            if raw.encode()[x["byte_start"]:x["byte_end"]].decode()!=x["literal"]:raise AssertionError("byte provenance")
            clean.append(x)
        return "ok",tuple(clean)
    def signature(self,raw,spans):
        out=[];i=0
        for s in spans:
            out.extend((raw[i:s["start"]],"#" if s["kind"]=="context" else "@"));i=s["end"]
        return "".join(out)+raw[i:]
    def _span_match(self,expected,sp):
        return expected==[{k:x[k] for k in ("literal","byte_start","byte_end","anchor","kind")} for x in sp]
    def _bound_chart(self,s):
        p=s.payload;status,sp=self.spans(p["raw"])
        if status!="ok" or len(sp)!=len(p["slots"]) or not self._span_match(p["spans"],sp):return None
        if any((x["kind"]=="context")!=(slot=="context") for x,slot in zip(sp,p["slots"])):return None
        return (self.signature(p["raw"],sp),tuple(p["slots"]),p["destination"],p["polarity"],p["form"],p["stage"],sp)
    def register_path(self,events):
        """Actual ordered chart source observations, not synthetic text edit traces."""
        if type(events)is not tuple or len(events) not in (2,3) or len(set(events))!=len(events) or len(self._paths)>=1024:raise ValueError("path")
        ss=[self._current(x) for x in events]
        if any(s is None or s.kind!="chart" for s in ss):raise ValueError("path source")
        bs=[self._bound_chart(s) for s in ss]
        if any(x is None for x in bs) or any(x[1:6]!=bs[0][1:6] for x in bs):raise ValueError("path role/polarity")
        if bs[0][5] not in ("fit","cal"):raise ValueError("path stage")
        if any(a[0]==b[0] for a,b in zip(bs,bs[1:])):raise ValueError("identity edit")
        # Paired evidence must not change which actual opaque entity occupies each typed slot.
        expected=tuple((slot,sp["anchor"]) for slot,sp in zip(bs[0][1],bs[0][6]))
        if any(tuple((slot,sp["anchor"]) for slot,sp in zip(x[1],x[6]))!=expected for x in bs):raise ValueError("entity changed")
        if events in self._paths:return False
        self._paths.append(events);self.epoch+=1;return True
    def _paths_current(self):
        out=[]
        for refs in self._paths:
            ss=[self._current(x) for x in refs]
            if any(s is None for s in ss):continue
            bs=[self._bound_chart(s) for s in ss]
            if any(b is None for b in bs) or any(x[1:6]!=bs[0][1:6] for x in bs):continue
            expected=tuple((slot,sp["anchor"]) for slot,sp in zip(bs[0][1],bs[0][6]))
            if any(tuple((slot,sp["anchor"]) for slot,sp in zip(x[1],x[6]))!=expected for x in bs):continue
            out.append((bs,ss,tuple(minimal_edit(a[0],b[0]) for a,b in zip(bs,bs[1:]))))
        return out
    def _rules(self,form,polarity):
        paths=[p for p in self._paths_current() if p[0][0][3:5]==(polarity,form)]
        singles=defaultdict(list)
        for bs,ss,ds in paths:
            if len(ds)==1 and not any(x in ds[0][0]+ds[0][1] for x in "@#"):singles[ds[0]].append((bs,ss))
        def qualified(rows):
            fit=[z for z in rows if z[0][0][5]=="fit"];cal=[z for z in rows if z[0][0][5]=="cal"]
            g=lambda rr:{s.group for z in rr for s in z[1]}
            return len({z[0][0][0] for z in fit})>=2 and len({z[0][0][0] for z in cal})>=2 and len(g(fit))>=2 and len(g(cal))>=2 and not(g(fit)&g(cal))
        rules={d:self._refs([s for _,ss in rows for s in ss]) for d,rows in singles.items() if qualified(rows)}
        closure={}
        for a in rules:
            for b in rules:
                if a==b:continue
                k=tuple(sorted((a,b)))
                if k in closure:continue
                pairs=[]
                for bs,ss,ds in paths:
                    if ds!=(a,b):continue
                    other=next(((cs,tt) for cs,tt,es in paths if es==(b,a) and cs[0][0]==bs[0][0] and cs[-1][0]==bs[-1][0] and cs[0][5]==bs[0][5]),None)
                    if other:pairs.append((bs,ss+other[1]))
                if qualified(pairs):closure[k]=self._refs([s for _,ss in pairs for s in ss])
        return rules,closure
    def _exact(self,signature,form):
        rows=[]
        for s in self._active("chart"):
            b=self._bound_chart(s)
            if b and b[0]==signature and b[4]==form:rows.append((b,s))
        variants={b[1:4] for b,s in rows}
        if len(variants)>1:return "conflict",None,()
        if len({s.group for b,s in rows})<2:return "unknown",next(iter(variants),None),self._refs([s for b,s in rows])
        return "ok",next(iter(variants)),self._refs([s for b,s in rows])
    def classify(self,raw,form,edit_depth=2):
        status,sp=self.spans(raw)
        if status!="ok":return status,None,(),sp
        sig=self.signature(raw,sp);state,variant,refs=self._exact(sig,form)
        if state!="unknown" or edit_depth==0:return state,variant,refs,sp
        hits=[]
        for polarity in (-1,1):
            rules,closure=self._rules(form,polarity)
            for a,ar in rules.items():
                for mid in inverse(sig,a):
                    st,v,rr=self._exact(mid,form)
                    if st=="ok" and v[2]==polarity:hits.append((v,rr+ar))
                    if edit_depth==2:
                        for b,br in rules.items():
                            cr=closure.get(tuple(sorted((a,b))))
                            if not cr:continue
                            for q in inverse(mid,b):
                                st,v,rr=self._exact(q,form)
                                if st=="ok" and v[2]==polarity:hits.append((v,rr+ar+br+cr))
        choices={v for v,r in hits}
        if variant is not None and choices and variant not in choices:return "conflict",None,refs,sp
        if len(choices)>1:return "conflict",None,(),sp
        if len(choices)==1:
            v=next(iter(choices));return "conditional_chart",v,tuple(sorted(set(r for x,rs in hits for r in rs))),sp
        return state,variant,refs,sp
    def _bind(self,raw,form,edit_depth=2):
        st,v,refs,sp=self.classify(raw,form,edit_depth)
        if st not in ("ok","conditional_chart") or v is None or len(v[0])!=len(sp):return st,None,refs,sp
        slots,dest,pol=v
        if any((x["kind"]=="context")!=(slot=="context") for x,slot in zip(sp,slots)):return "no_authority",None,refs,sp
        return st,({k:x["anchor"] for k,x in zip(slots,sp)},dest,pol),refs,sp
    def _project(self):
        # Ephemeral current projection into actual root KnowledgeCore. Root
        # row revisions are projection-local; original source rev remains in returned proof.
        if self._projection_cache is not None and self._projection_cache[0]==self.epoch:return self._projection_cache[1]
        k=KnowledgeCore(self.roles,max_events=self.max_sources);bad=set();refs={};rows=[]
        for a,v in self._anchors.items():k.add_anchor(a,v)
        for s in self._active("fact"):
            p=s.payload;st,b,chart,sp=self._bind(p["raw"],"fact")
            if b is None or b[0].get("context")!=p["scope"] or not self._span_match(p["spans"],sp):
                bad.add(p["scope"]);continue
            slots,_,pol=b;ordered=tuple((r,slots[r]) for r in self.roles)
            k.observe(Evidence(p["scope"],s.event,s.subject,s.witness,s.group,-1,"append",ordered,pol))
            refs[s.event]=(s.event,s.witness,s.group,s.revision,p["raw"],chart,tuple(x["refs"] for x in sp))
            rows.append((s,p["scope"],ordered,pol))
        out=(k,bad,refs,rows);self._projection_cache=(self.epoch,out);return out
    def ask(self,query_id,raw,edit_depth=2):
        name(query_id);rawtext(raw)
        if edit_depth not in (0,1,2):raise ValueError("depth")
        base=dict(schema="raw-role-query-v2",query_id=query_id,raw=raw,epoch=self.epoch,status="unknown",identity=None,occurrences=(),source_proof=(),chart_proof=(),grounding_proof=(),query_proof=(),direction=(),execution_permitted=False)
        qr=[s for s in self._active("query") if s.subject==query_id]
        texts={s.payload["raw"] for s in qr}
        if len(texts)>1:return dict(base,status="conflict")
        if texts!={raw} or len({s.group for s in qr})<2:return dict(base,status="no_authority")
        state,b,chart,sp=self._bind(raw,"query",edit_depth)
        base.update(chart_status=state,chart_proof=chart,query_proof=self._refs(qr),grounding_proof=tuple(x["refs"] for x in sp))
        if any(not self._span_match(s.payload["spans"],sp) for s in qr):return dict(base,status="conflict" if sp else state)
        if b is None:return dict(base,status=state)
        slots,target,pol=b;scope=slots.get("context")
        if scope is None:return dict(base,status="unknown_scope")
        k,bad,refs,rows=self._project()
        if scope in bad:return dict(base,status="insufficient_evidence")
        q={r:v for r,v in slots.items() if r!="context"}
        relevant=[z for z in rows if z[1]==scope and all(dict(z[2]).get(r)==v for r,v in q.items())]
        # A conflicting active weak source cannot vanish from positive authority.
        for a in relevant:
            for b0 in relevant:
                if a[2]==b0[2] and a[3]!=b0[3]:return dict(base,status="conflict")
        # Whole-occurrence disagreement also quarantines; do not merge coordinates.
        by=defaultdict(list)
        for z in rows:
            if z[1]==scope:by[z[0].subject].append(z)
        if any(len({(z[2],z[3]) for z in rr})>1 and any(z in relevant for z in rr) for rr in by.values()):return dict(base,status="conflict")
        cues=[]
        # Derived IDs bind each genuine raw query observation + slot; no newly
        # minted independent groups, no target IDs in cue registration.
        for r,v in sorted(q.items()):
            w=[]
            for s in qr:
                eid=digest([s.event,s.revision,r,query_id])
                k.observe_cue(scope,query_id,r,v,eid,s.group);w.append((eid,s.group))
            cues.append(Cue(r,v,tuple(w),query_id))
        if pol==-1:
            # Existing root API answers positive retrieval only. Use its actual
            # current qualified whole-row authority for negative evidence,
            # without giving a positive expression direction.
            _,_,_,auth,_=k._scope(scope)
            neg=[(o,z) for o,z in auth.items() if z[1]==-1 and all(dict(z[0]).get(r)==v for r,v in q.items())]
            ids={dict(z[0])[target] for o,z in neg}
            if not neg:return dict(base,status="unknown")
            weak={dict(z[2])[target] for z in relevant if z[3]==-1 and z[0].subject not in auth}
            if weak-ids:return dict(base,status="insufficient_evidence")
            proof=tuple((o,tuple(refs[r[3]] for r in z[2])) for o,z in neg)
            return dict(base,status="observed_negative" if len(ids)==1 else "ambiguous",identity=next(iter(ids)) if len(ids)==1 else None,occurrences=tuple(o for o,z in neg),source_proof=proof)
        ans=k.query(scope,tuple(cues),target)
        proof=tuple((o,tuple(refs[r[3]] for r in rr)) for o,rr in ans.proof)
        return dict(base,status=ans.status,identity=ans.identity,occurrences=ans.occurrences,source_proof=proof,direction=ans.direction,execution_permitted=False)
    def validate(self,receipt):
        if type(receipt)is not dict or receipt.get("schema")!="raw-role-query-v2" or receipt.get("epoch")!=self.epoch:return False
        if receipt.get("status") not in ("observed","observed_negative"):return False
        try:return canonical(receipt)==canonical(self.ask(receipt["query_id"],receipt["raw"]))
        except (ValueError,TypeError,KeyError):return False
