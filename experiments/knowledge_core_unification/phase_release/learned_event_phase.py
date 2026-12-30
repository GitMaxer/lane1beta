#!/usr/bin/env python3
"""Prospective event-qualified learned phase eligibility; DETACHED ONLY.

Native observed teacher CONTENT/STOP *roles* are used once to learn source-
local recurrent transition evidence. No output IDs, score, source count,
byte onset, task/answer length or token position enters the inference
session. Phase state advances only on a genuine physical event receipt.
The learned scalar suggests optional source persistence, not native EOS.
Known-key transfer only; no native owner, physical update, or answer authority.
"""
from __future__ import annotations
import argparse, collections, gzip, hashlib, json, math, random, re
from dataclasses import dataclass
from pathlib import Path
from prompts import parse
from crossover import Panel
HEX=re.compile(r"[0-9a-f]{64}")
def req(p,m):
    if not p:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(s):return type(s)is str and HEX.fullmatch(s)is not None
@dataclass(frozen=True)
class SourceFrame:
    raw_sha:str
    scope:str
    slot:tuple
    source_sha:str
    span:tuple
    authority:bool=False
def source_frame(prompt,sources,scope,training):
    # Current typed parent source inventory is externally observed. This
    # fixture explicitly only admits the documented single-occurrence scope;
    # the count is a proof boundary, never a phase policy input.
    ps=parse(prompt)
    if len(ps)!=1 or len(sources)!=1:return None
    c=ps[0];r=sources[0]
    if c.role not in ("giver","receiver")or r.get("status")!="QUALIFIED":return None
    req(list(c.key)==r["slot"]and [c.start,c.end]==r["span"]and digest(r["source"]),"exact current typed literal source")
    req(digest(r.get("direction")),"actual observed direction receipt")
    if training:req(r["direction"]==r["source"],"exact teacher source geometry")
    if not training:
        req(type(r.get("row"))is int and r["row"]>=0 and r.get("trace")=="unique"and float(r.get("resonance",0))>=.99999,"actual current CA3 source read")
    return SourceFrame(sha(prompt.encode()),scope,tuple(r["slot"]),r["source"],tuple(r["span"]))
@dataclass(frozen=True)
class TeacherRole:
    source:SourceFrame
    state:int
    role:str
    wave:int
    wrapper:int
    witness:tuple
class Chart:
    """Bounded local evidence; no vote away contradictory observed roles."""
    def __init__(self,scope):
        self.scope=scope;self.records=collections.defaultdict(list);self.ids=set()
    def observe(self,r):
        req(type(r)is TeacherRole and r.source.scope==self.scope and not r.source.authority and r.role in ("CONTINUE","STOP")and type(r.state)is int and 1<=r.state<=2 and type(r.wave)is int and 1<=r.wave<=24 and r.wrapper in (0,1),"actual scoped teacher role")
        req(type(r.witness)is tuple and 0<len(r.witness)<=4 and r.witness not in self.ids and len(self.ids)<1024,"unique admitted event transition")
        self.ids.add(r.witness);self.records[(r.source.slot,r.source.source_sha,r.state)].append(r)
    def candidate(self,source,state):
        req(type(source)is SourceFrame and source.scope==self.scope and not source.authority,"current source scope")
        rs=self.records.get((source.slot,source.source_sha,state),())
        roles={r.role for r in rs};waves={r.wave for r in rs};forms={r.wrapper for r in rs}
        if len(roles)>1:return dict(status="CONFLICT",proposal=None,retain=None,count=len(rs),execution_permitted=False)
        if len(roles)!=1 or len(waves)<2 or forms!={0,1}:return dict(status="UNKNOWN",proposal=None,retain=None,count=len(rs),execution_permitted=False)
        role=next(iter(roles));positive=sum(r.role=="CONTINUE"for r in rs)
        # Posterior mean on the observed local transitions. The native
        # consumer would have to prove actual physical modulation and retain
        # full-vocabulary competition. This reference grants no execution.
        return dict(status="QUALIFIED",proposal="PERSIST"if role=="CONTINUE"else"RELEASE",retain=(positive+1)/(len(rs)+2),count=len(rs),execution_permitted=False)
@dataclass(frozen=True)
class PhysicalEvent:
    scope:str
    event_id:str
    event:bool
    frames:tuple
    feature_sha:str
    score_available:bool # receipt availability only, never score values
class EventSession:
    """Native callback must provide genuine current receipt, not a bool.
    Archived replay binds exact issued object identity; no claim to authenticate
    arbitrary callers or a live owner. Eventless never advances phase state."""
    def __init__(self,chart,source,issued):
        req(type(chart)is Chart and type(source)is SourceFrame and source.scope==chart.scope and type(issued)is tuple and 1<=len(issued)<=3,"one bounded current phase session")
        req(len({e.event_id for e in issued})==len(issued),"distinct event receipts")
        self.chart=chart;self.source=source;self.issued=issued;self.cursor=0;self.state=0;self.last_tick=-1
    def accept(self,e):
        req(self.cursor<len(self.issued)and e is self.issued[self.cursor] and type(e)is PhysicalEvent and e.scope==self.source.scope,"foreign/stale/copied/replayed receipt")
        req(type(e.event)is bool and type(e.score_available)is bool and digest(e.feature_sha)and type(e.frames)is tuple and len(e.frames)>0 and all(type(x)is int for x in e.frames) and tuple(range(e.frames[0],e.frames[-1]+1))==e.frames and e.frames[0]>self.last_tick,"exact physical frame chronology")
        req(e.event==e.score_available,"native scored availability")
        self.cursor+=1;self.last_tick=e.frames[-1]
        if not e.event:
            return dict(status="UNAVAILABLE",proposal=None,retain=None,count=0,execution_permitted=False)
        self.state+=1
        return self.chart.candidate(self.source,self.state)
def rows_from(root,name,expected_sha):
    p=root/name/"raw.jsonl.gz";raw=gzip.decompress(p.read_bytes())
    req(sha(raw)==expected_sha,"exact authorized native archive")
    log=(root/name/"phase.log").read_bytes()
    req(raw==b"".join(l[len(b"PHASE338 "):]+b"\n"for l in log.splitlines()if l.startswith(b"PHASE338 ")),"exact raw log projection")
    rows=[json.loads(l)for l in raw.splitlines()];req(rows[0]["vocab"]==50257 and rows[0]["source"]["runtime_source_sha256"]=="87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71"and rows[-1]["restored"]and not rows[-1]["installed"],"native source terminal")
    return rows
def eventful_teacher(r):
    req(type(r["event"])is bool and type(r["ticks"])is int,"actual scored receipt metadata")
    req((r["event"]and r["ticks"]>0 and r["pre"]is not None and r["skip"]is None)or (not r["event"]and r["ticks"]==0 and r["pre"]is None and r["skip"]=="no_mesh_winner_event"),"exact teacher event availability")
    return r["event"]
def learn(rows,scope,excluded=None):
    st=rows[0];panel=Panel(st["mode"]);chart=Chart(scope);counts=collections.Counter()
    for w in rows:
        if w["stage"]!="wave":continue
        tasks=panel.schedule(st["seed"],w["wave"])
        req([t.key for t in tasks]==w["tasks"],"fixed observed teacher inventory")
        for i,t in enumerate(tasks):
            frame=source_frame(t.prompt,w["sources"][i],scope,True)
            req(frame is not None,"actual teacher source")
            rs=[r for r in w["records"]if r["task"]==i]
            req([r["pos"]for r in rs]==list(range(len(rs)))and len(rs)in(2,3),"chronology")
            contiguous=eventful_teacher(rs[0])
            for j,r in enumerate(rs[1:],1):
                ev=eventful_teacher(r)
                counts["scheduled"]+=1
                if not contiguous or not ev:
                    counts["unavailable"]+=1;contiguous=False;continue
                role="STOP"if r["target"]==50256 else"CONTINUE" # genuine teacher role, no stored token
                counts[role]+=1
                if frame.slot==excluded:continue
                chart.observe(TeacherRole(frame,j,role,w["wave"],int(t.key.rsplit(".",1)[1]),(w["wave"],i,j)))
    return chart,dict(counts)
def free_receipts(x,scope):
    out=[]
    for j,p in enumerate(x["paths"]):
        req(p["pos"]==j ,"actual event chronology")
        # Validate availability at the archive interface only; pass no
        # target/winner/score values into the phase mechanism.
        status=bool(p["event"] and p.get("eos") is not None and p.get("eos_rank") is not None and p.get("winner") is not None)
        req(status==p["event"],"actual scored availability")
        out.append(PhysicalEvent(scope,f"{x['block']}:{x['key']}:{j}",p["event"],tuple(p["frames"]),p["feature"],status))
    return tuple(out)
def evaluate(rows,scope,chart):
    held=[x for x in rows if x["stage"]=="speech"and x["block"]=="live"and x["key"]!="silence"]
    req(len(held)==16,"full fixed held panel")
    records=[];wrong=0;candidate_correct=0;baseline_correct=0;loo_refuse=0;second_correct=0;second_n=0
    for x in held:
        frame=source_frame(x["prompt"],x["sources"],scope,False)
        req(frame is not None,"current actual held read qualified")
        events=free_receipts(x,scope)
        req(len(events)>0,"recorded held free event")
        sess=EventSession(chart,frame,events)
        first=sess.accept(events[0])
        # Only the detached auditor examines held expected/actual response
        # to assess proposed phase. They never enter chart/session inputs.
        want="PERSIST"if len(x["expected"])==3 else"RELEASE"
        correct=first["proposal"]==want;candidate_correct+=correct;wrong+=first["proposal"] not in (None,want)
        baseline_correct+=want=="RELEASE" # fixed one-source cue release
        loo,_=learn(rows,scope,frame.slot)
        deny=EventSession(loo,frame,events).accept(events[0]);req(deny["proposal"]is None,"held unseen source key abstain");loo_refuse+=1
        next_result=None
        if want=="PERSIST"and len(events)>1 and events[1].event and x["ids"][:2]==x["expected"][:2]:
            # Evaluate second stage only on an authentic correct prefix.
            next_result=sess.accept(events[1]);second_n+=1;second_correct+=next_result["proposal"]=="RELEASE"
        records.append(dict(key=x["key"],source=frame.slot,first=first,audit_expected_phase=want,correct=correct,leave_one_source=deny,next=next_result,actual_full_exact=x["ids"]==x["expected"]and x["finish"]=="learned_eos"))
    return dict(n=len(held),correct=candidate_correct,wrong=wrong,source_count_correct=baseline_correct,leave_one_source_refuse=loo_refuse,second_opportunities=second_n,second_correct=second_correct,records=records)
def fixture(chart,frame,events):
    s=EventSession(chart,frame,events);e=events[0]
    copy=PhysicalEvent(e.scope,e.event_id,e.event,e.frames,e.feature_sha,e.score_available)
    try:s.accept(copy)
    except ValueError:pass
    else:raise AssertionError("copied receipt")
    s.accept(e)
    try:s.accept(e)
    except ValueError:pass
    else:raise AssertionError("replay receipt")
    bad=PhysicalEvent(frame.scope,"missing",False,(1,2),"a"*64,False)
    t=EventSession(chart,frame,(bad,))
    req(t.accept(bad)["status"]=="UNAVAILABLE"and t.state==0,"eventless does not advance")
    return "PASS"
def audit(root,manifest):
    results=[];charts={};frames_by_owner={}
    for name,p in sorted(manifest["jobs"].items()):
        if "raw_sha"not in p:continue
        rows=rows_from(root,name,p["raw_sha"]);scope=p["raw_sha"];chart,train=learn(rows,scope)
        held=[x for x in rows if x["stage"]=="speech"and x["block"]=="live"and x["key"]!="silence"]
        first=held[0];frame=source_frame(first["prompt"],first["sources"],scope,False);events=free_receipts(first,scope)
        res=evaluate(rows,scope,chart)
        res.update(owner=name,source_sha=scope,teacher=train,observed_keys=len(chart.records),fixture=fixture(chart,frame,events),execution_permitted=False)
        # Match owner-aware source evidence against a deliberately unsafe
        # source-key permutation and a global phase-majority baseline. These
        # are detached controls, never supplied to an admitted source scope.
        allframes={x["key"]:source_frame(x["prompt"],x["sources"],scope,False)for x in held}
        canonical={f.slot:f for f in allframes.values()};keys=sorted(canonical)
        wrongkeys=keys.copy();random.Random(rows[0]["seed"]+778).shuffle(wrongkeys)
        swap=dict(zip(keys,wrongkeys))
        pooled=collections.Counter(r.role for (key,sh,state),rs in chart.records.items()if state==1 for r in rs)
        majority="PERSIST"if pooled["CONTINUE"]>pooled["STOP"]else"RELEASE"
        res["global_majority_correct"]=sum(x["audit_expected_phase"]==majority for x in res["records"])
        res["unsafe_shuffled_source_correct"]=sum(chart.candidate(canonical[swap[allframes[x["key"]].slot]],1)["proposal"]==x["audit_expected_phase"]for x in res["records"])
        res["unsafe_shuffle_fixed_source_keys"]=sum(k==v for k,v in swap.items())
        charts[name]=chart;frames_by_owner[name]=allframes
        results.append(res)
    # Opposite teacher conventions are from matched owners; raw source
    # geometry alone cannot decide which learned phase law applies.
    pairs=[]
    for seed,names in ((3701,("crossover-3701-forward","crossover-3701-inverse")),
                       (3709,("crossover-3709-repair","crossover-3709-inverse")),
                       (3719,("crossover-3719-forward","crossover-3719-repair"))):
        a,b=names;ca,cb=charts[a],charts[b];fa,fb=frames_by_owner[a],frames_by_owner[b]
        refused=0;pooled_conflicts=0
        for k in fa:
            x,y=fa[k],fb[k];req(x.slot==y.slot and x.source_sha==y.source_sha,"same actual source across matched opposite teachers")
            for c,f in ((ca,y),(cb,x)):
                try:c.candidate(f,1)
                except ValueError:refused+=1
                else:raise AssertionError("foreign owner authority")
            ra={r.role for r in ca.records[(x.slot,x.source_sha,1)]}
            rb={r.role for r in cb.records[(y.slot,y.source_sha,1)]}
            pooled_conflicts+=int(len(ra|rb)>1)
        pairs.append(dict(seed=seed,foreign_scope_refused=refused,unsafe_unscoped_pooled_conflicts=pooled_conflicts,n=len(fa)))
    return dict(results=results,opposite_owner_controls=pairs,scope="actual matched crossover archives; detached known-source phase proposal only; no inference token selection")
def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--manifest",type=Path,required=True);a=p.parse_args()
    print(json.dumps(audit(a.root,json.loads(a.manifest.read_text())),sort_keys=True,allow_nan=False))
if __name__=="__main__":main()
