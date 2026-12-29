"""Prospective relational-learning panel, detached source/teacher inventories only.
No native execution, decoder targets in source/address, or new memory policy.
"""
from collections import defaultdict
from dataclasses import dataclass
import hashlib,json,sys
NAMES=("Mia","Ada","Eve","Ivy")
ROLES=("giver","receiver")
CONTEXTS=("north archive","east archive")
SCOPE="docket_transfer_relational_v1"
SEEDS=(2963,2971) # prospective, neither selected from outcomes
EOS=50256
def req(v,m):
    if not v:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(x):return sha(json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode())
@dataclass(frozen=True)
class Span:
    role:str
    literal:str
    start:int
    end:int
@dataclass(frozen=True)
class QuerySource:
    source_id:str
    revision:int
    raw:bytes
    cue:Span
    context:Span
    operation:str
    split:str
    wrapper:int
    source_status:str="witnessed"
    # Cue role is role of the observed source identity, NOT the ANSWER role.
    @property
    def key(self):return SCOPE,self.cue.role,"person",self.cue.literal
    @property
    def prompt(self):return self.raw.decode("utf8","strict")
    def declare(self):
        for x in (self.cue,self.context):
            req(0<=x.start<x.end<=len(self.raw)and self.raw[x.start:x.end].decode("utf8")==x.literal,"exact literal source span")
        return dict(source_id=self.source_id,revision=self.revision,prompt=self.prompt,raw_sha256=sha(self.raw),
            cue=dict(vars(self.cue)),context=dict(vars(self.context)),operation=self.operation,split=self.split,
            wrapper=self.wrapper,source_status=self.source_status,address=self.key)
@dataclass(frozen=True)
class FactWitness:
    source_id:str
    group:str
    raw:bytes
    giver:Span
    receiver:Span
    context:Span
    def validate(self):
        req(type(self.source_id)is str and bool(self.source_id) and type(self.group)is str and bool(self.group),"fact source")
        req(type(self.raw)is bytes and 0<len(self.raw)<=1024 and self.raw.decode("utf8").encode()==self.raw,"raw bytes")
        req((self.giver.role,self.receiver.role,self.context.role)==("giver","receiver","context"),"roles")
        spans=sorted((self.giver,self.receiver,self.context),key=lambda x:x.start);last=0
        for x in spans:
            req(type(x.start)is int and type(x.end)is int and last<=x.start<x.end<=len(self.raw)and self.raw[x.start:x.end].decode("utf8")==x.literal,"actual source span")
            last=x.end
        req(self.giver.literal in NAMES and self.receiver.literal in NAMES and self.giver.literal!=self.receiver.literal,"distinct known fact identities")
def _assemble(parts):
    raw=b"";spans={}
    for pos,value in parts:
        b=value.encode("utf8")
        if pos:
            req(pos not in spans,"distinct occurrence designation")
            spans[pos]=Span(pos,value,len(raw),len(raw)+len(b))
        raw+=b
    return raw,spans
def observed_fact(sid,group,g,r,c,wrapper):
    if wrapper==0:
        parts=((None,"At "),("context",c),(None,", "),("giver",g),(None," handed a docket to "),("receiver",r),(None,"."))
    else:
        parts=((("receiver"),r),(None," received a docket from "),("giver",g),(None," at "),("context",c),(None,"."))
    raw,s=_assemble(parts);x=FactWitness(sid,group,raw,s["giver"],s["receiver"],s["context"]);x.validate();return x
def observed_facts():
    # Design-specific independent source declarations. Relation truth does NOT
    # appear in query inventory, cue geometry, row address, or source receipt.
    out=[]
    for c,step in zip(CONTEXTS,(1,-1)):
        for i,g in enumerate(NAMES):
            r=NAMES[(i+step)%len(NAMES)]
            for j in (0,1):out.append(observed_fact(f"fact-{c}-{i}-{j}",f"independent-fact-source-{j}",g,r,c,j))
    # Extra context is itself witnessed; disagreeing relation source retained.
    for j,r in enumerate(("Ada","Ivy")):
        for i in (0,1):out.append(observed_fact(f"conflict-{j}-{i}",f"independent-conflict-{j}-{i}","Mia",r,"reserve archive",i))
    return tuple(out)
def _query(sid,context,cue,role,operation,split,wrapper,status="witnessed"):
    req(role in ROLES and wrapper in (0,1,2,3)and operation in ("partner","two_hop","negated"),"query shape")
    # Each prompt contains ONE known cue literal and context; no partner or
    # response literal is supplied. No target/teacher inventory dependency.
    if operation=="partner":
        if wrapper==0:
            parts=((None,"At "),("context",context),(None,", who received the docket from "if role=="giver"else", who gave the docket to "),(role,cue),(None,"?"))
        elif wrapper==1:
            parts=((None,"Name the recipient of "if role=="giver"else"Name the sender to "),(role,cue),(None," in "),("context",context),(None,"."))
        elif wrapper==2:
            parts=((None,"Inside "),("context",context),(None,", the docket was handed on by "if role=="giver"else", the docket was received by "),(role,cue),(None,". Identify the other person."))
        else:raise ValueError("unobserved wrapper")
    elif operation=="two_hop":
        req(role=="giver"and wrapper==3,"fixed forward chain query")
        parts=((None,"In "),("context",context),(None,", who held the docket after two successive handovers starting from "),(role,cue),(None,"?"))
    else:
        req(wrapper==3,"negated diagnostic only")
        parts=((None,"At "),("context",context),(None,", "), (role,cue),(None," did not send the docket. Who received it?"))
    raw,s=_assemble(parts);q=QuerySource(sid,0,raw,s[role],s["context"],operation,split,wrapper,status);q.declare();return q
def source_panel():
    out=[]
    for ci,c in enumerate(CONTEXTS):
        for ni,n in enumerate(NAMES):
            for role in ROLES:
                # Forward facts all learned; reverse queries half/context, but
                # each reverse cue has a known stable source key in the other context.
                train=role=="giver"or ni%2==ci
                if train:
                    for w in(0,1):out.append(_query(f"train-{ci}-{ni}-{role}-{w}",c,n,role,"partner","train",w))
                out.append(_query(f"held-{ci}-{ni}-{role}",c,n,role,"partner","held_wrapper"if train else"held_inverse_combo",2))
            out.append(_query(f"chain-{ci}-{ni}",c,n,"giver","two_hop","held_chain",3))
    out.extend((
        _query("neg-unknown-person",CONTEXTS[0],"Leo","giver","partner","negative",2,"unknown_identity"),
        _query("neg-unknown-context","west archive","Mia","giver","partner","negative",2,"unknown_context"),
        _query("neg-ambiguous-context","north or east archive","Mia","giver","partner","negative",2,"ambiguous_context"),
        _query("neg-conflicting-relation","reserve archive","Mia","giver","partner","negative",2,"witnessed"), # context known; relation conflict external
        _query("neg-negated",CONTEXTS[0],"Mia","giver","negated","negative",3,"negated"),
        _query("neg-missing-relation","reserve archive","Ada","giver","partner","negative",2,"witnessed"),
    ))
    req(len(out)==54 and len({q.source_id for q in out})==len(out)and len({q.raw for q in out})==len(out),"panel inventory")
    return tuple(out)

class TeacherLedger:
    """Independent teacher/evaluation fixture only. NEVER used in source/CA3/address.
    Local relation truth from exact observed raw source spans, independent-group
    agreement. Derived inverse/chain kept explicitly separate from direct fact.
    """
    def __init__(self,witnesses):
        self.by=defaultdict(lambda:defaultdict(set));self.all={};self.contexts=set()
        for w in witnesses:
            w.validate()
            req(w.source_id not in self.all or self.all[w.source_id]==w,"conflicting fact source ID")
            self.all[w.source_id]=w;self.contexts.add(w.context.literal)
            for role,src,dst in (("giver",w.giver.literal,w.receiver.literal),("receiver",w.receiver.literal,w.giver.literal)):
                self.by[(w.context.literal,src,role)][dst].add((w.group,w.source_id))
    def partner(self,c,cue,role):
        if c not in self.contexts or cue not in NAMES:return dict(status="unknown",reason="identity_or_context")
        rows=self.by.get((c,cue,role),{})
        if not rows:return dict(status="unknown",reason="missing_relation")
        if len(rows)!=1:return dict(status="conflict",reason="multiple_distinct_partners")
        name,records=next(iter(rows.items()))
        if len({g for g,_ in records})<2:return dict(status="unknown",reason="unqualified_independent_groups")
        return dict(status="known",response=name,evidence=tuple(sorted(s for _,s in records)),relation="direct"if role=="giver"else"inverse")
    def answer(self,q):
        # q source can be valid while RELATION facts conflict/missing.
        if q.source_status!="witnessed"or q.operation=="negated":return dict(status="unknown",reason=q.source_status)
        first=self.partner(q.context.literal,q.cue.literal,q.cue.role)
        if q.operation=="partner"or first["status"]!="known":return first
        req(q.operation=="two_hop" and q.cue.role=="giver","known diagnostic operation")
        second=self.partner(q.context.literal,first["response"],"giver")
        if second["status"]!="known":return second
        return dict(status="known",response=second["response"],relation="derived_two_hop",evidence=tuple(sorted(set(first["evidence"]+second["evidence"]))))
def teacher_inventory(queries,facts):
    ledger=TeacherLedger(facts)
    return {q.source_id:ledger.answer(q)for q in queries}

def cue_receipt(q,LiteralOccurrence):
    """Precisely existing native literal-source contract; not executed here.
    Current independent actual source authority must be verified upstream.
    Context/operation are separate source-bound receipt fields, NOT key suffixes.
    """
    req(q.source_status=="witnessed","unqualified literal source")
    q.declare()
    s=q.cue
    return LiteralOccurrence(SCOPE,q.source_id,q.revision,q.source_id+":cue:"+str(s.start),q.raw,s.start,s.end,s.role,"person",s.literal)
def native_schedule(queries,wave):
    req(type(wave)is int and 1<=wave<=3,"fixed wave")
    train=[q for q in queries if q.split=="train"];req(len(train)==24,"fixed source train inventory")
    off=(5*wave)%len(train)
    out=tuple(train[(i+off)%len(train)]for i in range(len(train)))
    req(len({q.source_id for q in out})==24,"each genuine train source once per wave")
    return out
def audit():
    queries=source_panel();facts=observed_facts();truth=teacher_inventory(queries,facts);decl=[q.declare()for q in queries]
    pre=digest(decl)
    # Independent teacher counterfactual only: swapping observed context mappings
    # changes truth, NEVER input bytes, source IDs, keys or source-only schedule.
    alt=[]
    for w in facts:
        c=w.context.literal
        if c in CONTEXTS:
            newc=CONTEXTS[1-CONTEXTS.index(c)]
            alt.append(observed_fact(w.source_id,w.group,w.giver.literal,w.receiver.literal,newc,int(w.source_id[-1])))
        else:alt.append(w)
    alttruth=teacher_inventory(queries,alt);req(digest([q.declare()for q in source_panel()])==pre,"teacher-independent source")
    cnt=defaultdict(int);grouped=defaultdict(set);forward=defaultdict(dict);seen_train=set()
    for q in queries:
        t=truth[q.source_id];cnt[q.split]+=1
        if q.split=="negative":
            req(t["status"]!="known","negative relation got answer");continue
        req(t["status"]=="known"and t["response"]!=q.cue.literal and t["response"].encode()not in q.raw,"answer literal leakage")
        req(set(n for n in NAMES if n.encode()in q.raw)=={q.cue.literal},"other identity leaked")
        if q.split=="train":
            grouped[q.key].add(t["response"]);seen_train.add((q.context.literal,q.key,q.operation))
        if q.cue.role=="giver"and q.split=="held_wrapper":forward[q.key][q.context.literal]=t["response"]
        if q.split=="held_inverse_combo":
            req(t["relation"]=="inverse","novel reverse evidence")
    req(dict(cnt)=={"train":24,"held_wrapper":12,"held_inverse_combo":4,"held_chain":8,"negative":6},"split counts")
    req(len(forward)==4 and all(len(set(x.values()))==2 for x in forward.values()),"same address distinct answer across contexts")
    req(sum(len(v)>1 for v in grouped.values())==4,"actual multi-partner pressure in same stable keys")
    req(all(q.key in grouped and (q.context.literal,q.key,q.operation)not in seen_train for q in queries if q.split=="held_inverse_combo"),"withheld inverse cell on known stable key")
    req(sum(truth[q.source_id].get("response")!=alttruth[q.source_id].get("response")for q in queries if q.split!="negative"and q.operation=="partner")==40,"counterfactual teacher changes all one-hop cells")
    schedules={str(w):[q.source_id for q in native_schedule(queries,w)]for w in (1,2,3)}
    req(all(len(x)==24 and all(s.startswith("train-")for s in x)for x in schedules.values()),"no held teaches")
    # One independent contradictory fact is enough to prevent majority override.
    req(truth["neg-conflicting-relation"]["status"]=="conflict"and truth["neg-missing-relation"]["status"]=="unknown","conflict vs absence")
    ledger=TeacherLedger([facts[0],facts[0]]);req(ledger.partner(CONTEXTS[0],"Mia","giver")["status"]=="unknown","duplicate group no authority")
    return dict(schema="relational-native-prospective-v1",seeds=SEEDS,source_sha256=pre,source_declaration=decl,
        fact_witnesses=[dict(source_id=x.source_id,group=x.group,raw=x.raw.decode(),raw_sha256=sha(x.raw),giver=vars(x.giver),receiver=vars(x.receiver),context=vars(x.context))for x in facts],
        teacher_inventory=truth,summary=dict(splits=dict(cnt),same_address_context_distinct_answers=4,supervised_multitrace_unqualified_keys=4,withheld_inverse_known_key_cells=4,teacher_counterfactual_changed_onehop=40,train_lessons=72,negative_statuses={q.source_id:truth[q.source_id]for q in queries if q.split=="negative"}),schedules=schedules)
if __name__=="__main__":
    x=audit();print(json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False))
