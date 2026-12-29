"""Experimental, trusted witness ledger. Source groups are asserted, not authenticated."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib,json
from knowledge_store import UNKNOWN,ABSENT,A
@dataclass(frozen=True,slots=True)
class WitnessEvent:
 scope:str; event:str; subject:str; witness:str; group:str; expected:int
 op:str; claims:tuple=()
@dataclass(frozen=True,slots=True)
class Witness:
 scope:str; subject:str; witness:str; group:str; rev:int; active:bool; claims:tuple; event:str
@dataclass(frozen=True,slots=True)
class Claim:
 kind:str
 values:tuple
 refs:tuple
 groups:tuple
 @property
 def independent(self):return len(self.groups)
 @property
 def eligible(self):return self.kind=="observed" and self.independent>=2
class WitnessFabric:
 def __init__(self,max_events=100000):
  self.max_events=max_events;self.events={};self.latest={};self.by_subject=defaultdict(set);self.history={};self.post=defaultdict(dict)
 def _check(self,e):
  if not isinstance(e,WitnessEvent) or not all(type(z)is str and z for z in (e.scope,e.event,e.subject,e.witness,e.group)):raise ValueError("identity")
  if type(e.expected)is not int or e.expected< -1 or e.op not in ("append","replace","retract") or type(e.claims)is not tuple:raise ValueError("event")
  if e.op=="retract" and e.claims:raise ValueError("retract payload")
  if any(type(r)is not tuple or len(r)!=2 or type(r[0])is not str or not r[0] or type(r[1])is not int or r[1]<ABSENT or r[1]>65535 for r in e.claims):raise ValueError("claim")
  if len({k for k,v in e.claims})!=len(e.claims):raise ValueError("duplicate claim")
 def apply(self,e):
  self._check(e)
  ek=(e.scope,e.event);wk=(e.scope,e.subject,e.witness)
  if ek in self.events:
   ev,s=self.events[ek]
   if ev!=e:raise ValueError("event conflict")
   return s
  old=self.latest.get(wk)
  if len(self.events)>=self.max_events:raise ValueError("history cap")
  if e.op=="append":
   if old is not None or e.expected!=-1:raise ValueError("append conflict")
   rev=0
  else:
   if old is None or not old.active or e.expected!=old.rev or e.group!=old.group:raise ValueError("stale/inactive/group")
   rev=old.rev+1
  s=Witness(e.scope,e.subject,e.witness,e.group,rev,e.op!="retract",tuple(sorted(e.claims)),e.event)
  # Validated before any mutation. Index counts witness contributions, not votes.
  if old is not None:
   for k,v in old.claims:
    p=self.post[e.scope,k,v];n=p[e.subject]-1
    if n:p[e.subject]=n
    else:del p[e.subject]
  if s.active:
   for k,v in s.claims:
    p=self.post[e.scope,k,v];p[e.subject]=p.get(e.subject,0)+1
  self.latest[wk]=s;self.by_subject[e.scope,e.subject].add(e.witness);self.history[(*wk,rev)]=s;self.events[ek]=(e,s)
  return s
 def claims(self,scope,subject,field):
  claims=[]
  for w in self.by_subject.get((scope,subject),()):
   s=self.latest[scope,subject,w]
   if s.active and field in dict(s.claims):claims.append((dict(s.claims)[field],s.group,s.witness,s.rev,s.event))
  return summarize(claims)
 def lookup(self,scope,field,value,consensus=False):
  out=sorted(self.post.get((scope,field,value),{}))
  if consensus:out=[x for x in out if self.claims(scope,x,field).values==(value,)]
  return tuple(out)
 def conditional(self,scope,subject,endpoint,model,closed_schema=False):
  endpoint_claim=self.claims(scope,subject,endpoint)
  if endpoint_claim.kind!="unknown":return endpoint_claim.kind,(endpoint_claim.values[0]if len(endpoint_claim.values)==1 else None)
  sets=[]
  for i in range(A):
   c=self.claims(scope,subject,f"x{i}");v=c.values
   if ABSENT in v:return "unknown",None
   if not v:
    if not closed_schema:return "unknown",None
    v=tuple(range(model.basis.schema.counts[i]))
   # Conflict is a range, not a secretly selected value; compiled.partial
   # only admits when every alternative has the same exact atom signature.
   sets.append(v)
  y=model.partial(sets)
  return ("conditional_known_schema",y) if y>=0 else ("unknown",None)
 def evidence_row(self,scope,subject,endpoint):
  cs=[self.claims(scope,subject,f"x{i}")for i in range(A)];c=self.claims(scope,subject,endpoint)
  if not c.eligible or not 0<=c.values[0]<5 or any(not x.eligible or not 0<=x.values[0]<16 for x in cs):return None
  return tuple(x.values[0]for x in cs),c.values[0],tuple(sorted(set(r for x in cs+[c]for r in x.refs)))
def summarize(rows):
 vals=tuple(sorted({x[0]for x in rows}));refs=tuple(sorted((x[2],x[3],x[4])for x in rows));groups=tuple(sorted({x[1]for x in rows}))
 kind="unknown" if not vals else "conflict" if len(vals)>1 else "observed_absence" if vals==(ABSENT,)else "observed"
 return Claim(kind,vals,refs,groups)

class QualifiedWitnessHead:
 """W23 compiled head under a distinct evidence-epoch. No mutation of native state."""
 def __init__(self,ledger,scope,endpoint):
  self.ledger=ledger;self.scope=scope;self.endpoint=endpoint
  self.fit=set();self.qual=set();self.deps={};self.dirty=True;self.model=None;self.digest=None;self.version=0
 def enroll(self,subject,stage):
  if stage not in ("fit","qual") or subject in self.fit or subject in self.qual:raise ValueError("enrollment")
  row=self.ledger.evidence_row(self.scope,subject,self.endpoint)
  if row is None:raise ValueError("unqualified evidence")
  (self.fit if stage=="fit" else self.qual).add(subject);self.deps[subject]=row;self.dirty=True
 def on_update(self,event):
  if event.scope!=self.scope or event.subject not in self.deps:return
  row=self.ledger.evidence_row(self.scope,event.subject,self.endpoint)
  if row!=self.deps[event.subject]:self.deps[event.subject]=row;self.dirty=True
 def requalify(self):
  from online_algebra import Schema,OnlineBasis
  from compiled_atoms import CompiledAtoms
  groups=[]
  for stage in (self.fit,self.qual):
   rows=[]
   for subject in sorted(stage):
    row=self.ledger.evidence_row(self.scope,subject,self.endpoint)
    if row is not None:rows.append((subject,row))
   groups.append(rows)
  # Recompute from current sources only; same provenance group may not cross
  # train and qualification. Asserted groups are not cryptographic authority.
  gsets=[]
  for stage in groups:
   gs=set()
   for subj,row in stage:
    for w,rev,eid in row[2]:gs.add(self.ledger.history[self.scope,subj,w,rev].group)
   gsets.append(gs)
  if len(groups[1])<32 or len(groups[0])<32 or gsets[0]&gsets[1]:self.dirty=True;return False
  b=OnlineBasis(Schema(),cap=8192)
  for subj,row in groups[0]:b.apply("fit:"+subj,subj,"append",-1,row[0],row[1])
  vx=[r[0]for _,r in groups[1]];vy=[r[1]for _,r in groups[1]]
  m=CompiledAtoms(b,vx,vy);admitted=int((m.point(vx)>=0).sum())
  self.model=m;self.dirty=admitted<32;self.version+=1
  self.digest=hashlib.sha256(json.dumps(groups,separators=(",",":")).encode()).hexdigest()
  return not self.dirty
 def query(self,subject,closed_schema=False):
  claim=self.ledger.claims(self.scope,subject,self.endpoint)
  if claim.kind!="unknown":return claim.kind,claim.values[0]if len(claim.values)==1 else None
  if self.dirty or self.model is None:return "unknown",None
  return self.ledger.conditional(self.scope,subject,self.endpoint,self.model,closed_schema)

class ScopedWitnessFabric(WitnessFabric):
 def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);self.heads={}
 def head(self,scope,endpoint):
  key=(scope,endpoint)
  if key in self.heads:raise ValueError("head exists")
  h=QualifiedWitnessHead(self,*key);self.heads[key]=h;return h
 def apply(self,e):
  old=self.latest.get((e.scope,e.subject,e.witness));s=super().apply(e)
  if self.latest.get((e.scope,e.subject,e.witness)) is s and old is not s:
   for (ns,ep),h in self.heads.items():
    if ns==e.scope:h.on_update(e)
  return s
