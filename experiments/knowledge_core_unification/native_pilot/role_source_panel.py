#!/usr/bin/env python3
"""Prospective independent source-only role panel for native experiment.
Input observations/role annotations are explicit experimental source data,
not learned autonomous parser output. Teacher inventory lives separately.
"""
import base64,hashlib,json,math
from dataclasses import dataclass
import numpy as np
SCOPE="note_transfer_v1"
SOURCE_CLASS="person"
SEED=2939
NAMES=("Mia","Ada","Eve","Ivy")
NAME_IDS=(32189,47395,12882,27386)
ROLES=("giver","receiver")
TRAIN_PAIRS=(("Mia","Ada"),("Eve","Ivy"))
HELD_PAIRS=(("Mia","Eve"),("Ada","Ivy"))
# The geometry is fixed by independent numerical seed and no language outcomes.
PROJECTOR_SEED=72019
ANGLE=.25
@dataclass(frozen=True)
class Occurrence:
 role:str
 literal:str
 start:int
 end:int
@dataclass(frozen=True)
class SourceEvent:
 source_id:str
 revision:int
 raw:bytes
 split:str
 template:int
 requested_role:str|None
 occurrences:tuple[Occurrence,...]
 status:str="witnessed"
 @property
 def prompt(self):return self.raw.decode("utf-8","strict")
 def selected(self,opposite=False):
  if self.status!="witnessed"or self.requested_role not in ROLES:return None
  role=ROLES[1-ROLES.index(self.requested_role)]if opposite else self.requested_role
  selected=tuple(o for o in self.occurrences if o.role==role)
  return selected[0]if len(selected)==1 else None
def req(v,m):
 if not v:raise RuntimeError(m)
def span(raw,literal,role):
 b=literal.encode("utf-8");i=raw.find(b);req(i>=0 and raw.count(b)==1,"one observed literal span required")
 return Occurrence(role,literal,i,i+len(b))
def source_event(key,split,template,giver,receiver,asked):
 # Explicit source-event declarations with independently supplied giver/receiver roles.
 # Neither this constructor nor source receipt selection accepts teacher outputs.
 if template==0:
  sentence=f"{giver} gave a note to {receiver}."
  question=" Who gave the note?"if asked=="giver"else" Who received the note?"
 elif template==1:
  sentence=f"A letter went from {giver} to {receiver}."
  question=" Name the sender."if asked=="giver"else" Name the recipient."
 elif template==2:
  sentence=f"{receiver} was handed a message by {giver}."
  question=" Identify the giver."if asked=="giver"else" Identify the receiver."
 else:raise ValueError("fixed source template")
 raw=(sentence+question).encode("utf-8")
 return SourceEvent(key,0,raw,split,template,asked,(span(raw,giver,"giver"),span(raw,receiver,"receiver")))
def panel():
 events=[]
 for split,pairs,templates in (("train",TRAIN_PAIRS,(0,1)),("heldout",HELD_PAIRS,(2,))):
  for i,pair in enumerate(pairs):
   for order in(0,1):
    g,r=pair if order==0 else pair[::-1]
    for role in ROLES:
     for template in templates:
      key=f"{split}-{i}-{order}-{role}-{template}"
      events.append(source_event(key,split,template,g,r,role))
 # Unknown source, ambiguous relation, and contradiction are observation-only.
 raw=b"Leo gave a note to Mia. Who gave the note?"
 events.append(SourceEvent("unknown-person",0,raw,"negative",0,"giver",(span(raw,"Leo","giver"),span(raw,"Mia","receiver"))))
 raw=b"Mia or Ada gave a note to Eve. Who gave the note?"
 events.append(SourceEvent("ambiguous-giver",0,raw,"negative",0,"giver",(span(raw,"Mia","giver"),span(raw,"Ada","giver"),span(raw,"Eve","receiver")),"ambiguous"))
 raw=b"Mia gave a note to Ada. Actually Eve gave it. Who gave the note?"
 # Source conflict is explicit, never collapsed to an output choice.
 events.append(SourceEvent("conflicting-giver",0,raw,"negative",0,"giver",(span(raw,"Mia","giver"),span(raw,"Eve","giver"),span(raw,"Ada","receiver")),"conflict"))
 req(len(events)==27 and len({e.source_id for e in events})==27 and len({e.raw for e in events})==27,"fixed panel inventory")
 return tuple(events)
def teacher_inventory():
 # Separate supervised training/evaluation truth from a fresh fixed fixture,
 # never called by source receipt or geometry functions.
 truth={}
 for split,pairs,templates in (("train",TRAIN_PAIRS,(0,1)),("heldout",HELD_PAIRS,(2,))):
  for i,pair in enumerate(pairs):
   for order in(0,1):
    for role_index,role in enumerate(ROLES):
     for template in templates:truth[f"{split}-{i}-{order}-{role}-{template}"]=pair[order^role_index]
 return truth
def schedule(events,wave):
 # 2 presentations per unique train source per wave, each pair/direction/role
 # and wrapper balanced; 3 waves =96 genuine lessons, no heldout updates.
 req(type(wave)is int and 1<=wave<=3,"fixed wave")
 train=[e for e in events if e.split=="train"];req(len(train)==16,"train inventory")
 out=[]
 for round_ in(0,1):
  offset=(wave*3+round_*5)%16
  out.extend(train[(i+offset)%16]for i in range(16))
 req(len(out)==32 and all(sum(e.source_id==t.source_id for e in out)==2 for t in train),"balanced fixed source schedule")
 return tuple(out)
def declaration(events):
 return [dict(source_id=e.source_id,revision=e.revision,raw_sha256=hashlib.sha256(e.raw).hexdigest(),prompt=e.prompt,split=e.split,template=e.template,requested_role=e.requested_role,status=e.status,occurrences=[dict(role=o.role,literal=o.literal,start=o.start,end=o.end)for o in e.occurrences])for e in events]
def receipt(event,occ,LiteralOccurrence):
 req(occ in event.occurrences and event.raw[occ.start:occ.end].decode("utf-8","strict")==occ.literal,"source-owned exact span")
 return LiteralOccurrence(SCOPE,event.source_id,event.revision,event.source_id+":"+occ.role+":"+str(occ.start),event.raw,occ.start,occ.end,occ.role,SOURCE_CLASS,occ.literal)
def span_token_ids(core,event,prompt_ids,byte_decoder):
 # Bind exact caller-supplied ACTUAL BPE list back to original input UTF8 bytes.
 # No encode of the teacher response, no role token IDs inferred from logits.
 ids=tuple(prompt_ids);req(ids and all(type(t)is int and t>=0 for t in ids),"actual BPE list")
 pieces=[]
 for t in ids:
  raw=core._id_to_token_raw[t];pieces.append(bytes(byte_decoder[c]for c in raw))
 raw=b"".join(pieces);req(raw==b" "+event.raw,"exact actual BPE source reversibility")
 intervals=[];p=0
 for t,b in zip(ids,pieces):intervals.append((p,p+len(b),t));p+=len(b)
 result={}
 for o in event.occurrences:
  a,b=o.start+1,o.end+1;hits=[(i,j,t)for i,j,t in intervals if i<b and j>a];req(hits,"source span uncovered")
  i,j=hits[0][0],hits[-1][1]
  req(i<=a<b<=j and all(c in b" \t\r\n"for c in raw[i:a]+raw[b:j]),"BPE spans overlap non-whitespace unrelated source")
  result[o]=tuple(t for _,_,t in hits)
 return result
def role_projection():
 # Fixed deterministic orthonormal input basis, independent from training labels.
 rng=np.random.default_rng(PROJECTOR_SEED);q,r=np.linalg.qr(rng.normal(size=(64,64)))
 signs=np.where(np.diag(r)<0,-1.,1.);q=q*signs
 req(np.max(np.abs(q.T@q-np.eye(64)))<1e-12,"role projection orthogonal")
 return q.astype(np.float32)
def physical_direction(core,event,prompt_ids,raw_q,byte_decoder):
 import torch
 from torch.nn import functional as F
 req(event.status=="witnessed"and event.selected()is not None and len(event.occurrences)==2,"ambiguous/unsupported physical role source")
 m=span_token_ids(core,event,prompt_ids,byte_decoder);basis=torch.from_numpy(role_projection()).to(raw_q)
 v={}
 for o,ids in m.items():
  vs=torch.stack([core.get_vec64(t).to(raw_q)for t in ids]);u=vs.sum(dim=0)
  req(tuple(u.shape)==(64,)and float(u.norm())>1e-8,"actual source identity sensory direction")
  v[o.role]=F.normalize(u,dim=0)
 req(set(v)==set(ROLES),"two explicit observed role axes")
 # 24D giver, 24D receiver, 8D query-role, 8D continuous source context.
 # Shared identity projection across role blocks, no answer logits or W.
 g=F.normalize(basis[:,:24].T@v["giver"],dim=0);r=F.normalize(basis[:,:24].T@v["receiver"],dim=0)
 qrole=torch.zeros(8,dtype=raw_q.dtype,device=raw_q.device);qrole[ROLES.index(event.requested_role)]=1
 context=F.normalize(basis[:,56:].T@raw_q,dim=0)
 direction=F.normalize(torch.cat((g,r,qrole,context)),dim=0)
 req(tuple(direction.shape)==(64,)and torch.isfinite(direction).all(),"role-coordinate direction")
 return direction,dict(source_ids=list(prompt_ids),span_ids={o.role:list(z)for o,z in m.items()},blocks=(24,24,8,8),angle=ANGLE)
def mix(raw_q,direction,sham=False):
 import torch
 from torch.nn import functional as F
 n=F.normalize(raw_q,dim=0);t=direction-(n*direction).sum()*n
 req(float(t.norm())>1e-6,"unqualified source geometry")
 t=F.normalize(t,dim=0)
 if sham:
  z=t.roll(32);z=z-(z*n).sum()*n-(z*t).sum()*t
  req(float(z.norm())>1e-6,"unqualified matched sham geometry");t=F.normalize(z,dim=0)
 q=F.normalize(math.cos(ANGLE)*n+math.sin(ANGLE)*t,dim=0)
 req(abs(float((q*n).sum())-math.cos(ANGLE))<2e-6,"actual matched role angle")
 return q
