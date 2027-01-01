"""Current source-complete bridge roster. No separate numeric M, no inferred bridge."""
from dataclasses import dataclass,asdict
from hashlib import sha256
from collections import defaultdict,Counter
from types import MappingProxyType
import json
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.hkb.body import _receipt,_id
from experiments.knowledge_core_unification.hkb.superposition import Slot,_probe
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import ReadFrame
from experiments.knowledge_core_unification.purple_hkb_delta_issuance_jan01.directory import lookup,descriptor
from carrier29 import observed_roster,ids
from lineage import full
from factor import sha
from source31 import BRIDGE,BROLE,bridge_key
POLICY='directed-object-scoped-current-source-context-bridge/v1'
MAX_BRIDGES=4096
@dataclass(frozen=True)
class BridgeRecord:
 key:tuple
 status:str
 source_status:str
 target:str|None
 raw:tuple
 pins:tuple
 events:tuple
 groups:tuple
 field_sha:str
 slot_proof:str|None
 version:str='hkb.context-bridge-record.v1'
 def wire(self):return asdict(self)
 def targets(self):return frozenset(x[0] for x in self.raw) | ({self.target} if self.target is not None else set())
def relevant(p,tag):
 return p[0]==tag and p[3] in BRIDGE and p[4]==BROLE[0]
def source_record(a,p,witnesses):
 b=a.body;key=p+(BROLE[1],);require(p[2]==1 and b.owner.roles[p[3]]==BROLE,'invalid typed source bridge address')
 raw=tuple(sorted(witnesses));f=full(b.owner,key);e=f.evidence;found=lookup(b.gate.issued.root,key);slotproof=found[1] if found is not None else None
 if found is not None:require(f.paired.rows and descriptor(Slot.from_facts(key,f))==found,'bridge current issued slot proof mismatch')
 valid=bool(e.status=='observed' and e.identity is not None and len(e.groups)>=2 and e.pins and f.paired.rows and not f.conflict_mask and any(x[-1] for x in raw) and all(x[0]==e.identity for x in raw if x[-1]))
 if valid:require(found is not None,'qualified bridge has no current geometry slot')
 return BridgeRecord(key,'qualified' if valid else 'unqualified',e.status,e.identity,raw,e.pins,e.events,e.groups,sha(f.paired.rows),slotproof)
class BridgeIndex:
 def __init__(self,a):
  a.current();self.a=a;self.body=a.body;self.owner=self.body.owner;self.state=a.state;self.issue=self.body.gate.issued;self.tag=a.tag;self.authority=a.authority;self.policy_sha=a.policy_sha
  # The source-wide verifier proves no hidden source event or posting. Independent
  # bridge pass reconstructs relevant postings and raw witness roster directly.
  observed_roster(self.body,self.tag);post=defaultdict(Counter);raw=defaultdict(list)
  for pin,row in self.owner._active.values():
   if row.scope!=self.tag or row.predicate not in BRIDGE:continue
   require(self.owner._atlas.current(self.owner._owner,pin) and self.owner.roles[row.predicate]==BROLE and row.time==1,'stale/untyped source bridge')
   for p in self.owner._keys(row):
    if not relevant(p,self.tag):continue
    post[p][_id(row.scope,row.event)]+=1;raw[p].append((row.right,_receipt(pin),row.group,row.event,bool(row.present)))
  actual={p:dict(v) for p,v in self.owner._postings.items() if v and relevant(p,self.tag)};require({p:dict(v) for p,v in post.items()}==actual and len(actual)<=MAX_BRIDGES,'incomplete or over-budget bridge roster')
  records={p+(BROLE[1],):source_record(a,p,raw[p]) for p in sorted(actual)}
  self.records=MappingProxyType(records);groups=defaultdict(list)
  for k,r in records.items():groups[k[1],k[5]].append(r)
  self.by_scope=MappingProxyType({k:tuple(v) for k,v in groups.items()})
  self.roster_sha=sha(tuple(r.wire() for r in records.values()));self.manifest=encode(dict(version=POLICY,owner=self.body._namespace(),state=self.state,carrier=self.authority,policy=self.policy_sha,records=tuple(r.wire() for r in records.values()),source_authority=False));self.manifest_sha=sha256(self.manifest).hexdigest()
  self._issued=(self.a,self.body,self.owner,self.issue,self.records,self.by_scope,self.state,self.manifest,self.manifest_sha,self.roster_sha,self.authority,self.policy_sha);self.current()
 def current(self):
  require(all(x is y for x,y in zip(self._issued[:6],(self.a,self.body,self.owner,self.issue,self.records,self.by_scope))) and self._issued[6:]==(self.state,self.manifest,self.manifest_sha,self.roster_sha,self.authority,self.policy_sha) and sha256(self.manifest).hexdigest()==self.manifest_sha,'untrusted bridge capability')
  self.a.current();require(self.a.body is self.body and self.body.owner is self.owner and self.body.gate.issued is self.issue and self.a.state==self.state==self.body._state() and self.a.authority==self.authority and self.a.policy_sha==self.policy_sha,'stale/foreign current bridge source')
 def options(self,node,origin,dest):
  self.current();require(type(node)is str and type(origin)is str and type(dest)is str and origin!=dest,'typed directed bridge query')
  eligible=[];unresolved=[]
  for r in self.by_scope.get((node,origin),()):
   if r.status=='qualified' and r.target==dest:eligible.append(r)
   elif r.status!='qualified' and dest in r.targets():unresolved.append(r)
  return tuple(eligible),tuple(unresolved)
 def read(self,r):
  self.current();require(type(r)is BridgeRecord and r is self.records.get(r.key) and r.status=='qualified','unauthenticated or unqualified bridge')
  f=full(self.owner,r.key);ev=f.evidence;packet=_probe(r.key).wire();rr=self.body.read(packet)
  require(type(rr)is ReadFrame and ev.status=='observed' and ev.identity==r.target and ev.pins==r.pins and ev.events==r.events and ev.groups==r.groups and sha(f.paired.rows)==r.field_sha and Slot.from_facts(r.key,f).proof==r.slot_proof and rr.factual['pins']==r.pins and rr.geometry['status']=='recovered' and rr.geometry['proof']==r.slot_proof and tuple(rr.geometry['address'])==r.key and self.body.verify_read(rr,packet) and not rr.proposal_authority and not rr.execution_permitted,'actual source bridge read mismatch')
  self.current();return json.loads(rr.wire())
 def memory(self):return dict(records=len(self.records),manifest_B=len(self.manifest),roster_sha=self.roster_sha)
