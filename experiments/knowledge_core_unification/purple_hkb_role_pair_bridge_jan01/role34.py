"""Separate exact role-pair-scoped source bridge; generic W31 untouched."""
from dataclasses import dataclass,asdict
from hashlib import sha256
from collections import defaultdict,Counter
from types import MappingProxyType
import json
from deep30strict import *
from canonical30 import scores_canonical
from source34 import RBRIDGE,SCOPE_IN,SCOPE_OUT,SCOPE_ROLES,scope_key
from source31 import BROLE
from bridge31 import BridgeRecord,source_record,BridgeIndex
from carrier29 import observed_roster
from experiments.knowledge_core_unification.hkb.body import _receipt,_id
from experiments.knowledge_core_unification.hkb.superposition import Slot,_probe
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import ReadFrame
from lineage import full
from public29 import FactorPublic
POLICY='source-attested-object-context-direction-incoming-outgoing-semantic-relation/v1'
@dataclass(frozen=True)
class ScopeRecord:
 key:tuple
 status:str
 source_status:str
 target:str|None
 raw:tuple
 source_read:dict|None
 role_descriptor:tuple|None
 def wire(self):return asdict(self)
def relevant(p,tag):
 return p[0]==tag and ((p[3] in RBRIDGE and p[4]==BROLE[0]) or (p[3] in (SCOPE_IN,SCOPE_OUT) and p[4]==SCOPE_ROLES[0]))
class RoleIndex:
 def __init__(self,a):
  a.current();self.a=a;self.body=a.body;self.owner=self.body.owner;self.state=a.state;self.issue=self.body.gate.issued;self.tag=a.tag
  observed_roster(self.body,self.tag);post=defaultdict(Counter);raw=defaultdict(list)
  for pin,row in self.owner._active.values():
   if row.scope!=self.tag or row.predicate not in (*RBRIDGE,SCOPE_IN,SCOPE_OUT):continue
   require(self.owner._atlas.current(self.owner._owner,pin),'stale role scope source receipt')
   for p in self.owner._keys(row):
    if relevant(p,self.tag):post[p][_id(row.scope,row.event)]+=1;raw[p].append((row.right,_receipt(pin),row.group,row.event,bool(row.present)))
  actual={p:dict(v) for p,v in self.owner._postings.items() if v and relevant(p,self.tag)};require({p:dict(v) for p,v in post.items()}==actual,'incomplete role bridge and scope roster')
  records={p+(BROLE[1],):source_record(a,p,raw[p]) for p in sorted(actual) if p[3] in RBRIDGE};roles=dict(zip(a.axes[1],a.banks[1]));scope={}
  for b in RBRIDGE:
   for p in (SCOPE_IN,SCOPE_OUT):
    k=scope_key(self.tag,b,p);f=full(self.owner,k);e=f.evidence;rr=tuple(sorted(raw.get(k[:-1],())));target=e.identity;d=roles.get(target);qualified=bool(e.status=='observed' and len(e.groups)>=2 and e.pins and f.paired.rows and not f.conflict_mask and d is not None and all(x[0]==target for x in rr if x[-1]));read=None
    if qualified:
     r=self.body.read(_probe(k).wire());require(type(r)is ReadFrame and r.factual['pins']==e.pins and r.geometry['status']=='recovered' and r.geometry['proof']==Slot.from_facts(k,f).proof and self.body.verify_read(r,_probe(k).wire()) and not r.proposal_authority and not r.execution_permitted,'actual source semantic role-scope proof mismatch');read=json.loads(r.wire())
    scope[b,p]=ScopeRecord(k,'qualified' if qualified else 'unqualified',e.status,target,rr,read,d.wire() if d else None)
  require(all(p[3] in RBRIDGE or p+(SCOPE_ROLES[1],) in {x.key for x in scope.values()} for p in actual),'unrecognized actual role scope posting')
  self.records=MappingProxyType(records);self.scopes=MappingProxyType(scope);self.manifest=self.encode_manifest();self.manifest_sha=sha256(self.manifest).hexdigest();self._issued=(self.a,self.body,self.owner,self.issue,self.records,self.scopes,self.state,self.manifest,self.manifest_sha);self.current()
 def encode_manifest(self):return encode(dict(policy=POLICY,owner=self.body._namespace(),state=self.state,carrier=self.a.authority,bridge_records=tuple(r.wire() for r in self.records.values()),scope_records=tuple(r.wire() for r in self.scopes.values()),source_authority=False))
 def current(self):
  require(all(x is y for x,y in zip(self._issued[:6],(self.a,self.body,self.owner,self.issue,self.records,self.scopes))) and self._issued[6:]==(self.state,self.manifest,self.manifest_sha) and self.manifest==self.encode_manifest(),'changed role scope source capability');self.a.current();require(self.a.body is self.body and self.body.gate.issued is self.issue and self.state==self.body._state(),'stale current role source')
 def read(self,r):return BridgeIndex.read(self,r)
 def options(self,node,origin,dest,inc,out,naive=False):
  self.current();ok=[];weak=[];excluded=[]
  for k,r in self.records.items():
   if (k[1],k[5])!=(node,origin) or dest not in r.targets():continue
   si=self.scopes[k[3],SCOPE_IN];so=self.scopes[k[3],SCOPE_OUT]
   if not naive:
    if si.status=='qualified' and si.target!=inc or so.status=='qualified' and so.target!=out:excluded.append(k);continue
    if si.status!='qualified' or so.status!='qualified':weak.append((r,'unqualified_role_scope'));continue
   if r.status=='qualified' and r.target==dest:ok.append(r)
   else:weak.append((r,'unqualified_role_bridge'))
  return tuple(ok),tuple(weak),tuple(excluded)
def _graph(a,ri,q,full_matrix=None,route_fn=record_route,naive=False):
 a.current();ri.current();require(ri.a is a and type(q)is PathCue and q.cues[0].width==a.access_width,'foreign role proof')
 policy='diagnostic-generic-context-only' if naive else POLICY;layers=[{None}];adj={};evidence={};bevidence={};unresolved=[];excluded=[];cycles=[];comp=[];anc={None:set()};state_count=1;edges=0
 if a.blocked:return dict(policy=policy,comp=(),layers=((None,),),adj={},evidence={},bridge_evidence={},unresolved=((0,None,'unqualified_factor_roster'),),excluded=(),cycles=(),nstate=1,nedge=0)
 objects=dict(zip(a.axes[2],a.banks[2]))
 def bridge_ref(r):
  if r.key not in bevidence:
   bevidence[r.key]=dict(record=r.wire(),read=ri.read(r) if r.status=='qualified' else None,incoming_scope=ri.scopes[r.key[3],SCOPE_IN].wire(),outgoing_scope=ri.scopes[r.key[3],SCOPE_OUT].wire(),source_authority=False,execution_permitted=False)
  return r.key
 for j,cue in enumerate(q.cues):
  p=prepare(a,cue);s=scores_canonical(p,full_matrix);c=competition(p,s);near=c['near'];comp.append(c);nxt=set();nextanc=defaultdict(set)
  for node in sorted(layers[-1],key=lambda x:() if x is None else x):
   state=(j,node);adj[state]=[]
   if p.coverage<COVER or c['rank']['score'] is None or c['rank']['score']<FLOOR:unresolved.append((j,node,'cue_abstain'));continue
   ids=tuple(i for i in near if node is None or a.tuple(i)[2]==node[1])
   if not ids:unresolved.append((j,node,'incompatible_object_continuity'));continue
   legal=False
   for i in ids:
    k=a.tuple(i)
    if node is None or k[0]==node[0]:options=(None,);weak=();ex=()
    else:options,weak,ex=ri.options(node[1],node[0],k[0],node[2],k[1],naive)
    for x in ex:excluded.append((j,node,i,'known_role_pair_mismatch',x))
    for br,reason in weak:legal=True;edges+=1;require(edges<=MAX_EDGES,'role bridge budget');unresolved.append((j,node,reason,i,bridge_ref(br)))
    if not options:excluded.append((j,node,i,'no_qualified_matching_role_pair_bridge'));continue
    for br in options:
     legal=True;edges+=1;require(edges<=MAX_EDGES,'role bridge budget');bid=bridge_ref(br) if br else None;ok,res=qualify_marker(p,i);eid=j,i
     if eid not in evidence:
      r=route_fn(a,k,cue.content) if ok else dict(status='unknown_marker',record=None,proof=None,read=None,target=None);desc=objects.get(r['target']);evidence[eid]=dict(product=k,rank_id=i,score=float(s[i]),resonances=res,destination_descriptor=desc.wire() if desc else None,**r)
     e=evidence[eid]
     if e['status']!='candidate_only':unresolved.append((j,node,e['status'],i,bid));continue
     if e['destination_descriptor'] is None:unresolved.append((j,node,'unqualified_destination_descriptor',i,bid));continue
     target=e['target'];dest=(k[0],target,k[1]);edge=(i,bid)
     if target in anc[node]|{k[2]}:cycles.append((j,node,edge,dest))
     adj[state].append((edge,dest));nxt.add(dest);nextanc[dest].update(anc[node]|{k[2]})
   if not legal:unresolved.append((j,node,'no_attested_role_pair_bridge'))
  state_count+=len(nxt);require(state_count<=MAX_STATES,'role bridge state budget');layers.append(nxt);anc=nextanc
 a.current();ri.current();return dict(policy=policy,comp=tuple(comp),layers=tuple(tuple(sorted(x,key=lambda y:() if y is None else y)) for x in layers),adj=adj,evidence=evidence,bridge_evidence=bevidence,unresolved=tuple(unresolved),excluded=tuple(excluded),cycles=tuple(cycles),nstate=state_count,nedge=edges)
def graph_role(a,ri,q,full_matrix=None,route_fn=record_route):return _graph(a,ri,q,full_matrix,route_fn,False)
def graph_naive(a,ri,q):return _graph(a,ri,q,None,record_route,True)
def role_result(r):
 if r['status']=='candidate_only':
  require(type(r['endpoint'])is tuple and len(r['endpoint'])==3,'typed semantic role state');return r|dict(endpoint=r['endpoint'][1],context=r['endpoint'][0],last_semantic_predicate=r['endpoint'][2])
 return r|dict(context=None,last_semantic_predicate=None)
def dp_role(g):
 r,stats=dp(g);return role_result(r),stats
def enum_role(g):
 r,stats=enumerate_paths(g);return role_result(r),stats
def frame_role(a,ri,q,g,r):
 require(g['policy']==POLICY,'generic diagnostic cannot issue role-specific bridge frame');wire=encode(dict(version='hkb.role-pair-bridge-path.v1',policy=POLICY,owner=a.body._namespace(),state=a.state,carrier=a.authority,factor_manifest_sha=a.manifest_sha,role_scope_manifest_sha=ri.manifest_sha,request_sha=sha256(q.wire()).hexdigest(),result=r,competition=g['comp'],layers=g['layers'],scope_roster=tuple(x.wire() for x in ri.scopes.values()),bridge_roster=tuple(x.wire() for x in ri.records.values()),transitions=tuple((j,node,tuple(ts)) for (j,node),ts in sorted(g['adj'].items(),key=lambda x:(x[0][0],x[0][1] or ()))),source_evidence=tuple((j,i,v) for (j,i),v in sorted(g['evidence'].items())),bridge_evidence=tuple((k,v) for k,v in sorted(g['bridge_evidence'].items())),unresolved=g['unresolved'],excluded=g['excluded'],cycles=g['cycles'],source_authority=False,execution_permitted=False));require(len(wire)<=MAX_WIRE,'role bridge proof budget');ri.current();return wire
class RolePublic:
 def __init__(self,p):
  require(type(p)is FactorPublic,'actual current factor interface');self.p=p;self.body=p.body;self.index=RoleIndex(p.a)
 def sync_after_external(self):
  d=self.p.sync_after_external()
  if d['status'] in ('current','already_current'):
   self.index=RoleIndex(self.p.a);return dict(status=d['status'],source_replayed=False)
  return d
 def solve(self,q):
  st=self.p._current_authority()
  if st[1] is None or self.p.retired or self.index.state!=st:return encode(dict(version='hkb.role-pair-bridge-refusal.v1',state=st,request_sha=sha256(q.wire()).hexdigest(),status='source_not_current',source_authority=False,execution_permitted=False))
  try:g=graph_role(self.p.a,self.index,q);return frame_role(self.p.a,self.index,q,g,dp_role(g)[0])
  except (ValueError,TypeError,AttributeError,KeyError,IndexError):return encode(dict(version='hkb.role-pair-bridge-refusal.v1',state=st,request_sha=sha256(q.wire()).hexdigest(),status='proof_or_budget_refused',source_authority=False,execution_permitted=False))
 def verify(self,prior,q):
  try:return type(prior)is bytes and prior==self.solve(q)
  except (ValueError,TypeError,AttributeError,KeyError,IndexError):return False
