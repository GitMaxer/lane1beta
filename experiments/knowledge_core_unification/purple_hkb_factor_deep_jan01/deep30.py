"""Detached exact factor-conditioned path proof; independent full flat/source solver."""
from dataclasses import dataclass
from hashlib import sha256
from collections import defaultdict
import json
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.hkb.body import _receipt
from experiments.knowledge_core_unification.hkb.superposition import Slot,_probe
from experiments.knowledge_core_unification.hkb.content_search import distance
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import ReadFrame
from public29 import FactorCue,prepare,FactorPublic
from fixture27 import FACTORS,target_key
from adapter27 import FLOOR,MARGIN,MARKER_MAX,COVER,CONTENT,Record
from carrier29 import observed_roster
from factor import sha
from lineage import full
from search27 import canon
MAX_DEPTH=8;MAX_PRODUCTS=65536;MAX_STATES=2048;MAX_EDGES=16384;MAX_PATHS=1000000;MAX_WIRE=4<<20
@dataclass(frozen=True)
class PathCue:
 cues:tuple
 def __post_init__(self):
  require(type(self.cues)is tuple and 1<=len(self.cues)<=MAX_DEPTH and all(type(x)is FactorCue for x in self.cues) and len({x.width for x in self.cues})==1,'bounded typed path cue')
 def wire(self):return encode(dict(version='hkb.factor-path-cue.v1',cues=tuple(json.loads(x.wire()) for x in self.cues)))
def scores_for(p,full_matrix=None):
 require(p.total()<=MAX_PRODUCTS,'factor path Cartesian budget')
 if full_matrix is None:s=(p.a.A[:,p.ix]*p.y)@p.a.O[:,p.ix].T+p.pair_side[:,None]+p.obj_side[None,:]
 else:s=(full_matrix[:,p.ix]@p.y+p.full_side()).reshape(len(p.a.A),len(p.a.O))
 s=np.round(s.ravel(),12);require(np.isfinite(s).all(),'nonfinite factor path product scores');return s
def competition(p,s):
 rank=canon(np.arange(p.total()),s);near=tuple(int(i) for i in np.flatnonzero(s>=round(rank['score']-MARGIN,12))) if rank['top'] is not None else ()
 return dict(rank=rank,near=near,score_sha=sha(tuple(map(float,s))),possible=p.total(),coverage=p.coverage)
def qualify_marker(p,i):
 idx=np.unravel_index(i,p.a.shape);res=tuple(dict(factor=f,identity=p.a.axes[k][int(j)],distance=float(p.marker[k][0][j]),coverage=float(p.marker[k][1][j]),interpretation='hypothesis',source_authority=False) for k,(f,j) in enumerate(zip(FACTORS,idx)))
 return all(x['distance']<=MARKER_MAX and x['coverage']>=.5 for x in res),res
def record_route(a,k,cue):
 r=a.routes.get(k)
 if r is None:return dict(status='unobserved_product',record=None,proof=None,read=None,target=None)
 if r.status!='qualified':return dict(status='unqualified_product',record=r.wire(),proof=None,read=None,target=None)
 proof,status,read=a.resolve_route(k,cue)
 return dict(status=status,record=r.wire(),proof=proof,read=json.loads(read.wire()) if read is not None else None,target=proof['target'] if proof else None)
class Direct:
 """Direct independently complete owner roster and factual/geometry reads.
 Does not use the factored adapter's candidate posting authority."""
 def __init__(self,a):
  a.current();self.a=a;self.b=a.body;self.state=self.b._state();self.roster=observed_roster(self.b,a.tag)
  self.raw=defaultdict(list);self.ids=set()
  for pin,row in self.b.owner._active.values():
   require(self.b.owner._atlas.current(self.b.owner._owner,pin),'stale independent source receipt')
   if not row.present:continue
   for p in self.b.owner._keys(row):
    if p in self.roster:self.raw[p].append((row.right,_receipt(pin),row.group))
 def route(self,a,k,cue):
  require(a is self.a and self.b._state()==self.state,'stale independent flat source');c,p,o=k;key=target_key(a.tag,c,p,o)
  if key[:-1] not in self.roster:
   require(not self.b.owner._postings.get(key[:-1]),'missing independent route posting');return dict(status='unobserved_product',record=None,proof=None,read=None,target=None)
  f=full(self.b.owner,key);e=f.evidence;raw=tuple(sorted(self.raw[key[:-1]]));slot=Slot.from_facts(key,f) if e.status=='observed' and f.paired.rows and not f.conflict_mask else None
  # The actual current issued directory is authoritative for whether this source has a slot.
  from experiments.knowledge_core_unification.purple_hkb_delta_issuance_jan01.directory import lookup
  found=lookup(self.b.gate.issued.root,key);slotproof=found[-1] if found else None
  # Actual descriptor layout can differ; require source-derived slot proof from current gate if present.
  if found is not None:
   require(slot is not None and found==(hex(slot.mask),slot.proof),'independent current slot lacks source paired facts or directory proof')
  valid=e.status=='observed' and len(e.groups)>=2 and bool(e.pins) and f.paired.rows and not f.conflict_mask and all(x[0]==e.identity for x in raw)
  proof_sha=sha((key,e.status,e.identity,e.pins,e.groups,e.events,raw,f.paired.rows,slotproof));r=Record(key,'qualified' if valid else 'unqualified',e.identity if valid else None,slotproof,proof_sha,sha(f.paired.rows))
  if not valid:return dict(status='unqualified_product',record=r.wire(),proof=None,read=None,target=None)
  q=_probe(key).wire();rr=self.b.read(q);require(type(rr)is ReadFrame and rr.factual['pins']==e.pins and rr.geometry['status']=='recovered' and rr.geometry['proof']==slotproof and self.b.verify_read(rr,q),'independent current source geometry read')
  d,cover,n=distance(cue,f.paired,.5)
  if d is None or cover<.5 or d>CONTENT:return dict(status='content_mismatch',record=r.wire(),proof=None,read=None,target=None)
  proof=dict(key=key,pins=e.pins,slot_proof=slotproof,field_sha=r.field_sha,target=e.identity,source_authority=False,execution_permitted=False)
  require(not rr.proposal_authority and not rr.execution_permitted and self.b._state()==self.state,'source changed during independent read')
  return dict(status='candidate_only',record=r.wire(),proof=proof,read=json.loads(rr.wire()),target=e.identity)
def graph(a,query,full_matrix=None,route_fn=record_route):
 a.current();require(type(query)is PathCue and query.cues[0].width==a.access_width,'foreign path cue width');layers=[{None}];adj={};evidence={};unresolved=[];cycles=[];comp=[];anc={None:set()};state_count=1;edges=0
 if a.blocked:return dict(comp=(),layers=((None,),),adj={},evidence={},unresolved=((0,None,'unqualified_factor_roster'),),cycles=(),nstate=1,nedge=0)
 for j,cue in enumerate(query.cues):
  p=prepare(a,cue);s=scores_for(p,full_matrix);c=competition(p,s);near=c['near'];comp.append(c);nxt=set();nextanc=defaultdict(set)
  require(c['possible']==len(s),'omitted Cartesian products')
  for node in sorted(layers[-1],key=lambda x:'' if x is None else x):
   state=(j,node);adj[state]=[]
   if p.coverage<COVER or c['rank']['score'] is None or c['rank']['score']<FLOOR:
    unresolved.append((j,node,'cue_abstain'));continue
   ids=tuple(i for i in near if node is None or a.tuple(i)[2]==node)
   if not ids:unresolved.append((j,node,'incompatible_continuity'));continue
   for i in ids:
    edges+=1;require(edges<=MAX_EDGES,'path transition budget')
    k=a.tuple(i);ok,res=qualify_marker(p,i);eid=(j,i)
    if eid not in evidence:
     route=route_fn(a,k,cue.content) if ok else dict(status='unknown_marker',record=None,proof=None,read=None,target=None)
     evidence[eid]=dict(product=k,rank_id=i,score=float(s[i]),resonances=res,**route)
    e=evidence[eid]
    if e['status']!='candidate_only':unresolved.append((j,node,e['status'],i));continue
    dest=e['target'];require(type(dest)is str,'missing actual target')
    if dest in anc[node]|{k[2]}:cycles.append((j,node,i,dest))
    adj[state].append((i,dest));nxt.add(dest);nextanc[dest].update(anc[node]|{k[2]})
  state_count+=len(nxt);require(state_count<=MAX_STATES,'path state budget');layers.append(nxt);anc=nextanc
 # Still score all future cue products even when the path frontier is empty.
 a.current();return dict(comp=tuple(comp),layers=tuple(tuple(sorted(x,key=lambda y:'' if y is None else y)) for x in layers),adj=adj,evidence=evidence,unresolved=tuple(unresolved),cycles=tuple(cycles),nstate=state_count,nedge=edges)
def conclusion(g,count,unique,exhausted=False):
 if exhausted:return dict(status='budget_refused',count=None,path=None,endpoint=None)
 if g['cycles']:return dict(status='cyclic_refusal',count=count,path=None,endpoint=None)
 if g['unresolved']:return dict(status='unresolved_refusal',count=count,path=None,endpoint=None)
 if count==0:return dict(status='no_eligible_path',count=0,path=None,endpoint=None)
 if count>1:return dict(status='ambiguous_paths',count=count,path=None,endpoint=None)
 return dict(status='candidate_only',count=1,path=unique,endpoint=unique[-1][-1])
def dp(g):
 # Backwards DP, exact count by edge-distinct route, not endpoint count.
 d=len(g['layers'])-1;n={(d,node):1 for node in g['layers'][-1]};one={(d,node):() for node in g['layers'][-1]};vis=0
 for j in reversed(range(d)):
  for node in g['layers'][j]:
   state=(j,node);count=0;path=None
   for i,dest in g['adj'].get(state,()):
    vis+=1;c=n[j+1,dest]
    if c and count==0 and c==1:path=((j,i,dest),)+one[j+1,dest]
    elif c:path=None
    count+=c
    if count>MAX_PATHS:return conclusion(g,0,None,True),dict(edge_visits=vis,state_visits=len(n))
   n[state]=count;one[state]=path if count==1 else None
 if not d:return conclusion(g,0,None),dict(edge_visits=vis,state_visits=len(n))
 return conclusion(g,n[0,None],one[0,None]),dict(edge_visits=vis,state_visits=len(n))
def enumerate_paths(g):
 d=len(g['layers'])-1;count=0;unique=None;vis=0;states=0;stack=[(0,None,())]
 if not d:return conclusion(g,0,None),dict(edge_visits=0,state_visits=0)
 while stack:
  j,node,path=stack.pop();states+=1
  if states>MAX_PATHS:return conclusion(g,0,None,True),dict(edge_visits=vis,state_visits=states)
  if j==d:
   count+=1;unique=path if count==1 else None;continue
  for i,dest in reversed(g['adj'].get((j,node),())):
   vis+=1;stack.append((j+1,dest,path+((j,i,dest),)))
 return conclusion(g,count,unique),dict(edge_visits=vis,state_visits=states)
def frame(a,q,g,result):
 data=dict(version='hkb.factor-path-proposal.v1',owner=a.body._namespace(),state=a.state,carrier_authority=a.authority,policy=a.policy_sha,theta_sha=a.theta_sha,manifest_sha=a.manifest_sha,request_sha=sha256(q.wire()).hexdigest(),source_authority=False,execution_permitted=False,result=result,competition=g['comp'],layers=g['layers'],transitions=tuple((j,node,tuple(ts)) for (j,node),ts in sorted(g['adj'].items(),key=lambda x:(x[0][0],x[0][1] or ''))),source_evidence=tuple((j,i,v) for (j,i),v in sorted(g['evidence'].items())),unresolved=g['unresolved'],cycles=g['cycles'])
 wire=encode(data);require(len(wire)<=MAX_WIRE,'path certificate budget');a.current();return wire
class PathPublic:
 def __init__(self,public):require(type(public)is FactorPublic,'actual factor public source required');self.public=public;self._issued=(public,public.body)
 def solve(self,q):
  require((self.public,self.public.body)==self._issued and type(q)is PathCue,'changed path public view')
  p=self.public;a=p.a;state=p._current_authority()
  if state[1] is None or p.retired or state!=a.state:
   return encode(dict(version='hkb.factor-path-refusal.v1',owner=p.body._namespace(),state=state,request_sha=sha256(q.wire()).hexdigest(),status='pending_memory' if state[1] is None else 'rebuild_required' if p.retired else 'stale_factor_index',source_authority=False,execution_permitted=False))
  try:
   g=graph(a,q);r,_=dp(g);return frame(a,q,g,r)
  except (ValueError,TypeError,AttributeError,KeyError,IndexError):
   return encode(dict(version='hkb.factor-path-refusal.v1',owner=p.body._namespace(),state=p._current_authority(),request_sha=sha256(q.wire()).hexdigest(),status='proof_or_budget_refused',source_authority=False,execution_permitted=False))
 def verify(self,prior,q):
  if type(prior)is not bytes:return False
  try:return prior==self.solve(q)
  except (ValueError,TypeError,AttributeError,KeyError,IndexError):return False
