"""Complete factor-conditioned DAG with explicit current directed bridges."""
from deep30strict import *
from bridge31 import BridgeIndex,POLICY,BridgeRecord
from canonical30 import scores_canonical
from public29 import FactorPublic
from carrier29 import CarrierAdapter

def _graph(a,bridges,query,full_matrix=None,route_fn=record_route,allow_unattested=False):
 policy='diagnostic-naive-unattested' if allow_unattested else POLICY
 a.current();bridges.current();require(bridges.a is a and type(query)is PathCue and query.cues[0].width==a.access_width,'foreign bridge/path cue')
 layers=[{None}];adj={};evidence={};bevidence={};unresolved=[];excluded=[];cycles=[];comp=[];anc={None:set()};state_count=1;edges=0
 if a.blocked:return dict(policy=policy,comp=(),layers=((None,),),adj={},evidence={},bridge_evidence={},unresolved=((0,None,'unqualified_factor_roster'),),excluded=(),cycles=(),nstate=1,nedge=0)
 object_desc=dict(zip(a.axes[2],a.banks[2]));context_desc=dict(zip(a.axes[0],a.banks[0]))
 def bridge_ref(r):
  if r.key not in bevidence:
   rr=bridges.read(r) if r.status=='qualified' else None;origin=context_desc.get(r.key[5]);dest=context_desc.get(r.target)
   bevidence[r.key]=dict(record=r.wire(),read=rr,origin_context_descriptor=origin.wire() if origin else None,destination_context_descriptor=dest.wire() if dest else None,source_authority=False,execution_permitted=False)
  return r.key
 for j,cue in enumerate(query.cues):
  p=prepare(a,cue);s=scores_canonical(p,full_matrix);c=competition(p,s);near=c['near'];comp.append(c);nxt=set();nextanc=defaultdict(set)
  require(c['possible']==len(s),'omitted complete Cartesian products')
  for node in sorted(layers[-1],key=lambda x:() if x is None else x):
   state=(j,node);adj[state]=[]
   if p.coverage<COVER or c['rank']['score'] is None or c['rank']['score']<FLOOR:
    unresolved.append((j,node,'cue_abstain'));continue
   ids=tuple(i for i in near if node is None or a.tuple(i)[2]==node[1])
   if not ids:unresolved.append((j,node,'incompatible_object_continuity'));continue
   legal=False
   for i in ids:
    k=a.tuple(i)
    if node is None or k[0]==node[0] or allow_unattested:options=(None,);weak=()
    else:options,weak=bridges.options(node[1],node[0],k[0])
    for wr in weak:
     edges+=1;require(edges<=MAX_EDGES,'bridge path transition budget');legal=True;unresolved.append((j,node,'unqualified_bridge',i,bridge_ref(wr)))
    if not options:
     excluded.append((j,node,i,'no_qualified_direct_object_scoped_bridge'))
     continue
    for br in options:
     legal=True;edges+=1;require(edges<=MAX_EDGES,'bridge path transition budget');bid=None
     if br is not None:
      bid=bridge_ref(br);brproof=bevidence[bid]
      if brproof['origin_context_descriptor'] is None or brproof['destination_context_descriptor'] is None:
       unresolved.append((j,node,'unqualified_bridge_context_descriptor',i,bid));continue
     ok,res=qualify_marker(p,i);eid=(j,i)
     if eid not in evidence:
      r=route_fn(a,k,cue.content) if ok else dict(status='unknown_marker',record=None,proof=None,read=None,target=None);desc=object_desc.get(r['target'])
      evidence[eid]=dict(product=k,rank_id=i,score=float(s[i]),resonances=res,destination_descriptor=desc.wire() if desc else None,**r)
     e=evidence[eid]
     if e['status']!='candidate_only':unresolved.append((j,node,e['status'],i,bid));continue
     target=e['target'];require(type(target)is str,'missing actual target')
     if e['destination_descriptor'] is None:unresolved.append((j,node,'unqualified_destination_descriptor',i,bid));continue
     dest=(k[0],target);edge=(i,bid)
     if target in anc[node]|{k[2]}:cycles.append((j,node,edge,dest))
     adj[state].append((edge,dest));nxt.add(dest);nextanc[dest].update(anc[node]|{k[2]})
   if not legal:unresolved.append((j,node,'no_attested_context_bridge'))
  state_count+=len(nxt);require(state_count<=MAX_STATES,'path state budget');layers.append(nxt);anc=nextanc
 a.current();bridges.current();return dict(policy=policy,comp=tuple(comp),layers=tuple(tuple(sorted(x,key=lambda y:() if y is None else y)) for x in layers),adj=adj,evidence=evidence,bridge_evidence=bevidence,unresolved=tuple(unresolved),excluded=tuple(excluded),cycles=tuple(cycles),nstate=state_count,nedge=edges)
def graph_bridge(a,bridges,query,full_matrix=None,route_fn=record_route):
 return _graph(a,bridges,query,full_matrix,route_fn,False)
def graph_naive_control(a,bridges,query):
 return _graph(a,bridges,query,None,record_route,True)
def frame_bridge(a,bridges,q,g,result):
 require(g.get('policy')==POLICY,'diagnostic graph cannot issue bridge frame')
 data=dict(version='hkb.factor-path-proposal.v3',context_policy=POLICY,owner=a.body._namespace(),state=a.state,carrier_authority=a.authority,policy=a.policy_sha,theta_sha=a.theta_sha,manifest_sha=a.manifest_sha,bridge_manifest_sha=bridges.manifest_sha,bridge_roster_sha=bridges.roster_sha,bridge_roster=tuple(r.wire() for r in bridges.records.values()),request_sha=sha256(q.wire()).hexdigest(),source_authority=False,execution_permitted=False,result=result,competition=g['comp'],layers=g['layers'],transitions=tuple((j,node,tuple(ts)) for (j,node),ts in sorted(g['adj'].items(),key=lambda x:(x[0][0],x[0][1] or ()))),source_evidence=tuple((j,i,v) for (j,i),v in sorted(g['evidence'].items())),bridge_evidence=tuple((k,v) for k,v in sorted(g['bridge_evidence'].items())),excluded=g['excluded'],unresolved=g['unresolved'],cycles=g['cycles'])
 wire=encode(data);require(len(wire)<=MAX_WIRE,'bridge path proof budget');a.current();bridges.current();return wire
class BridgePublic:
 def __init__(self,public):
  require(type(public)is FactorPublic,'actual current factor interface required');self.public=public;self.body=public.body;self.index=BridgeIndex(public.a);self._issued=(public,self.body,self.index);self.retired=False
 def current_surface(self):
  require(self._issued==(self.public,self.body,self.index) and self.public.body is self.body,'changed source bridge public surface');return self.public._current_authority()
 def sync_after_external(self):
  st=self.current_surface()
  if self.retired:return dict(status='rebuild_required',state=st,source_replayed=False)
  f=self.public.sync_after_external()
  if f['status'] in ('pending_memory','rebuild_required'):self.retired=f['status']=='rebuild_required';return f
  if self.index.state==st:
   try:self.index.current();return dict(status='already_current',state=st,source_replayed=False)
   except (ValueError,TypeError,AttributeError,KeyError,IndexError):self.retired=True;return dict(status='rebuild_required',state=st,source_replayed=False)
  try:
   self.index=BridgeIndex(self.public.a);self._issued=(self.public,self.body,self.index);return dict(status='current',state=st,source_replayed=False,factor=f,bridge_roster_sha=self.index.roster_sha,bridge_records=len(self.index.records))
  except (ValueError,TypeError,AttributeError,KeyError,IndexError):
   self.retired=True;return dict(status='rebuild_required',state=st,source_replayed=False)
 def rebuild(self):
  self.current_surface();new=BridgePublic(self.public.rebuild_factor_view());self.retired=True;return new
 def solve(self,q):
  st=self.current_surface();a=self.public.a;require(type(q)is PathCue and q.cues[0].width==a.access_width,'typed bridge path cue')
  def refusal(status):return encode(dict(version='hkb.factor-path-refusal.v3',context_policy=POLICY,owner=self.body._namespace(),state=self.current_surface(),request_sha=sha256(q.wire()).hexdigest(),status=status,source_authority=False,execution_permitted=False))
  if st[1] is None or self.retired or self.public.retired or self.index.state!=st or a.state!=st:return refusal('pending_memory' if st[1] is None else 'rebuild_required' if self.retired or self.public.retired else 'stale_bridge_index')
  try:
   g=graph_bridge(a,self.index,q);r,_=dp_strict(g);return frame_bridge(a,self.index,q,g,r)
  except (ValueError,TypeError,AttributeError,KeyError,IndexError):return refusal('proof_or_budget_refused')
 def verify(self,prior,q):
  if type(prior)is not bytes:return False
  try:return prior==self.solve(q)
  except (ValueError,TypeError,AttributeError,KeyError,IndexError):return False
