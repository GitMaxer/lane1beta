"""Conservative source-context-continuous factor DAG, no implicit context bridges."""
from deep30 import *
from canonical30 import scores_canonical
from dataclasses import replace
from experiments.knowledge_core_unification.hkb.contract import require
POLICY='same-attested-context+qualified-destination/v1'
def graph_strict(a,query,full_matrix=None,route_fn=record_route):
 a.current();require(type(query)is PathCue and query.cues[0].width==a.access_width,'foreign path cue width');layers=[{None}];adj={};evidence={};unresolved=[];cycles=[];comp=[];anc={None:set()};state_count=1;edges=0
 if a.blocked:return dict(comp=(),layers=((None,),),adj={},evidence={},unresolved=((0,None,'unqualified_factor_roster'),),cycles=(),nstate=1,nedge=0)
 object_desc=dict(zip(a.axes[2],a.banks[2]))
 for j,cue in enumerate(query.cues):
  p=prepare(a,cue);s=scores_canonical(p,full_matrix);c=competition(p,s);near=c['near'];comp.append(c);nxt=set();nextanc=defaultdict(set)
  require(c['possible']==len(s),'omitted Cartesian products')
  for node in sorted(layers[-1],key=lambda x:() if x is None else x):
   state=(j,node);adj[state]=[]
   if p.coverage<COVER or c['rank']['score'] is None or c['rank']['score']<FLOOR:
    unresolved.append((j,node,'cue_abstain'));continue
   ids=tuple(i for i in near if node is None or (a.tuple(i)[0],a.tuple(i)[2])==node)
   if not ids:unresolved.append((j,node,'incompatible_context_or_object_continuity'));continue
   for i in ids:
    edges+=1;require(edges<=MAX_EDGES,'path transition budget')
    k=a.tuple(i);ok,res=qualify_marker(p,i);eid=(j,i)
    if eid not in evidence:
     route=route_fn(a,k,cue.content) if ok else dict(status='unknown_marker',record=None,proof=None,read=None,target=None)
     target=route['target'];desc=object_desc.get(target)
     evidence[eid]=dict(product=k,rank_id=i,score=float(s[i]),resonances=res,destination_descriptor=desc.wire() if desc is not None else None,**route)
    e=evidence[eid]
    if e['status']!='candidate_only':unresolved.append((j,node,e['status'],i));continue
    dest=e['target'];require(type(dest)is str,'missing actual target')
    if e['destination_descriptor'] is None:unresolved.append((j,node,'unqualified_destination_descriptor',i));continue
    if dest in anc[node]|{k[2]}:cycles.append((j,node,i,(k[0],dest)))
    nextnode=(k[0],dest);adj[state].append((i,nextnode));nxt.add(nextnode);nextanc[nextnode].update(anc[node]|{k[2]})
  state_count+=len(nxt);require(state_count<=MAX_STATES,'path state budget');layers.append(nxt);anc=nextanc
 a.current();return dict(comp=tuple(comp),layers=tuple(tuple(sorted(x,key=lambda y:() if y is None else y)) for x in layers),adj=adj,evidence=evidence,unresolved=tuple(unresolved),cycles=tuple(cycles),nstate=state_count,nedge=edges)
def strict_result(r):
 if r['status']=='candidate_only':
  require(type(r['endpoint'])is tuple and len(r['endpoint'])==2,'source-context endpoint shape')
  return r|dict(endpoint=r['endpoint'][1],context=r['endpoint'][0])
 return r|dict(context=None)
def dp_strict(g):
 r,stats=dp(g);return strict_result(r),stats
def enum_strict(g):
 r,stats=enumerate_paths(g);return strict_result(r),stats
def frame_strict(a,q,g,result):
 data=dict(version='hkb.factor-path-proposal.v2',context_policy=POLICY,owner=a.body._namespace(),state=a.state,carrier_authority=a.authority,policy=a.policy_sha,theta_sha=a.theta_sha,manifest_sha=a.manifest_sha,request_sha=sha256(q.wire()).hexdigest(),source_authority=False,execution_permitted=False,result=result,competition=g['comp'],layers=g['layers'],transitions=tuple((j,node,tuple(ts)) for (j,node),ts in sorted(g['adj'].items(),key=lambda x:(x[0][0],x[0][1] or ()))),source_evidence=tuple((j,i,v) for (j,i),v in sorted(g['evidence'].items())),unresolved=g['unresolved'],cycles=g['cycles'])
 wire=encode(data);require(len(wire)<=MAX_WIRE,'path certificate budget');a.current();return wire
class StrictPathPublic(PathPublic):
 def solve(self,q):
  require((self.public,self.public.body)==self._issued and type(q)is PathCue,'changed path public view')
  p=self.public;a=p.a;state=p._current_authority();require(q.cues[0].width==a.access_width,'foreign path cue width')
  def refusal(status):return encode(dict(version='hkb.factor-path-refusal.v2',context_policy=POLICY,owner=p.body._namespace(),state=p._current_authority(),request_sha=sha256(q.wire()).hexdigest(),status=status,source_authority=False,execution_permitted=False))
  if state[1] is None or p.retired or state!=a.state:return refusal('pending_memory' if state[1] is None else 'rebuild_required' if p.retired else 'stale_factor_index')
  try:
   g=graph_strict(a,q);r,_=dp_strict(g);return frame_strict(a,q,g,r)
  except (ValueError,TypeError,AttributeError,KeyError,IndexError):return refusal('proof_or_budget_refused')
