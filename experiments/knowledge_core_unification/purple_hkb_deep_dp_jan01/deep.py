"""Exact shared state-path certificates; count edge-distinct walks, refuse unresolved/cycles."""
from collections import defaultdict,Counter
from hashlib import sha256
from factor import sha
from lineage import full
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.hkb.content_search import distance
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.body import _receipt,_id
from experiments.knowledge_core_unification.purple_hkb_complete_issuance_jan01.interval import error_bound
from panel import PRED,ROLES,TERM,TR
CAP=250000;MAX_STATES=4096;MAX_EDGES=16384;MAX_RAW=65536;MAX_WIRE=2<<20;THRESHOLD=.0008;EPS=error_bound(.5)

class Index:
 def __init__(self,body,scope):
  self.body=body;self.owner=body.owner;self.scope=scope;body._source_ready();self.state=body._state();require(self.state[1] is not None,'source memory pending');self.raw=defaultdict(list);post=defaultdict(Counter);raw_count=0
  for pin,row in self.owner._active.values():
   require(self.owner._atlas.current(self.owner._owner,pin),'stale active source receipt')
   if row.scope!=scope or row.predicate not in (*PRED,TERM):continue
   raw_count+=1;require(raw_count<=MAX_RAW,'raw source budget')
   for p in self.owner._keys(row):post[p][_id(row.scope,row.event)]+=1
   pair=self.owner.roles[row.predicate]
   if row.present:self.raw[(row.scope,row.context,row.time,row.predicate,pair[0],row.left,pair[1])].append((row.right,_receipt(pin),row.event))
  expected={p:dict(v) for p,v in body.gate.incidence.postings.items() if v and p[0]==scope and p[3] in (*PRED,TERM)};require({p:dict(v) for p,v in post.items()}==expected,'incomplete raw incidence roster');self.cache={};self.term_cache={};self.reads=0;self.terminal_reads=0;self.current()
 def current(self):self.body._source_ready();require(self.body._state()==self.state,'stale source generation')
 def edge(self,ctx,node,pred):
  self.current();require(pred in PRED and self.owner.roles[pred]==ROLES,'unknown typed role');key=(self.scope,ctx,7,pred,ROLES[0],node,ROLES[1]);
  if key not in self.cache:
   f=full(self.owner,key);e=f.evidence;raw=tuple(sorted(self.raw.get(key,())));proof=dict(key=key,status=e.status,target=e.identity,pins=e.pins,events=e.events,groups=e.groups,raw=raw,paired_sha=sha(f.paired.rows));valid=e.status=='observed' and e.identity is not None and len(e.groups)>=2 and bool(e.pins)
   if valid and any(r[0]!=e.identity for r in raw):valid=False;proof['status']='unqualified_competitor'
   self.cache[key]=(e.identity if valid else None,proof);self.reads+=1
  return self.cache[key]
 def terminal(self,ctx,node):
  self.current();key=(self.scope,ctx,7,TERM,TR[0],node,TR[1]);
  if key not in self.term_cache:
   f=full(self.owner,key);e=f.evidence;proof=dict(key=key,status=e.status,target=e.identity,pins=e.pins,events=e.events,groups=e.groups,paired_sha=sha(f.paired.rows));flat=f.paired if e.status=='observed' and f.paired.rows else None;geom=None
   if flat is not None:
    read=self.body.read(_probe(key).wire());require(read.factual['pins']==e.pins and read.factual['status']==e.status and self.body.verify_read(read,_probe(key).wire()),'terminal source read proof mismatch');proof['geometry_status']=read.geometry['status'];proof['geometry_proof']=read.geometry['proof']
    if read.geometry['status']=='recovered':
     require(tuple(read.geometry['address'])==key,'terminal geometry address');levels=dict(read.geometry['levels']);geom=Field(tuple((i,levels[i],tuple(w)) for i,w in read.geometry['relations']))
   self.term_cache[key]=(flat,geom,proof);self.terminal_reads+=1
  return self.term_cache[key]

def graph(index,q):
 index.current();require(q['depth'] in (4,6,8) and len(q['schedule'])==q['depth'],'bounded depth');require(len(q['contexts'])<=2 and len(set(q['contexts']))==len(q['contexts']),'context roster');layers=[set() for _ in range(q['depth']+1)];anc={};roots=[];trans={};unresolved=[];cycles=[];source={};terminals={};sourceids={};state_count=0;edge_count=0
 def source_id(proof):
  k=tuple(proof['key']);i=sourceids.get(k)
  if i is None:i=len(sourceids);sourceids[k]=i;source[i]=proof
  else:require(source[i]==proof,'same source proof changed')
  return i
 for ctx in q['contexts']:
  s=(ctx,q['start'],0);roots.append(s);layers[0].add(s);anc[s]={q['start']};state_count+=1
 for depth in range(q['depth']):
  allowed=q['schedule'][depth];require(allowed and len(set(allowed))==len(allowed) and set(allowed)<=set(PRED),'invalid alternative roster')
  for s in sorted(layers[depth]):
   ctx,node,_=s;trans[s]=[]
   for pred in sorted(allowed):
    edge_count+=1;require(edge_count<=MAX_EDGES,'edge graph budget');target,proof=index.edge(ctx,node,pred);i=source_id(proof)
    if target is None:unresolved.append((s,pred,i,proof['status']));continue
    dst=(ctx,target,depth+1);trans[s].append((i,dst));
    if dst not in layers[depth+1]:state_count+=1;require(state_count<=MAX_STATES,'state graph budget');layers[depth+1].add(dst)
    if target in anc[s]:cycles.append((s,i,dst,target))
    anc.setdefault(dst,set()).update(anc[s]|{target})
 for s in sorted(layers[-1]):
  ctx,node,_=s;flat,geom,proof=index.terminal(ctx,node);i=source_id(proof);valid=False;ds=None;dg=None;coverage=None;uncertain=False
  if flat is None or geom is None:unresolved.append((s,TERM,i,proof.get('geometry_status',proof['status'])))
  else:
   ds,c,_=distance(q['cue'],flat,.5);dg,g,_=distance(q['cue'],geom,.5);coverage=c;require(ds is not None and dg is not None and c==g and abs(ds-dg)<=EPS,'source geometry metric parity');uncertain=abs(ds-THRESHOLD)<=EPS
   if uncertain:unresolved.append((s,TERM,i,'numerical_boundary'))
   else:valid=c>=1. and ds<=THRESHOLD
  terminals[s]=dict(source=i,eligible=valid,flat_score=ds,geometry_score=dg,coverage=coverage,uncertain=uncertain)
 index.current();return dict(roots=tuple(roots),layers=tuple(tuple(sorted(x)) for x in layers),trans=trans,terminals=terminals,sources=source,unresolved=tuple(unresolved),cycles=tuple(cycles),ancestor_count=sum(len(x) for x in anc.values()))

def conclude(g,count,unique,exhausted=False):
 if exhausted:return dict(status='budget_refused',count=None,path=None)
 if g['cycles']:return dict(status='cyclic_refusal',count=count,path=None)
 if g['unresolved']:return dict(status='unresolved_refusal',count=count,path=None)
 if count==0:return dict(status='no_eligible_path',count=0,path=None)
 if count>1:return dict(status='ambiguous_paths',count=count,path=None)
 return dict(status='candidate_only',count=1,path=unique)

def dp(g):
 counts={};unique={};ops=0
 for s,end in g['terminals'].items():counts[s]=int(end['eligible']);unique[s]=() if counts[s] else None
 for layer in reversed(g['layers'][:-1]):
  for s in layer:
   n=0;one=None
   for i,dst in g['trans'][s]:
    ops+=1;c=counts[dst]
    if c:
     if n==0 and c==1:one=(i,)+unique[dst]
     else:one=None
     n+=c
   counts[s]=n;unique[s]=one if n==1 else None
 count=sum(counts[s] for s in g['roots']);root=next((s for s in g['roots'] if counts[s]),None);one=(root,unique[root]) if count==1 else None;return conclude(g,count,one),counts,dict(ops=ops,states=len(counts))

def enumerate_paths(g,bound=False,cap=CAP,emit_paths=True):
 reachable=None;bound_ops=0
 if bound:
  reachable={s:e['eligible'] for s,e in g['terminals'].items()}
  for lay in reversed(g['layers'][:-1]):
   for s in lay:
    vals=[reachable[dst] for _,dst in g['trans'][s]];bound_ops+=len(vals);reachable[s]=any(vals)
 count=visited=pruned=0;first=None;wire=2;path=[];ph=sha256();maxdepth=0;exhausted=False
 def walk(s,root):
  nonlocal count,visited,pruned,first,wire,maxdepth,exhausted
  if exhausted:return
  if bound and not reachable[s]:pruned+=1;return
  visited+=1;maxdepth=max(maxdepth,len(path));
  if visited>cap:exhausted=True;return
  if s in g['terminals']:
   if g['terminals'][s]['eligible']:
    if emit_paths:
     raw=encode((g['roots'].index(root),tuple(path)));wire+=len(raw)+int(count>0);ph.update(len(raw).to_bytes(4,'big'));ph.update(raw)
    count+=1
    if count==1:first=(root,tuple(path))
   return
  for i,dst in g['trans'][s]:path.append(i);walk(dst,root);path.pop()
 for s in g['roots']:walk(s,s)
 return conclude(g,count,first,exhausted),dict(visited=visited,pruned=pruned,bound_ops=bound_ops,depth=maxdepth,path_list_bytes=wire if emit_paths else None,path_digest=ph.hexdigest() if emit_paths else None,exhausted=exhausted)

def wire(index,q,g,result,counts):
 # Transparent proof DAG, exact edge-distinct path reconstruction by traversal.
 states=[s for layer in g['layers'] for s in layer];sid={s:i for i,s in enumerate(states)};edges=[]
 for s in states:
  if s in g['trans']:edges.append((sid[s],[(i,sid[dst]) for i,dst in g['trans'][s]]))
 end=[(sid[s],v) for s,v in sorted(g['terminals'].items())];source=[g['sources'][i] for i in sorted(g['sources'])];payload=dict(version='purple.deep-path-dp.v1',owner=index.body._namespace(),state=index.state,request_sha=sha((q['depth'],q['contexts'],q['start'],q['schedule'],q['cue'].rows)),roots=[sid[s] for s in g['roots']],states=states,edges=edges,terminals=end,proofs=source,counts=[counts[s] for s in states],unresolved=[(sid[s],p,i,status) for s,p,i,status in g['unresolved']],cycles=[(sid[s],i,sid[dst],j) for s,i,dst,j in g['cycles']],result=result,path_count_meaning='eligible_walks_not_simple_paths' if g['cycles'] else 'distinct_qualified_edge_paths',source_authority=False,execution_permitted=False);raw=encode(payload);require(len(raw)<=MAX_WIRE,'proof wire budget');return raw

def verify(body,scope,q,raw):
 require(type(raw)is bytes and 0<len(raw)<=MAX_WIRE,'proof wire budget');i=Index(body,scope);g=graph(i,q);r,c,_=dp(g);require(wire(i,q,g,r,c)==raw,'stale or incomplete shared path proof');return r


def safe_dp(body,scope,q):
 try:
  index=Index(body,scope);g=graph(index,q);r,c,_=dp(g);raw=wire(index,q,g,r,c);return r|dict(proof=raw,source_authority=False,execution_permitted=False)
 except (ValueError,TypeError,KeyError,AttributeError,IndexError) as e:return dict(status='budget_refused' if 'budget' in str(e) else 'unqualified_source_or_query',count=None,path=None,source_authority=False,execution_permitted=False)
