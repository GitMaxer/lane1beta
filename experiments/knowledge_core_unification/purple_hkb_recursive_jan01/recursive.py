"""Complete bounded HKB layered re-access; no beam can certify a singleton."""
from collections import defaultdict
from dataclasses import dataclass,field,asdict
from hashlib import sha256
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody,_id
from experiments.knowledge_core_unification.hkb.contract import encode,require,name
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.content_search import distance
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.hkb.joint import factual
from uncertainty import BatchBank
from prior_dag import Step,probe,Budget

FROZEN={'max_score':.0008,'min_margin':.035,'min_coverage':1.,'min_context_gap':.02}
@dataclass(frozen=True)
class Layer:
 options:tuple
 cue:Field|None=None
 required_target:str|None=None
 def __post_init__(self):
  require(type(self.options)is tuple and 1<=len(self.options)<=8 and len(set(self.options))==len(self.options) and all(type(s)is Step for s in self.options),'explicit bounded route alternatives')
  if self.cue is not None:require(type(self.cue)is Field and bool(self.cue.rows),'typed content cue')
  if self.required_target is not None:name(self.required_target)
@dataclass(frozen=True)
class Request:
 starts:tuple
 layers:tuple
 def __post_init__(self):
  require(type(self.starts)is tuple and 1<=len(self.starts)<=16 and len(set(self.starts))==len(self.starts),'explicit starts')
  for x in self.starts:name(x)
  require(type(self.layers)is tuple and 1<=len(self.layers)<=4 and all(type(x)is Layer for x in self.layers),'bounded recursive depth')
@dataclass(frozen=True)
class Path:
 nodes:tuple
 edges:tuple
 keys:tuple
 status:str='complete'
 reason:tuple=()
@dataclass(frozen=True)
class CueCert:
 status:str
 winner:tuple|None
 candidates:tuple
 score:float|None
 margin:float|None
 context_gap:float|None
 scope:tuple
@dataclass(frozen=True)
class Outcome:
 status:str
 proposal:tuple|None=None
 completed:tuple=()
 unresolved:tuple=()
 excluded:tuple=()
 cue_certificates:tuple=()
@dataclass(frozen=True)
class Result:
 status:str
 epoch:int
 generation:str
 query_sha:str
 outcomes:tuple=()
 probes:tuple=()
 edges:tuple=()
 computed:int=0
 requested:int=0
 cue_builds:int=0
 cue_uses:int=0
 source_postings:int=0
 execution_permitted:bool=field(default=False,init=False)
 source_authority:bool=field(default=False,init=False)
 version:str=field(default='hkb.recursive_reaccess.v1',init=False)
 def semantic(self):return self.status,self.epoch,self.generation,self.query_sha,self.outcomes,self.probes,self.edges
 def wire(self):
  d={k:v for k,v in vars(self).items() if k not in ('outcomes','probes','edges')}
  certificates={};outcomes=[]
  for o in self.outcomes:
   payload=asdict(o);refs=[]
   for cert in o.cue_certificates:
    if cert is None:refs.append(None);continue
    value=asdict(cert);cid=sha256(encode(value)).hexdigest();certificates[cid]=value;refs.append(cid)
   payload['cue_certificates']=refs;outcomes.append(payload)
  return encode(d|{'outcomes':outcomes,'cue_table':certificates,'probes':[{'key':p.key,'status':p.status,'id':p.id,'edges':[e.id for e in p.edges],'pins':p.pins,'events':p.events} for p in self.probes],'edges':[asdict(e)|{'id':e.id} for e in self.edges]})

class Session:
 def __init__(self,body,seal,expected_owner=None):
  require(type(body)is KnowledgeBody,'typed source owner');self.body=body;self.seal=seal;self.owner=body if expected_owner is None else expected_owner
  self.epoch=body._atlas.epoch;self.generation=seal.memory.generation
 def live(self):
  m=self.seal.memory
  if self.owner is not self.body or m.owner is not self.body:return 'foreign'
  if self.body._atlas.epoch!=self.epoch or not m.current():return 'stale'
  if m.generation!=self.generation or not m.content_current() or m.pages is not self.seal._pages:return 'interference'
 def query(self,requests,*,strategy='recursive',max_probes=4096,max_paths=256,max_edges=8192,max_cues=256,hook=None):
  require(type(requests)is tuple and 1<=len(requests)<=1024 and all(type(q)is Request for q in requests),'bounded requests')
  require(strategy in ('recursive','flat','uncached'),'strategy')
  require(all(type(v)is int and 1<=v<=16384 for v in (max_probes,max_paths,max_edges,max_cues)),'bounded positive limits')
  req=sha256(encode([[asdict(r) for r in requests],self.epoch,self.generation,max_probes,max_paths,max_edges,max_cues])).hexdigest()
  def finish(status,outcomes=(),probes=(),edges=(),computed=0,requested=0,cue_builds=0,cue_uses=0,source_postings=0):return Result(status,self.epoch,self.generation,req,tuple(outcomes),tuple(probes),tuple(edges),computed,requested,cue_builds,cue_uses,source_postings)
  if self.live():return finish(self.live())
  b=self.body;postings=defaultdict(set);contexts=defaultdict(set)
  for pin,row in b._active.values():
   if not b._atlas.current(b._owner,pin):return finish('interference')
   for key in b._keys(row):postings[key].add(_id(row.scope,row.event))
   contexts[(row.scope,row.time)].add(row.context)
  # Whole current incidence directory completeness, not just returned hits.
  if {k:set(v) for k,v in b._postings.items() if v}!={k:set(v) for k,v in postings.items()}:return finish('interference')
  cache={};edge_table={};cue_cache={};bank_cache={};computed=used=cbuild=cuse=0;outcomes=[]
  def get(step,source):
   nonlocal computed,used
   used+=1;key=step.key(source)
   if key not in cache or strategy=='uncached':
    if computed>=max_probes:raise Budget
    p=probe(b,step,source,postings if strategy=='flat' else b._postings);computed+=1
    if p.status=='budget_exhausted':raise Budget
    if key in cache and cache[key]!=p:raise ValueError('interference')
    cache[key]=p
    for e in p.edges:
     if e.id not in edge_table:
      if len(edge_table)>=max_edges:raise Budget
      edge_table[e.id]=e
   return cache[key]
  def bank(step):
   k=(step.location,step.predicate,step.from_role,step.to_role)
   if k in bank_cache and strategy!='uncached':return bank_cache[k]
   if len(bank_cache)>=max_cues and k not in bank_cache:raise Budget
   # Direct source control independently enumerates every possible incidence.
   prefix=(*step.location,step.predicate,step.from_role); fields={};proofs={}
   for key in sorted(k for k in postings if k[:5]==prefix):
    full=key+(step.to_role,);q=_probe(full);f=factual(b,q);ex=b.read(q.wire(),exhaustive=True)
    a=f.evidence;names=('status','identity','anchor','events','groups','pins','intervals','facets')
    if a.status=='budget_exhausted':raise Budget
    if any(getattr(a,n)!=getattr(ex,n) for n in names):raise ValueError('interference')
    if f.paired.rows:fields[full]=f.paired;proofs[full]=tuple(a.pins)
   if len(fields)>64:raise Budget
   if strategy=='flat':value=(fields,proofs)
   else:
    bb=BatchBank(self.seal,b,step.location,step.predicate,step.from_role,step.to_role)
    if bb.status=='budget':raise Budget
    if bb.status not in ('ready','unknown'):raise ValueError(bb.status)
    if set(bb.storage)!=set(fields):raise ValueError('interference')
    value=(bb.storage,{k:bb.proofs[k][1] for k in fields})
   bank_cache[k]=value;return value
  def cuecert(layer):
   nonlocal cbuild,cuse
   if layer.cue is None:return None
   key=sha256(encode(asdict(layer))).hexdigest();cuse+=1
   if key in cue_cache and strategy!='uncached':return cue_cache[key]
   if cbuild>=max_cues:raise Budget
   cbuild+=1;choices=set(layer.options)
   # Complete plausible context competitors for each allowed role/predicate.
   for step in layer.options:
    for ctx in contexts[(step.location[0],step.location[2])]:
     choices.add(Step((step.location[0],ctx,step.location[2]),step.predicate,step.from_role,step.to_role))
   if len(choices)>32:raise Budget
   rows=[];scope=[]
   for step in sorted(choices,key=lambda st:(st.location,st.predicate,st.from_role,st.to_role)):
    fields,proofs=bank(step);scope.append((step.location,step.predicate,step.from_role,step.to_role))
    for k,f in fields.items():
     d,c,_=distance(layer.cue,f)
     if d is not None and c>=.5:rows.append((k,d,c,proofs[k]))
   rows.sort(key=lambda r:(round(r[1],12),-r[2],r[0]));scope=tuple(scope)
   if not rows:cert=CueCert('unknown_cue',None,(),None,None,None,scope)
   else:
    # Match exact metric to 1e-10: canonicalize output for source/HD floating representation.
    rows=tuple((k,round(float(d),10),float(c),p) for k,d,c,p in rows)
    best=rows[0];margin=round(rows[1][1]-best[1],10) if len(rows)>1 else 1.
    alternatives=[r[1] for r in rows if r[0][:2]!=best[0][:2]]
    # No rival source = no unproven gap; this project compares known alternatives.
    gap=round(min(alternatives)-best[1],10) if alternatives else None
    eligible=any(best[0][:5]==(*st.location,st.predicate,st.from_role) and best[0][6]==st.to_role for st in layer.options)
    ok=eligible and best[1]<=FROZEN['max_score'] and margin>=FROZEN['min_margin'] and best[2]>=FROZEN['min_coverage'] and gap is not None and gap>=FROZEN['min_context_gap']
    cert=CueCert('candidate_only' if ok else 'uncertain',best[0] if ok else None,rows,best[1],margin,gap,scope)
   cue_cache[key]=cert;return cert
  try:
   for q in requests:
    if self.live():return finish(self.live())
    certs=tuple(cuecert(layer) for layer in q.layers)
    active=[Path((source,),(),()) for source in q.starts];unresolved=[];excluded=[]
    for i,layer in enumerate(q.layers):
     nxt=[]
     for branch in active:
      options=[]
      for step in layer.options:
       if branch.keys and (step.location[:2]!=branch.keys[-1][:2] or step.location[2]<branch.keys[-1][2]):continue
       options.append(step)
      if not options:
       unresolved.append(Path(branch.nodes,branch.edges,branch.keys,'unresolved',(i,'episode_or_time')))
      for step in options:
       p=get(step,branch.nodes[-1]);
       if hook is not None:hook(i,p)
       if self.live():return finish(self.live())
       # All ambiguous events must be qualified; an unresolved weak/absent
       # competitor cannot disappear because another branch is geometrically good.
       if p.status not in ('observed','ambiguous') or len(p.edges)!=len(p.events) or not p.edges:
        unresolved.append(Path(branch.nodes,branch.edges,branch.keys,'unresolved',(i,p.status,p.id)))
       for edge in p.edges:
        new=Path(branch.nodes+(edge.target,),branch.edges+(edge.id,),branch.keys+(edge.key,))
        if edge.target in branch.nodes:
         unresolved.append(Path(new.nodes,new.edges,new.keys,'unresolved',(i,'cycle',p.id)))
        else:nxt.append(new)
       if len(nxt)+len(unresolved)+len(excluded)>max_paths:raise Budget
     active=nxt
     if not active:break
    # Do NOT beam prune by cue while walking; complete all alternatives first.
    selected=[];compatible=[]
    for branch in active:
     why=[];uncertain=False
     for i,(layer,cert) in enumerate(zip(q.layers,certs)):
      if layer.required_target is not None and branch.nodes[i+1]!=layer.required_target:why.append((i,'explicit_target_mismatch'))
      if cert is not None:
       if cert.status!='candidate_only':uncertain=True
       elif branch.keys[i]!=cert.winner:why.append((i,'cue_candidate_mismatch'))
     if why:excluded.append(Path(branch.nodes,branch.edges,branch.keys,'cue_excluded',tuple(why)))
     else:
      compatible.append(branch)
      if not uncertain:selected.append(branch)
    if unresolved:status='unresolved'
    elif len(compatible)>1:status='ambiguous'
    elif len(selected)==1 and len(compatible)==1:status='candidate_only'
    elif compatible:status='uncertain_cue'
    else:status='no_compatible_path'
    prop=selected[0].nodes if status=='candidate_only' else None
    outcomes.append(Outcome(status,prop,tuple(compatible),tuple(unresolved),tuple(excluded),certs))
  except Budget:return finish('budget')
  except ValueError:return finish('interference')
  if self.live():return finish(self.live())
  return finish('complete',outcomes,sorted(cache.values(),key=lambda z:z.key),sorted(edge_table.values(),key=lambda z:z.id),computed,used,cbuild,cuse,len(postings))
 def verify_current(self,prior,requests,**limits):return type(prior)is Result and prior.status=='complete' and prior.semantic()==self.query(requests,**limits).semantic()
