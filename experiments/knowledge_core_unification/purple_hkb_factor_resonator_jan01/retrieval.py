"""Bounded recurrent path proposal, never certificate; exact source competitors."""
from dataclasses import dataclass,asdict,field
from collections import defaultdict,Counter
from hashlib import sha256
import itertools,math,time
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.hkb.body import _receipt,_id
from experiments.knowledge_core_unification.hkb.superposition import _probe,Slot
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hkb.content_search import distance
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.microfield.geometry import VERTICES
from factor import metric
from prior_dag import Step,probe
from panel import FACTORS,ROLES
from world import DROLES,IROLES,FACETS
END_MAX=.015;END_MARGIN=.10;OBJ_MAX=.015;CAP_PROBES=256;CAP_PATHS=512;CAP_METRIC=128;MAX_ITER=8;TEMP=.25

def same(a,b):return all(getattr(a,k)==getattr(b,k) for k in ('status','identity','anchor','events','groups','pins','intervals','facets'))
@dataclass(frozen=True)
class Path:
 id:str
 nodes:tuple
 context:str
 role:str
 edges:tuple
 c_key:tuple
 factor_cost:float
 lower:float
 endpoint_valid:bool
 factors:tuple
@dataclass(frozen=True)
class Preparation:
 status:str
 state:tuple
 support:tuple
 unresolved:tuple
 paths:tuple
 probes:tuple
 fields:dict=field(repr=False,compare=False)
 descriptor_receipts:tuple=()
 input_receipts:tuple=()
 def wire(self):
  # Unique source probes and proof DAG plus endpoint field witnesses; no hidden
  # factual authority and all considered paths/lower bounds included.
  return encode(dict(version='purple.factor-preflight.v1',status=self.status,state=self.state,support=self.support,unresolved=self.unresolved,paths=[asdict(x) for x in self.paths],probes=[dict(key=p.key,status=p.status,id=p.id,pins=p.pins,events=p.events,edges=[asdict(e)|{'id':e.id} for e in p.edges]) for p in self.probes],descriptor_receipts=self.descriptor_receipts,input_receipts=self.input_receipts,content_fields=[dict(key=k,rows=f.paired.rows,groups=f.evidence.groups,pins=f.evidence.pins,proof=Slot.from_facts(k,f).proof) for k,f in sorted(self.fields.items())],source_authority=False,execution_permitted=False))
class Budget(Exception):pass

def prepare(body,reg,scope,clock,sample,theta,policies):
 owner=body.owner;body._source_ready();state=body._state();input_receipts=[];desc_receipts=[];support=[];unresolved=[];paths=[];pcache={};fields={};post=defaultdict(Counter)
 def end(status):return Preparation(status,state,tuple(support),tuple(unresolved),tuple(paths),tuple(sorted(pcache.values(),key=lambda z:z.key)),fields,tuple(desc_receipts),tuple(input_receipts))
 for pin,row in owner._active.values():
  if not owner._atlas.current(owner._owner,pin):return end('interference')
  for k in owner._keys(row):post[k][_id(row.scope,row.event)]+=1
 if {k:dict(v) for k,v in post.items()}!={k:dict(v) for k,v in owner._postings.items()}:return end('interference')
 for factor,key,value,pins in zip(FACTORS,sample.marker_keys,sample.marker_fields,sample.marker_pins):
  if (key[3],key[4],key[6])!=(f'{factor}-input',*IROLES):return end('marker_unqualified')
  q=_probe(key);f=factual(owner,q);e=owner.read(q.wire(),exhaustive=True)
  if f.evidence.status!='observed' or not same(f.evidence,e) or f.paired.rows!=value.rows or set(f.evidence.pins)!=set(pins):return end('marker_unqualified')
  input_receipts.append((factor,key,f.evidence.pins))
 contexts=sorted({k[1] for k in post if k[0]==scope and k[2]==clock and k[3]=='a'});objects=sorted({k[5] for k in post if k[0]==scope and k[2]==clock and k[3]=='a' and k[4]=='agent'});roles=owner.roles['b'];roster={'object':objects,'context':contexts,'role':roles};supports={}
 for factor,value in zip(FACTORS[:3],sample.marker_fields[:3]):
  weights=(1/8,)*8 if factor=='object' else theta.weights[factor];max_d=OBJ_MAX if factor=='object' else policies[factor]['policy']['max_distance'];coverage=1. if factor=='object' else policies[factor]['policy']['min_coverage'];qualified=[];veto=[];allrows=[]
  for identity in roster[factor]:
   key=(*reg,f'{factor}-descriptor',DROLES[0],identity,DROLES[1]);q=_probe(key);f=factual(owner,q);ex=owner.read(q.wire(),exhaustive=True)
   if not same(f.evidence,ex):return end('interference')
   valid=f.evidence.status=='observed' and f.paired.mask==sum(1<<j for j in FACETS) and not f.conflict_mask and not f.insufficient_mask
   if valid:
    d,c=metric(value,f.paired,weights);eligible=d is not None and d<=max_d and c>=coverage
    allrows.append((identity,d,c,eligible));desc_receipts.append((factor,key,f.evidence.pins,f.paired.rows))
    if eligible:qualified.append((identity,d/max_d))
   else:
    # Unqualified raw possibilities only veto; never become proposals.
    raw=[]
    for pin,row in owner._active.values():
     if row.chart_key!=(*reg,f'{factor}-descriptor') or row.left!=identity or not row.present or row.after_levels is None:continue
     levels=dict(row.after_levels);v=Field(tuple((i,levels[i],w) for i,w in row.after if i in levels));d,c=metric(value,v,weights);raw.append((_receipt(pin),v.rows))
     if d is not None and d<=max_d and c>=coverage:veto.append((identity,d,c,_receipt(pin)))
    allrows.append((identity,None,None,False));desc_receipts.append((factor,key,f.evidence.pins,tuple(raw)))
  support.append((factor,tuple(allrows),tuple(veto)))
  if veto:unresolved.extend((factor,'unqualified_descriptor',v) for v in veto)
  supports[factor]=qualified
 if unresolved:return end('unresolved')
 if any(not x for x in supports.values()):return end('factor_abstain')
 def get(step,source):
  k=step.key(source)
  if k not in pcache:
   if len(pcache)>=CAP_PROBES:raise Budget
   p=probe(owner,step,source,post);pcache[k]=p
   if p.status=='budget_exhausted':raise Budget
  return pcache[k]
 def checked(step,source,prefix):
  p=get(step,source)
  # No unsupported alternative may erase competitor, even if a different
  # complete path ranks well. Geometry support is not factual refutation.
  if p.status not in ('observed','ambiguous') or not p.edges or len(p.edges)!=len(p.events):unresolved.append((prefix,p.status,p.id))
  return p.edges
 try:
  for (obj,oc),(context,cc),(role,rc) in itertools.product(supports['object'],supports['context'],supports['role']):
   location=(scope,context,clock);a=Step(location,'a',*ROLES);b=Step(location,'b',role,ROLES[1-ROLES.index(role)]);c=Step(location,'c',*ROLES)
   for e1 in checked(a,obj,(obj,context,role)):
    if e1.target==obj:unresolved.append(((obj,context,role,e1.target),'cycle',e1.id));continue
    for e2 in checked(b,e1.target,(obj,context,role,e1.target)):
     if e2.target in (obj,e1.target):unresolved.append(((obj,context,role,e1.target,e2.target),'cycle',e2.id));continue
     for e3 in checked(c,e2.target,(obj,context,role,e1.target,e2.target)):
      nodes=(obj,e1.target,e2.target,e3.target)
      if len(set(nodes))!=4:unresolved.append((nodes,'cycle',e3.id));continue
      k=e3.key
      if k not in fields:
       fq=_probe(k);f=factual(owner,fq);ex=owner.read(fq.wire(),exhaustive=True)
       if not same(f.evidence,ex):return end('interference')
       if f.evidence.status!='observed' or not f.paired.rows or f.evidence.identity!=e3.target or f.evidence.pins!=e3.pins:unresolved.append((nodes,'endpoint_field_unqualified',e3.id));continue
       fields[k]=f
      f=fields[k];q=sample.marker_fields[3];mapping=dict((i,(l,w)) for i,l,w in f.paired.rows);full=all(i in mapping for i,l,w in q.rows)
      # Conservative nonnegative two-facet lower bound of full normalized
      # scalar. No page decode or endpoint answer guessed to compute bound.
      part=0.
      if full:
       for i,l,w in q.rows[:2]:
        lev,v=mapping[i];diff=(np.asarray(w)-v)@VERTICES;part+=.5*float(diff@diff)/3.+.5*((l-lev)/63.)**2
       part=max(0.,part/len(q.rows)-1e-10)
      cost=oc+cc+rc;ids=(e1.id,e2.id,e3.id);pid=sha256(encode([nodes,context,role,ids])).hexdigest();paths.append(Path(pid,nodes,context,role,ids,k,cost,cost+part/END_MAX,full,(obj,context,role,e1.target,e2.target,e3.target)))
      if len(paths)>CAP_PATHS:raise Budget
 except Budget:return end('budget')
 body._source_ready()
 if body._state()!=state:return end('stale')
 if unresolved:return end('unresolved')
 return end('ready' if paths else 'unknown_paths')

@dataclass(frozen=True)
class Resonator:
 status:str
 proposal:str|None
 iterations:int
 marginals:tuple
 mixed_argmax_valid:bool
 work:int

def resonate(prep,max_iter=MAX_ITER):
 """Damped synchronous sparse factor messages over actual path compatibility.
 No averaged path/source field, proposal only; exact certificate below.
 """
 require(type(max_iter)is int and 1<=max_iter<=MAX_ITER,'bounded recurrence iterations')
 if prep.status!='ready':return Resonator(prep.status,None,0,(),False,0)
 paths=[p for p in prep.paths if p.endpoint_valid]
 if not paths:return Resonator('no_paths',None,0,(),False,0)
 labels=[tuple(sorted(set(p.factors[j] for p in paths))) for j in range(6)];indices=np.array([[labels[j].index(p.factors[j]) for j in range(6)] for p in paths],dtype=int);lb=np.array([p.lower for p in paths]);lik=np.exp(-(lb-lb.min())/TEMP);beliefs=[np.ones(len(z))/len(z) for z in labels];prev=None;stable=0;work=0;converged=False
 for iteration in range(1,max_iter+1):
  nxt=[]
  for j,old in enumerate(beliefs):
   product=lik.copy()
   for k,v in enumerate(beliefs):
    if k!=j:product*=v[indices[:,k]]
   message=np.bincount(indices[:,j],weights=product,minlength=len(old));work+=len(paths)
   if float(message.sum())<=1e-300:return Resonator('nonconverged',None,iteration,(),False,work)
   message/=message.sum();nxt.append(.5*old+.5*message)
  change=max(float(np.max(np.abs(a-b))) for a,b in zip(nxt,beliefs));beliefs=nxt;arg=tuple(int(np.argmax(v)) for v in beliefs);stable=stable+1 if prev==arg else 0;prev=arg
  if stable>=2 and change<=.025:converged=True;break
 # Never assemble independent maxima into an invented path. Require that a
 # compatible actual path realizes the separate maxima (else explicit refusal).
 marginals=tuple(tuple(zip(l,map(float,b))) for l,b in zip(labels,beliefs));valid=any(tuple(row)==prev for row in indices)
 if not converged:return Resonator('nonconverged',None,iteration,marginals,valid,work)
 if not valid:return Resonator('mixed_factor_argmax',None,iteration,marginals,False,work)
 weights=lik.copy()
 for j,b in enumerate(beliefs):weights*=b[indices[:,j]]
 order=np.argsort(-weights,kind='stable');a=order[0]
 if len(order)>1 and weights[a]-weights[order[1]]<=1e-12:return Resonator('tied_proposal',None,iteration,marginals,valid,work)
 return Resonator('proposal_only',paths[a].id,iteration,marginals,valid,work)

@dataclass(frozen=True)
class Decision:
 status:str
 candidate:str|None
 nodes:tuple|None
 scored:tuple
 certified_skipped:tuple
 actual_field_reads:int
 source_authority:bool=field(default=False,init=False)
 execution_permitted:bool=field(default=False,init=False)

def certify(body,prep,sample,mode,seed_id=None):
 """Exact strongest competitor certificate; optional recurrence seed, not proof."""
 require(mode in ('flat','exhaustive','bound','recurrent_bound'),'exact arm')
 try:
  body._source_ready()
  if body._state()!=prep.state:return Decision('stale',None,None,(),(),0)
 except (ValueError,TypeError,AttributeError):return Decision('interference',None,None,(),(),0)
 if prep.status!='ready':return Decision(prep.status,None,None,(),(),0)
 cache={};scored={};skip=[];best=None;candidate=None;reads=0;eligible=[];q=sample.marker_fields[3];by={p.id:p for p in prep.paths}
 def evaluate(p):
  nonlocal reads,best,candidate
  if p.id in scored:return
  if not p.endpoint_valid:scored[p.id]=None;return
  if p.c_key not in cache:
   if reads>=CAP_METRIC:raise Budget
   f=prep.fields[p.c_key]
   if mode=='flat':value=f.paired
   else:
    r=body.read(_probe(p.c_key).wire());g=r.geometry
    if r.factual['status']!='observed' or g['status']!='recovered' or tuple(g['address'])!=p.c_key or g['proof']!=Slot.from_facts(p.c_key,f).proof or r.factual['pins']!=f.evidence.pins:raise ValueError('interference')
    value=Field(tuple((i,l,tuple(w)) for (i,l),(j,w) in zip(g['levels'],g['relations'],strict=True)));require(tuple((i,l) for i,l,w in value.rows)==tuple((i,l) for i,l,w in f.paired.rows) and np.allclose([w for i,l,w in value.rows],[w for i,l,w in f.paired.rows],rtol=0,atol=1e-8),'source field parity')
   s,c,n=distance(q,value);cache[p.c_key]=(s,c);reads+=1
  s,c=cache[p.c_key];v=None if s is None or c!=1. or s>END_MAX else p.factor_cost+s/END_MAX
  scored[p.id]=v
  if v is not None:
   require(v>=p.lower-1e-8,'conservative bound');eligible.append((v,p.id));
   if best is None or v<best or v==best and p.id<candidate:best=v;candidate=p.id
 try:
  if mode=='recurrent_bound' and seed_id is not None:
   require(seed_id in by,'only actual path proposal');evaluate(by[seed_id])
  order=sorted(prep.paths,key=lambda p:(p.lower,p.id)) if mode in ('bound','recurrent_bound') else prep.paths
  for p in order:
   if p.id in scored:continue
   if mode in ('bound','recurrent_bound') and best is not None and p.lower>best+END_MARGIN+1e-8:
    skip.append((p.id,p.lower));continue
   evaluate(p)
 except Budget:return Decision('budget',None,None,(),(),0)
 except (ValueError,TypeError):return Decision('interference',None,None,(),(),0)
 body._source_ready()
 if body._state()!=prep.state:return Decision('stale',None,None,(),(),0)
 eligible.sort();status='unknown_endpoint' if not eligible else 'ambiguous' if len(eligible)>1 and eligible[1][0]-eligible[0][0]<END_MARGIN else 'candidate_only';selected=eligible[0][1] if status=='candidate_only' else None
 return Decision(status,selected,by[selected].nodes if selected else None,tuple(sorted(scored.items())),tuple(sorted(skip)),reads)
