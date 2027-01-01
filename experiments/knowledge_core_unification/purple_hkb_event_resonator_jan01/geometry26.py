"""Actual HKB complete issued stock sign codebook and detached factor adapter."""
from dataclasses import dataclass
from collections import Counter
import itertools,time
from hashlib import sha256
from types import MappingProxyType
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody,_receipt,_id
from experiments.knowledge_core_unification.hkb.superposition import Memory,Slot,_probe,basis,values,_field
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import BodyInterface,Write,Revoke
from experiments.knowledge_core_unification.purple_hkb_complete_issuance_jan01.complete import _same_field
from experiments.knowledge_core_unification.hkb.content_search import distance
from lineage import full
from world import rec,packet,EMPTY
from factor import sha
SIZES={77101:(256,3,12),77103:(512,4,24),77109:(256,3,36),77113:(512,4,48)}
PRED=('rel-a','rel-b');ROLES={p:(p+'-from',p+'-to') for p in PRED};FACETS=(2,8,17,27)
def field(rng):
 return Field(tuple((i,int(rng.integers(8,56)),tuple(map(float,rng.dirichlet(np.ones(3)*.65)))) for i in FACETS))
def perturb(f,rng,noise=.15,drop=0):
 keep=set(rng.choice(len(f.rows),len(f.rows)-drop,replace=False));out=[]
 for n,(i,l,p) in enumerate(f.rows):
  if n in keep:
   w=tuple(map(float,(1-noise)*np.asarray(p)+noise*rng.dirichlet(np.ones(3))));lev=int(np.clip(l+rng.integers(-max(1,int(noise*10)),max(1,int(noise*10))+1),0,63));out.append((i,lev,w))
 return Field(tuple(out))

def build(seed,override=None):
 width,nc,no=override or SIZES[seed];rng=np.random.default_rng(seed);tag='res-'+str(seed);contexts=tuple(tag+f'-context-{j}' for j in range(nc));objects=tuple(tag+f'-object-{j}' for j in range(no));roles=tuple((p,a,b) for p in PRED for a,b in (ROLES[p],ROLES[p][::-1]));owner=KnowledgeBody(tag,list(objects),ROLES,deep_limit=4096)
 # Aliased field groups intentionally span contexts, predicates and directions.
 templates=[field(rng) for _ in range((no+1)//2)];records={}
 for ci,c in enumerate(contexts):
  for pi,pred in enumerate(PRED):
   shift=1+(ci+pi)%max(1,no-1)
   for oi,obj in enumerate(objects):
    target=objects[(oi+shift)%no];aft=templates[oi//2];bef=templates[((oi+shift)%no)//2]
    # Both orientations independently contain actual paired facets.
    eid=f'e-{ci}-{pi}-{oi}';pins=rec(owner,tag,eid,obj,pred,target,bef,aft,(tag,c,0))
    records[ci,pi,oi]=(eid,obj,target,bef,aft,pins)
 body=BodyInterface(Memory.acquire(owner,PRED,width=width,seed=seed),owner)
 return dict(seed=seed,width=width,tag=tag,contexts=contexts,roles=roles,objects=objects,body=body,records=records)

def sign(slot,width,seed):
 i=slot.indices()[0];col=slot.columns(width,seed)[:,0];anchor=basis(width)[:,3*i];out=np.rint(col/anchor).astype(np.int8);require(np.isin(out,(-1,1)).all(),'actual sign codeword mismatch');return out
class Book:
 def __init__(self,w):
  self.w=w;self.body=w['body'];self.body._source_ready();self.state=self.body._state();m=self.body.gate.issued.memory;require(type(m)is Memory and m.current() and m.content_current(),'actual current HKB required');self.m=m
  self.keys={};self.fields={};self.slots={};self.proofs={};posts={};raw_targets={}
  for pin,row in self.body.owner._active.values():
   require(self.body.owner._atlas.current(self.body.owner._owner,pin),'stale source witness')
   for p in self.body.owner._keys(row):
    posts.setdefault(p,Counter())[_id(row.scope,row.event)]+=1
    if row.present:raw_targets.setdefault(p,set()).add(row.right if p[4]==self.body.owner.roles[row.predicate][0] else row.left)
  require({p:dict(v) for p,v in posts.items()}=={p:dict(v) for p,v in self.body.gate.incidence.postings.items()},'source roster incomplete')
  for page in m.pages:
   recovered=page.unbind(m.seed);require(recovered is not None,'stock page recovery failure')
   for slot in page.slots:
    k=slot.key;require(k not in self.slots,'duplicate issued slot');f=full(self.body.owner,k);require(f.evidence.status=='observed' and raw_targets.get(k[:-1])=={f.evidence.identity} and not f.conflict_mask and Slot.from_facts(k,f)==slot and _same_field(recovered[k],f.paired),'actual complete source paired field mismatch');self.slots[k]=slot;self.fields[k]=recovered[k];self.proofs[k]=(f.evidence.pins,slot.proof,sha(f.paired.rows))
  expected=set()
  for c,r,o in itertools.product(w['contexts'],w['roles'],w['objects']):
   pred,fr,to=r;key=(w['tag'],c,0,pred,fr,o,to);expected.add(key)
  require(set(self.slots)==expected,'source Cartesian chart incomplete: reissue or refuse')
  self.shape=(len(w['contexts']),len(w['roles']),len(w['objects']));self.tuples=tuple(itertools.product(*[range(n) for n in self.shape]));self.keylist=tuple((w['tag'],w['contexts'][i],0,w['roles'][j][0],w['roles'][j][1],w['objects'][k],w['roles'][j][2]) for i,j,k in self.tuples)
  self.actual=np.stack([sign(self.slots[k],m.width,m.seed) for k in self.keylist]).reshape(*self.shape,m.width)
  base=self.actual[0,0,0];self.factors=(self.actual[:,0,0].copy(),(self.actual[0,:,0]*base).copy(),(self.actual[0,0,:]*base).copy())
  self.product=(self.factors[0][:,None,None,:]*self.factors[1][None,:,None,:]*self.factors[2][None,None,:,:]).reshape(-1,m.width)
  self.pair=(self.factors[0][:,None,:]*self.factors[1][None,:,:]).reshape(-1,m.width);self.flat_fields=tuple(self.fields[k] for k in self.keylist)
  def freeze(a):return np.frombuffer(np.ascontiguousarray(a).tobytes(),dtype=a.dtype).reshape(a.shape)
  self.actual=freeze(self.actual);self.product=freeze(self.product);self.pair=freeze(self.pair);self.factors=tuple(freeze(a) for a in self.factors);self.fields=MappingProxyType(self.fields);self.proofs=MappingProxyType(self.proofs);self.slots=MappingProxyType(self.slots)
  self._issued=(self.actual,self.product,self.pair,self.factors,self.keylist,self.flat_fields,self.proofs);self._seal=sha((self.state,tuple((k,self.proofs[k]) for k in self.keylist),sha256(self.actual.tobytes()).hexdigest(),sha256(self.product.tobytes()).hexdigest(),tuple(sha256(x.tobytes()).hexdigest() for x in self.factors)));self.current()
 def current(self):
  self.body._source_ready();require(self.body._state()==self.state and self.body.gate.issued.memory is self.m and all(a is b for a,b in zip(self._issued,(self.actual,self.product,self.pair,self.factors,self.keylist,self.flat_fields,self.proofs))),'stale source geometry book')
 def index(self,t):return int(np.ravel_multi_index(t,self.shape))
 def audit(self):
  actual=self.actual.reshape(-1,self.m.width);mismatch=np.mean(actual!=self.product,axis=1);anchors=np.array([sum(j!=0 for j in t)<=1 for t in self.tuples]);return dict(anchors_exact=int(np.sum(mismatch[anchors]==0)),anchors=int(np.sum(anchors)),nonanchor_exact=int(np.sum(mismatch[~anchors]==0)),nonanchors=int(np.sum(~anchors)),nonanchor_mean=float(np.mean(mismatch[~anchors])),nonanchor_min=float(np.min(mismatch[~anchors])),nonanchor_max=float(np.max(mismatch[~anchors])),proof_book_sha=self._seal,actual_B=actual.nbytes,adapter_B=self.product.nbytes,sum_factor_B=sum(a.nbytes for a in self.factors),pair_B=self.pair.nbytes,fields=len(self.flat_fields))
 def verify_candidate(self,i):
  self.current();k=self.keylist[i];f=full(self.body.owner,k);r=self.body.read(_probe(k).wire());require(f.evidence.status=='observed' and Slot.from_facts(k,f)==self.slots[k] and r.factual['pins']==f.evidence.pins and r.geometry['status']=='recovered' and self.body.verify_read(r,_probe(k).wire()),'candidate current source proof mismatch');return dict(key=k,pins=f.evidence.pins,proof=self.slots[k].proof,source_field_sha=sha(f.paired.rows),state=self.state,source_authority=False,execution_permitted=False)
