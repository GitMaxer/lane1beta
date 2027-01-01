"""Complete roster immutable matrix, exact decision guard, no heuristic pruning."""
from dataclasses import dataclass
from types import MappingProxyType
from hashlib import sha256
import numpy as np
from factor import sha,vector,Policy,FACTORS
from world import IROLES
from lineage import full,mutation,descriptor_roster
from compact import entry,direct_roster,deep_size
from experiments.knowledge_core_unification.hkb.contract import encode,require
ERR=1e-10
@dataclass(frozen=True)
class Block:
 ids:tuple
 vectors:bytes
 masks:bytes
 proofs:tuple
 qualified:tuple
 def arrays(self):
  n=len(self.ids);return np.frombuffer(self.vectors,np.float64).reshape(n,8,3),np.frombuffer(self.masks,np.bool_).reshape(n,8)

def make_block(entries):
 entries=sorted(entries,key=lambda e:e.identity);ids=tuple(e.identity for e in entries);return Block(ids,b''.join(e.vector_bytes if e.qualified else bytes(8*3*8) for e in entries),b''.join(e.mask_bytes if e.qualified else bytes(8) for e in entries),tuple(e.proof for e in entries),tuple(e.qualified for e in entries))

def scalar_rank(mx,mk,x,ks,ids,w,p):
 ranked=[]
 for i,ident in enumerate(ids):
  d=np.sum((mx-x[i])**2,axis=1);m=mk&ks[i];c=1. if m.all() else float(w[m].sum())
  if c>0 and c>=p.min_coverage:ranked.append((ident,float((d[m]*w[m]).sum()/c),c))
 ranked.sort(key=lambda r:(r[1],r[0]));return ranked

def decision(rank,p):
 if not rank:return None
 a=rank[0];gap=rank[1][1]-a[1] if len(rank)>1 else 1.
 return a[0] if p.enabled and a[1]<=p.max_distance and gap>=p.min_margin and gap>1e-8 else None

def vector_rank(mx,mk,x,ks,ids,w,p,mode,shared=None):
 """Returns winner and diagnostic top2, scalar fallback when ordering/admission uncertain."""
 # All qualified HKB descriptor masks are complete; unknown/partial roster
 # refuses earlier. Marker mask is shared. Explicitly fall back outside domain.
 def fallback(reason):
  rank=scalar_rank(mx,mk,x,ks,ids,w,p);return decision(rank,p),rank[:2],reason
 if not (x.dtype==np.float64 and mx.dtype==np.float64 and np.isfinite(x).all() and np.isfinite(mx).all() and np.isfinite(w).all() and np.all(w>=0) and abs(float(w.sum())-1.)<1e-12 and np.all(np.abs(x)<=1.) and np.all(np.abs(mx)<=1.) and np.all(ks) and p.min_coverage>=.4):return fallback('unsupported_numeric_domain')
 coverage=1. if mk.all() else float(w[mk].sum())
 if coverage<=0 or coverage<p.min_coverage:return None,[],'ineligible_coverage'
 if abs(coverage-p.min_coverage)<=ERR:return fallback('coverage_boundary')
 d=np.sum((mx[None,:,:]-x)**2,axis=2) if shared is None else shared
 ds=np.sum(d[:,mk]*w[mk][None,:],axis=1)/coverage
 if not len(ds):return None,[],'empty'
 if mode=='sort':ix=np.argsort(ds,kind='stable')[:min(3,len(ds))]
 elif mode=='partition':
  sel=np.argpartition(ds,min(2,len(ds)-1))[:min(3,len(ds))];ix=np.asarray(sorted(sel,key=lambda i:(float(ds[i]),ids[i])))
 else:raise ValueError('unknown exact scan')
 r=[(ids[int(i)],float(ds[i]),coverage) for i in ix];a=r[0];gap=r[1][1]-a[1] if len(r)>1 else 1.
 # 24 bounded float64 squared coordinate terms, at most eight normalized
 # nonnegative weighted terms, divide by >=.4. ERR=1e-10 is a deliberately
 # conservative absolute envelope (>> O(1000*epsilon) for these ranges).
 # Check top3 ties because top2 deterministic proof must not omit an equal third.
 if any(abs(r[i+1][1]-r[i][1])<=2*ERR for i in range(len(r)-1)):return fallback('rank_boundary')
 if abs(a[1]-p.max_distance)<=ERR or abs(gap-p.min_margin)<=2*ERR or abs(gap-1e-8)<=2*ERR:return fallback('admission_boundary')
 return decision(r,p),r[:2],'certified_vector'

class MatrixDirectory:
 def __init__(self,body,reg,scope,clock,preds):
  self.body=body;self.reg=reg;self.scope=scope;self.clock=clock;self.preds=tuple(preds);body._source_ready();self.state=body._state();require(self.state[1] is not None,'pending source');self.blocks={};self.reads=0
  for f in FACTORS:
   ids=descriptor_roster(body,reg,scope,clock,self.preds,f);require(ids==direct_roster(body,reg,scope,clock,self.preds,f),'incomplete source roster');self.blocks[f]=make_block([entry(body,reg,f,i) for i in sorted(ids)]);self.reads+=len(ids)
  self._seal();self.current()
 def _seal(self):
  self.blocks=MappingProxyType(dict(self.blocks));self._issued_blocks=self.blocks;self._issued_state=self.state;self.roster_sha=sha([(f,b.ids,b.proofs,b.qualified,sha256(b.vectors+b.masks).hexdigest()) for f,b in sorted(self.blocks.items())])
 def current(self):self.body._source_ready();require(self.body._state()==self.state==self._issued_state and self.blocks is self._issued_blocks,'outside source/roster mutation')
 def update(self,ops):
  self.current();before,after,change,closure=mutation(self.body,ops);require(before==self.state,'stale source');updated={};stats={}
  for f,b in self.blocks.items():
   ids=descriptor_roster(self.body,self.reg,self.scope,self.clock,self.preds,f);old={v:i for i,v in enumerate(b.ids)};touched={p[5] for p in closure if p[:4]==(*self.reg,f+'-descriptor') and p[4]=='descriptor-id'};fresh=(ids-set(old))|(touched&ids);rows=[];masks=[];proofs=[];qualified=[]
   if ids==set(old) and not fresh:updated[f]=b
   else:
    for ident in sorted(ids):
     if ident in fresh:
      e=entry(self.body,self.reg,f,ident);self.reads+=1;rows.append(e.vector_bytes if e.qualified else bytes(192));masks.append(e.mask_bytes if e.qualified else bytes(8));proofs.append(e.proof);qualified.append(e.qualified)
     else:
      i=old[ident];rows.append(b.vectors[i*192:(i+1)*192]);masks.append(b.masks[i*8:(i+1)*8]);proofs.append(b.proofs[i]);qualified.append(b.qualified[i])
    updated[f]=Block(tuple(sorted(ids)),b''.join(rows),b''.join(masks),tuple(proofs),tuple(qualified))
   stats[f]=dict(refreshed=sorted(fresh),removed=sorted(set(old)-ids),count=len(ids))
  self.state=after;self.blocks=updated;self._seal();self.current();return dict(before=before,after=after,changes=stats,source_change=change.operations)
 def footprint(self):return dict(vector_mask_bytes=sum(len(b.vectors)+len(b.masks) for b in self.blocks.values()),entry_count=sum(len(b.ids) for b in self.blocks.values()),python_roster_bytes=deep_size(self.blocks),proof_bytes=sum(len(encode(p)) for b in self.blocks.values() for p in b.proofs))
 def query(self,row,policy,valid,mode='partition'):
  self.current();f=row['factor'];require(f in FACTORS,'marker factor');out=dict(version='purple.expert-lineage.v1',owner=self.body._namespace(),state=self.state,factor=f,policy_sha=sha(policy),marker_pins=row['pins'],source_authority=False,execution_permitted=False);diagnostic=[]
  def stop(s,**kw):return out|dict(status=s,winner=None,**kw),diagnostic
  if not valid[f]:return stop('support_invalidated')
  if self.state[1] is None:return stop('memory_pending')
  k=row['key'];require(k[:3]==self.reg and k[3:5]==(f+'-input',IROLES[0]) and k[6]==IROLES[1],'marker type');marker=full(self.body.owner,k)
  if marker.evidence.status!='observed' or marker.evidence.pins!=row['pins'] or marker.paired.rows!=row['field'].rows:return stop('unqualified_marker')
  b=self.blocks[f]
  if not all(b.qualified):return stop('unbounded_descriptor_competitor',descriptor_proof=b.proofs[:b.qualified.index(False)+1])
  x,ks=b.arrays();mx,mk=vector(marker.paired);spec=policy['modes']['dual'][f];p=Policy(**spec['policy']);shared=np.sum((mx[None,:,:]-x)**2,axis=2);wins=[]
  for weights in spec['weights']:
   w=np.asarray(weights);win,rank,reason=vector_rank(mx,mk,x,ks,b.ids,w,p,mode,shared);wins.append(win);diagnostic.append(dict(winner=win,top2=rank,reason=reason))
  ids={r for r in wins if r is not None};winner=next(iter(ids)) if len(ids)==1 else None;self.current();return out|dict(status='candidate_only' if winner else 'expert_disagreement' if len(ids)>1 else 'no_qualified_expert',winner=winner,roster=b.ids,descriptor_proof=b.proofs,expert_winners=tuple(wins)),diagnostic

def safe_matrix(cap,directory,row,mode):
 try:
  valid=cap.validity();out,diag=directory.query(row,cap.policy,valid,mode);cap.current();return out,diag
 except (ValueError,TypeError,KeyError,AttributeError,IndexError,AssertionError):return dict(status='unqualified_policy_or_source',winner=None,source_authority=False,execution_permitted=False),[]
