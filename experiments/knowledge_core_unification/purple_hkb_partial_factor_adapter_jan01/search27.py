"""Exact complete product complement search. Missing winner is not a fact."""
from dataclasses import dataclass
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.hkb.superposition import Slot
from experiments.knowledge_core_unification.hkb.content_search import distance
from adapter27 import *
from fixture27 import marker_cue,random_field
KINDS=('old','old_revised','distant','missing_combo','missing_mix','new_identity','new_role','new_context','alias_no_bound','unknown','noisy_distant','partial_distant','mixed_existing')
def hypothetical_anchor(w,f,identity):
 # Synthetic external query provider only: no source record or current descriptor
 # is created from this deterministic hypothetical codeword.
 key=dkey(w['tag'],f,identity);field=w['markers'][f][identity]
 return np.frombuffer(anchor_sign(Slot(key,field.mask,'synthetic-query-only'),w['width'],w['seed']),np.int8).astype(float)
def product(w,key):return np.prod(np.stack([hypothetical_anchor(w,f,v) for f,v in zip(FACTORS,key)]),axis=0)
def sparse(v,rng,coverage=1.,flip=.0):
 q=np.asarray(v,dtype=float).copy();mask=rng.choice(len(q),int(round(len(q)*coverage)),replace=False);keep=np.zeros(len(q),bool);keep[mask]=True;q[~keep]=0
 if flip and len(mask):q[rng.choice(mask,int(round(len(mask)*flip)),replace=False)]*=-1
 return q
def mixfield(a,b):
 from experiments.knowledge_core_unification.hkb.lattice import Field
 return Field(tuple((i,round((l+m)/2),tuple(map(float,(np.asarray(p)+q)/2))) for (i,l,p),(j,m,q) in zip(a.rows,b.rows,strict=True) if i==j))
def panel(w):
 rng=np.random.default_rng(w['seed']+82000);out=[]
 for kind in KINDS:
  key=w['chosen'];truth=key;cu=w['fields'][key]
  if kind=='old_revised':cu=w['revised_field']
  if kind in ('distant','noisy_distant','partial_distant'):key=w['distant'];truth=key;cu=w['fields'][key]
  if kind in ('missing_combo','missing_mix'):key=w['future']['combo'];truth=key;cu=w['fields'][key]
  if kind in ('new_identity','new_role','new_context'):key=w['future'][kind.split('_')[1]];truth=key;cu=w['fields'][key]
  y=product(w,key);markers=tuple(w['markers'][f][v] for f,v in zip(FACTORS,key))
  if kind=='missing_mix':y=.6*y+.4*product(w,w['chosen'])
  if kind=='alias_no_bound':y=np.zeros(w['width']);truth=None
  if kind=='unknown':y=sparse(rng.choice((-1,1),w['width']),rng,.5,0);markers=tuple(random_field(rng) for _ in FACTORS);cu=random_field(rng);truth=None
  if kind=='noisy_distant':y=sparse(y,rng,.65,.15);markers=tuple(marker_cue(v,rng,f,.15,1) for f,v in zip(FACTORS,markers))
  if kind=='partial_distant':y=sparse(y,rng,.25,.10);markers=tuple(marker_cue(v,rng,f,.12,2) for f,v in zip(FACTORS,markers))
  if kind=='mixed_existing':
   y=.5*y+.5*product(w,w['distant']);markers=tuple(mixfield(v,w['markers'][f][x]) for f,v,x in zip(FACTORS,markers,w['distant']));cu=mixfield(cu,w['fields'][w['distant']]);truth=None
  out.append(dict(kind=kind,truth=truth,target=key,y=y,markers=markers,content=cu))
 return tuple(out)
def theta_marker(a,q):
 rows=[]
 for f,bank,field in zip(FACTORS,a.banks,q['markers']):
  vals=[metric(field,r.field,a.weights[f]) for r in bank];d=np.array([v[0] if v[0] is not None else 1. for v in vals],dtype=float);c=np.array([v[1] for v in vals]);rows.append((d,c))
 return tuple(rows)
def prepare(a,q):
 a.current();ix=np.flatnonzero(q['y']);y=np.asarray(q['y'],float)[ix];den=np.sum(abs(y));y=y/den if den else y;marker=theta_marker(a,q)
 side_pair=-.2*(marker[0][0][:,None]+marker[1][0][None,:]).ravel();side_o=-.2*marker[2][0]
 return Prep(a,ix,y,marker,side_pair,side_o,float(len(ix)/a.m.width))
@dataclass
class Prep:
 a:Adapter
 ix:np.ndarray
 y:np.ndarray
 marker:tuple
 pair_side:np.ndarray
 obj_side:np.ndarray
 coverage:float
 def total(self):return len(self.a.A)*len(self.a.O)
 def full_side(self):return (self.pair_side[:,None]+self.obj_side[None,:]).ravel()
def canon(ids,scores):
 if not len(ids):return dict(top=None,runner=None,score=None,runner_score=None,margin=None)
 ids=np.asarray(ids,dtype=np.int64);scores=np.asarray(scores,float);rounded=np.round(scores,12);mx=np.max(rounded);at=np.flatnonzero(rounded==mx);i=int(at[np.argmin(ids[at])]);top=int(ids[i]);v=float(scores[i])
 if len(ids)==1:return dict(top=top,runner=None,score=round(v,12),runner_score=None,margin=None)
 rounded=rounded.copy();rounded[i]=-np.inf;mx=np.max(rounded);at=np.flatnonzero(rounded==mx);j=int(at[np.argmin(ids[at])]);vv=round(v,12);rr=round(float(scores[j]),12);return dict(top=top,runner=int(ids[j]),score=vv,runner_score=rr,margin=round(vv-rr,12))
def merge(a,b):
 vals=[]
 for x in (a,b):
  if x['top'] is not None:
   vals.append((x['top'],x['score']))
   if x['runner'] is not None:vals.append((x['runner'],x['runner_score']))
 if not vals:return canon([],[])
 # Partial canonical ranks carry rounded12 scores, exactly same final policy tolerance.
 return canon([i for i,v in vals],[v for i,v in vals])
class Flat:
 def __init__(self,a):
  self.state=a.state;self.full=(a.A[:,None,:]*a.O[None,:,:]).reshape(-1,a.m.width);self.active_ids=np.array([i for i,k in a.active],dtype=np.int64);self.active=self.full[self.active_ids].copy();self.full=np.frombuffer(self.full.tobytes(),'<f8').reshape(self.full.shape);self.active=np.frombuffer(self.active.tobytes(),'<f8').reshape(self.active.shape);self.active_ids=np.frombuffer(self.active_ids.tobytes(),np.int64)
 def full_query(self,p):
  require(self.state==p.a.state,'stale flat competitor codebook');s=self.full[:,p.ix]@p.y+p.full_side();return canon(np.arange(len(s)),s)
 def active_query(self,p):
  require(self.state==p.a.state,'stale active-only codebook');s=self.active[:,p.ix]@p.y+p.full_side()[self.active_ids];return canon(self.active_ids,s)
def dense(p):
 s=(p.a.A[:,p.ix]*p.y)@p.a.O[:,p.ix].T+p.pair_side[:,None]+p.obj_side[None,:];return canon(np.arange(p.total()),s.ravel())
def stripe(p,chunk=8):
 result=canon([],[]);no=len(p.a.O);O=p.a.O[:,p.ix]
 for first in range(0,len(p.a.A),chunk):
  end=min(first+chunk,len(p.a.A));s=(p.a.A[first:end,p.ix]*p.y)@O.T+p.pair_side[first:end,None]+p.obj_side[None,:];r=canon(np.arange(first*no,end*no),s.ravel());result=merge(result,r)
 return result
def same(a,b):
 return a['top']==b['top'] and a['runner']==b['runner'] and (a['score'] is None and b['score'] is None or abs(a['score']-b['score'])<1e-10) and (a['margin'] is None and b['margin'] is None or abs(a['margin']-b['margin'])<1e-10)
def adjudicate(p,q,r):
 a=p.a;a.current();out=dict(owner=a.body._namespace(),state=a.state,theta_sha=a.theta_sha,manifest_sha=a.manifest_sha,request_sha=sha((q['kind'],q['y'].tolist(),tuple(x.rows for x in q['markers']),q['content'].rows)),rank=r,total_products=p.total(),observed_routes=len(a.routes),qualified_routes=len(a.active),source_authority=False,execution_permitted=False)
 def stop(status,winner=None,proof=None):return out|dict(status=status,winning_product=winner,candidate=winner if status=='candidate_only' else None,proof=proof)
 if a.blocked:return stop('unqualified_factor_roster')
 if r['top'] is None:return stop('no_qualified_route')
 k=a.tuple(r['top']);idx=np.unravel_index(r['top'],a.shape)
 if p.coverage<COVER or r['score']<FLOOR:return stop('cue_abstain',k)
 if r['margin'] is not None and r['margin']<MARGIN:return stop('ambiguous',k)
 if any(p.marker[i][0][j]>MARKER_MAX or p.marker[i][1][j]<.5 for i,j in enumerate(idx)):return stop('unknown_marker',k)
 proof,status=a.verify_route(k,q['content']);return stop(status,k,proof)
def admit(a,q,rank):
 # Caller-supplied shortlist/top-two cannot be trusted as complete evidence.
 p=prepare(a,q);actual=stripe(p);require(same(actual,rank),'unverified complete complement rank');return adjudicate(p,q,actual)
def verify(a,q,frame):
 a.current();p=prepare(a,q);r=dense(p);require(encode(adjudicate(p,q,r))==encode(frame),'stale/incomplete factor route frame');return True
def stock_rank(a,p,q):
 # Installed HKB actual field-only access plus same typed marker cues, NO adapter
 # bound signal. Different information objective, not same-score comparator.
 rows=[];decoded={}
 for k,r in a.routes.items():
  if r.status!='qualified' or any(v not in axis for v,axis in zip(k,a.axes)):continue
  s,page=a.slots[r.key]
  if id(page) not in decoded:decoded[id(page)]=page.unbind(a.m.seed)
  f=decoded[id(page)][r.key];d,c,n=distance(q['content'],f,.5);ids=tuple(axis.index(v) for axis,v in zip(a.axes,k));md=sum(p.marker[i][0][j] for i,j in enumerate(ids));rows.append((d+.2*md,k,d,ids))
 rows.sort(key=lambda x:(x[0],x[1]));a.current()
 if not rows:return dict(status='no_qualified_route',candidate=None)
 r=rows[0];margin=rows[1][0]-r[0] if len(rows)>1 else 1.
 if margin<.01 or r[2]>CONTENT or any(p.marker[i][0][j]>MARKER_MAX for i,j in enumerate(r[3])):return dict(status='ambiguous_or_abstain',candidate=None)
 proof,status=a.verify_route(r[1],q['content'])
 return dict(status=status,candidate=r[1] if status=='candidate_only' else None,proof=proof)
