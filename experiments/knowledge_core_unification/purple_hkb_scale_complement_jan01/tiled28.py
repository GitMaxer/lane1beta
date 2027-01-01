"""Exact bounded complement top-two, with independently checkable prune intervals."""
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import encode,require
from search27 import canon,merge,same,dense as previous_dense,prepare as previous_prepare
PAIR_TILE=16;OBJ_TILE=64;BATCH=32;COORD_BATCH=128;EPS=1e-9
def freeze(a):return np.frombuffer(np.ascontiguousarray(a).tobytes(),dtype=a.dtype).reshape(a.shape)
def prepare(a,q):
 p=previous_prepare(a,q);p.ix=freeze(p.ix);p.y=freeze(p.y);p.marker=tuple((freeze(d),freeze(c)) for d,c in p.marker);p.pair_side=freeze(p.pair_side);p.obj_side=freeze(p.obj_side)
 p._issued=(a,p.ix,p.y,p.marker,p.pair_side,p.obj_side,a.state,a.manifest_sha,p.coverage);return p
def require_current(p):
 p.a.current();v=getattr(p,'_issued',None)
 require(type(v)is tuple and len(v)==9 and all(a is b for a,b in zip(v[:6],(p.a,p.ix,p.y,p.marker,p.pair_side,p.obj_side))) and v[6:]==(p.a.state,p.a.manifest_sha,p.coverage),'stale or changed prepared factor query')
def dense(p):
 require_current(p);r=previous_dense(p);require_current(p);return r
def digest_bytes(a):return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def pin(p):return sha256(encode((p.a.manifest_sha,p.a.shape,p.ix.tolist(),digest_bytes(p.y),digest_bytes(p.pair_side),digest_bytes(p.obj_side)))).hexdigest()
def tiles(p):
 npair=len(p.a.A);no=len(p.a.O)
 for p0 in range(0,npair,PAIR_TILE):
  p1=min(p0+PAIR_TILE,npair)
  for o0 in range(0,no,OBJ_TILE):
   o1=min(o0+OBJ_TILE,no);yield(p0,p1,o0,o1)
def tile_ids(t,no):
 p0,p1,o0,o1=t;return (np.arange(p0,p1)[:,None]*no+np.arange(o0,o1)[None,:]).ravel()
def scores_tile(p,t,ix,y):
 p0,p1,o0,o1=t;return ((p.a.A[p0:p1,ix]*y)@p.a.O[o0:o1,ix].T).ravel()
def side_tile(p,t):
 p0,p1,o0,o1=t;return (p.pair_side[p0:p1,None]+p.obj_side[None,o0:o1]).ravel()
def tiled(p):
 require_current(p);result=canon([],[]);n=len(p.a.O);count=coords=0
 for t in tiles(p):
  ids=tile_ids(t,n);s=scores_tile(p,t,p.ix,p.y)+side_tile(p,t);result=merge(result,canon(ids,s));count+=len(ids);coords+=len(ids)*len(p.ix)
 require(count==p.total(),'incomplete tiled product coverage');require_current(p)
 return result,dict(products=count,coords=coords,tiles=sum(1 for _ in tiles(p)),peak_cells=PAIR_TILE*OBJ_TILE)
def direct_scores(p,ids,ix,y):
 # bounded gather in both candidate and coordinate dimensions
 ids=np.asarray(ids,dtype=np.int64);no=len(p.a.O);out=np.zeros(len(ids))
 for first in range(0,len(ids),BATCH):
  v=ids[first:first+BATCH];pp=v//no;oo=v%no
  for j in range(0,len(ix),COORD_BATCH):
   k=ix[j:j+COORD_BATCH];q=y[j:j+COORD_BATCH]
   aa=p.a.A[np.ix_(pp,k)];bb=p.a.O[np.ix_(oo,k)];out[first:first+len(v)]+=np.einsum('ij,ij,j->i',aa,bb,q,optimize=False)
 return out
def ordcoords(p):
 idx=np.argsort(-abs(p.y),kind='stable');return p.ix[idx],p.y[idx]
def stages(n):return tuple(sorted(set((min(32,n),min(64,n),n//2,3*n//4,7*n//8,n))))
def seed_ids(p):
 ps=np.argsort(-p.pair_side,kind='stable')[:min(4,len(p.pair_side))];os=np.argsort(-p.obj_side,kind='stable')[:min(4,len(p.obj_side))]
 return (ps[:,None]*len(p.a.O)+os[None,:]).ravel()
def bnb(p):
 require_current(p);no=len(p.a.O);ix,y=ordcoords(p);N=p.total();starts=seed_ids(p);seedv=direct_scores(p,starts,ix,y)+p.pair_side[starts//no]+p.obj_side[starts%no]
 result=canon(starts,seedv);require(result['runner'] is not None,'complete product top-two seed too small')
 coords=len(starts)*len(ix);exact_count=len(starts);omitted_count=0;events=[];exact_digest=sha256();max_omitted=None;exact_digest.update(np.asarray(starts,dtype='<u8').tobytes())
 for t in tiles(p):
  ids=tile_ids(t,no);alive=np.flatnonzero(~np.isin(ids,starts));partial=side_tile(p,t);done=0
  for end in stages(len(ix)):
   k=ix[done:end];yy=y[done:end]
   if len(k):
    if len(alive)>=.60*len(ids):
     # Same disjoint coordinate blocks as tiled exact; dense fallback when most survive.
     s=scores_tile(p,t,k,yy);partial[alive]+=s[alive];coords+=len(ids)*len(k)
    elif len(alive):
     s=direct_scores(p,ids[alive],k,yy);partial[alive]+=s;coords+=len(alive)*len(k)
   if end<len(ix) and len(alive):
    remainder=float(np.sum(abs(y[end:])));cutoff=result['runner_score'];upper=partial[alive]+remainder+EPS;drop=upper<cutoff-EPS
    if np.any(drop):
     dropped=ids[alive[drop]];mx=float(np.max(upper[drop]));require(mx<cutoff-EPS,'nonadmissible omitted competitor')
     events.append(dict(tile=t,stage=end,count=len(dropped),max_upper=mx,cutoff=cutoff,ids_sha=digest_bytes(dropped.astype('<u8'))));omitted_count+=len(dropped);max_omitted=mx if max_omitted is None else max(max_omitted,mx);alive=alive[~drop]
   done=end
   if not len(alive):break
  if len(alive):
   exact_count+=len(alive);exact_digest.update(np.asarray(ids[alive],dtype='<u8').tobytes());result=merge(result,canon(ids[alive],partial[alive]))
 require(exact_count+omitted_count==N,'incomplete exact/pruned competitor coverage')
 require(max_omitted is None or max_omitted<result['runner_score']-EPS,'omitted competitor can equal global runner');require_current(p)
 certificate=dict(version='purple.complement-L1.v1',manifest_sha=p.a.manifest_sha,input_sha=pin(p),shape=p.a.shape,tile=(PAIR_TILE,OBJ_TILE),coordinate_order_sha=digest_bytes(ix.astype('<u8')),seed_ids=starts.tolist(),seed_scores=seedv.tolist(),exact_count=exact_count,omitted_count=omitted_count,exact_ids_sha=exact_digest.hexdigest(),max_omitted_upper=max_omitted,final_rank=result,prunes=events,source_authority=False,execution_permitted=False)
 return result,dict(products=N,coords=coords,exact_count=exact_count,omitted_count=omitted_count,tiles=sum(1 for _ in tiles(p)),peak_cells=PAIR_TILE*OBJ_TILE,prune_records=len(events),certificate_B=len(encode(certificate))),certificate

def independent_certificate(p,certificate):
 """Independently reconstruct each omitted tile's exact admissible interval.

 Uses recorded incumbent cutoff only to reconstruct pruning membership; every
 cutoff is bounded by the independent exact dense global runner. Computes exact
 final top2 separately. No claimed source authority from certificates.
 """
 require_current(p);require(type(certificate)is dict and certificate.get('version')=='purple.complement-L1.v1' and tuple(certificate.get('shape',()))==p.a.shape and tuple(certificate.get('tile',()))==(PAIR_TILE,OBJ_TILE) and certificate.get('source_authority') is False and certificate.get('execution_permitted') is False,'invalid complement certificate schema');require(certificate['manifest_sha']==p.a.manifest_sha and certificate['input_sha']==pin(p),'foreign complement certificate')
 exact=dense(p);require(same(exact,certificate['final_rank']),'incorrect complete top-two')
 no=len(p.a.O);ix,y=ordcoords(p);require(certificate['coordinate_order_sha']==digest_bytes(ix.astype('<u8')),'coordinate order mismatch')
 starts=np.asarray(certificate['seed_ids'],np.int64);require(np.array_equal(starts,seed_ids(p)) and len(np.unique(starts))==len(starts),'seed roster differs')
 sv=direct_scores(p,starts,ix,y)+p.pair_side[starts//no]+p.obj_side[starts%no];require(np.max(abs(sv-certificate['seed_scores']))<EPS,'seed score differs')
 map_events={}
 for e in certificate['prunes']:
  k=(tuple(e['tile']),e['stage']);require(k not in map_events and type(e['count'])is int and e['count']>0 and np.isfinite(e['cutoff']) and np.isfinite(e['max_upper']) and e['cutoff']<=exact['runner_score']+EPS,'unqualified pruning cutoff');map_events[k]=e
 n=0;omitted=0;maxu=None;exact_digest=sha256();exact_digest.update(np.asarray(starts,dtype='<u8').tobytes());count=len(starts)
 for t in tiles(p):
  ids=tile_ids(t,no);alive=np.flatnonzero(~np.isin(ids,starts))
  for end in stages(len(ix)):
   if end>=len(ix) or not len(alive):continue
   event=map_events.pop((t,end),None)
   if event is None:continue
   # Direct recomputation of full partial score, not sender's incremental buffer.
   prefix=scores_tile(p,t,ix[:end],y[:end])+side_tile(p,t)
   upper=prefix[alive]+float(np.sum(abs(y[end:])) )+EPS;drop=upper<event['cutoff']-EPS
   selected=ids[alive[drop]];require(len(selected)==event['count'] and digest_bytes(selected.astype('<u8'))==event['ids_sha'],'omitted competitor set mismatch')
   mx=float(np.max(upper[drop]));require(abs(mx-event['max_upper'])<EPS and mx<exact['runner_score']-EPS,'omitted competitor upper bound differs')
   maxu=mx if maxu is None else max(maxu,mx);omitted+=len(selected);alive=alive[~drop];n+=1
  count+=len(alive);exact_digest.update(np.asarray(ids[alive],dtype='<u8').tobytes())
 require(not map_events and omitted==certificate['omitted_count'] and count==certificate['exact_count'] and count+omitted==p.total() and exact_digest.hexdigest()==certificate['exact_ids_sha'],'certificate product coverage mismatch')
 require((maxu is None and certificate['max_omitted_upper'] is None) or (maxu is not None and certificate['max_omitted_upper'] is not None and abs(maxu-certificate['max_omitted_upper'])<EPS),'certificate omitted aggregate mismatch')
 require_current(p);return True
def active_only(p):
 require_current(p);ids=np.asarray([i for i,k in p.a.active],np.int64)
 if not len(ids):return canon([],[]),dict(products=0,coords=0)
 no=len(p.a.O);s=direct_scores(p,ids,p.ix,p.y)+p.pair_side[ids//no]+p.obj_side[ids%no]
 return canon(ids,s),dict(products=len(ids),coords=len(ids)*len(p.ix))
