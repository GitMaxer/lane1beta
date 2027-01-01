"""Independent exact proof verification using admissible omitted intervals and full survivor scores."""
import numpy as np
from hashlib import sha256
from experiments.knowledge_core_unification.hkb.contract import require
from tiled28 import *
def verify_proof_only(p,certificate):
 require_current(p);require(type(certificate)is dict and certificate.get('version')=='purple.complement-L1.v1' and tuple(certificate.get('shape',()))==p.a.shape and tuple(certificate.get('tile',()))==(PAIR_TILE,OBJ_TILE) and certificate.get('source_authority') is False and certificate.get('execution_permitted') is False,'invalid complement proof-only schema')
 require(certificate['manifest_sha']==p.a.manifest_sha and certificate['input_sha']==pin(p),'foreign complement proof-only certificate')
 ix,y=ordcoords(p);no=len(p.a.O);require(certificate['coordinate_order_sha']==digest_bytes(ix.astype('<u8')),'coordinate order mismatch')
 starts=np.asarray(certificate['seed_ids'],np.int64);require(np.array_equal(starts,seed_ids(p)) and len(np.unique(starts))==len(starts),'seed roster differs')
 sv=direct_scores(p,starts,p.ix,p.y)+p.pair_side[starts//no]+p.obj_side[starts%no];require(np.max(abs(sv-certificate['seed_scores']))<EPS,'source seed scores differ')
 rank=canon(starts,sv);coords=len(starts)*len(p.ix);count=len(starts);omitted=0;maxu=None;events={};exact_digest=sha256();exact_digest.update(np.asarray(starts,dtype='<u8').tobytes());cutoffs=[]
 for e in certificate['prunes']:
  k=(tuple(e['tile']),e['stage']);require(k not in events and type(e['count'])is int and e['count']>0 and np.isfinite(e['cutoff']) and np.isfinite(e['max_upper']),'invalid omitted proof record');events[k]=e
 for t in tiles(p):
  ids=tile_ids(t,no);alive=np.flatnonzero(~np.isin(ids,starts))
  for end in stages(len(ix)):
   if end>=len(ix) or not len(alive):continue
   event=events.pop((t,end),None)
   if event is None:continue
   prefix=scores_tile(p,t,ix[:end],y[:end])+side_tile(p,t);coords+=len(ids)*end
   upper=prefix[alive]+float(np.sum(abs(y[end:])))+EPS;drop=upper<event['cutoff']-EPS;selected=ids[alive[drop]]
   require(len(selected)==event['count'] and digest_bytes(selected.astype('<u8'))==event['ids_sha'],'omitted competitor set mismatch')
   mx=float(np.max(upper[drop]));require(abs(mx-event['max_upper'])<EPS,'omitted interval upper mismatch')
   maxu=mx if maxu is None else max(maxu,mx);cutoffs.append(event['cutoff']);omitted+=len(selected);alive=alive[~drop]
  if len(alive):
   v=ids[alive];scores=direct_scores(p,v,p.ix,p.y)+p.pair_side[v//no]+p.obj_side[v%no];coords+=len(v)*len(p.ix);rank=merge(rank,canon(v,scores));count+=len(v);exact_digest.update(np.asarray(v,dtype='<u8').tobytes())
 require(not events and omitted==certificate['omitted_count'] and count==certificate['exact_count'] and count+omitted==p.total() and exact_digest.hexdigest()==certificate['exact_ids_sha'],'proof-only product coverage mismatch')
 require(same(rank,certificate['final_rank']),'incorrect exact survivor top-two')
 require(all(c<=rank['runner_score']+EPS for c in cutoffs) and (maxu is None or maxu<rank['runner_score']-EPS),'omitted upper can equal verified final runner')
 require((maxu is None and certificate['max_omitted_upper'] is None) or (maxu is not None and certificate['max_omitted_upper'] is not None and abs(maxu-certificate['max_omitted_upper'])<EPS),'omitted upper aggregate mismatch')
 require_current(p);return rank,dict(coords=coords,exact_count=count,omitted_count=omitted,prune_records=len(cutoffs),max_omitted_upper=maxu,source_authority=False,execution_permitted=False)
