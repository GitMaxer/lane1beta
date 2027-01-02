"""Physical cache parity, independent of learning. No physical tick skipped."""
import argparse,json,tempfile
from pathlib import Path
import numpy as np,torch
from scaled_owner import scaled_owner
from source_panel import ExpandedSource,FIT
from phase_scan import _checkpoint,_native_sha,_actual_tick,phase_digest
from mesh_trajectory import mesh_weights
from native_acquisition import fork
from native_campaign import field_for,keys,common_noise
from native_scope import scoped
from receptor import Receiver,DIM
from pack_cache import scoped_pack_cache

def run(seed,root,columns,neurons,device):
 q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=True);q.to(device);src=ExpandedSource(q,seed);initial=_checkpoint(q);w=_native_sha(q);mw=mesh_weights(q)
 rng=np.random.default_rng(seed);maps={'base':[Receiver.zero(neurons) for z in range(columns)]}
 for k in ('a','b','c'):
  maps[k]=[Receiver(rng.normal(size=(neurons,1))*.02,rng.normal(size=(DIM,1))*.2) for z in range(columns)]
 count=ticks=history=common=exact=0;lat=[0,0];active=[0,0];matches=[]
 try:
  hist=field_for(seed,'cachehistory',0,0)
  with q.evaluation_context(strict_content=True):
   for ph in (1,7,22):
    with scoped(q,hist,'portable_both'):
     while history<ph:_actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
    anchor=phase_digest(q);field=field_for(seed,'cache',ph,0)
    for key in keys((0,1,2,3)):
     a={k:fork(q,src,key,seed,anchor,w,field,k,maps) for k in maps};ticks+=len(maps)
     with scoped_pack_cache(8) as cache:
      b={k:fork(q,src,key,seed,anchor,w,field,k,maps) for k in maps};ticks+=len(maps);st=cache.stats()
     for k in maps:
      x,y=a[k],b[k];n,m=common_noise(x,y,same_route=True);common+=n;count+=1
      equal=bool(np.array_equal(x['row']['spikes'],y['row']['spikes']) and np.array_equal(x['mesh']['activity'],y['mesh']['activity']) and np.array_equal(x['mesh']['final'],y['mesh']['final']) and all(r['tree_conductance']==s['tree_conductance'] for r,s in zip(x['row']['branches'],y['row']['branches'],strict=True)));exact+=int(equal)
      if not equal or n!=m:raise RuntimeError('cached physical divergence')
      for j,z in enumerate((x,y)):
       lat[j]+=sum(r['tangent_math_ns'] for r in z['row']['branches']);active[j]+=len(z['row']['branches'])
     matches.append(st)
  if _checkpoint(q)!=initial or _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('cache native rollback')
  return dict(seed=seed,device=device,actual_device=str(q.moe_cortex.columns[0].pyr.noise.device),actual_ticks=ticks,history=history,pairs=count,bitwise_exact=exact,common_noise_slots=common,tangent_ns_uncached=lat[0],tangent_ns_cached=lat[1],zone_slots=active,cache_hits=sum(x['hits'] for x in matches),cache_misses=sum(x['misses'] for x in matches),cache_max_key_bytes=max(x['key_bytes'] for x in matches),rollback=True)
 finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=4);p.add_argument('--neurons',type=int,default=64);p.add_argument('--device',choices=('cpu','cuda'),default='cpu');p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('actual CUDA missing')
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device)
 a.output.write_text(json.dumps(r,allow_nan=False,indent=2)+'\n');print(r,flush=True)
