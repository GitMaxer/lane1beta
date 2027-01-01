"""Independent actual directional transfer across unrelated context entities.
Targeted constrained search vs its matched random and permuted controls.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from source_panel import ExpandedSource,FIT
from scaled_owner import scaled_owner
from phase_scan import _actual_tick,_checkpoint,_native_sha,phase_digest
from search_scan import fork,ARMS
from contact_scan import pair_stats
from expanded_scan import check_pair
from context_alignment import align
PHASES=(1,3,7,22,34,144,200);ENTITIES=((16,17),(22,23));CONTEXTS=(18,19,20,21)

def run(seed,root,columns,neurons,device,quick=False):
 q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=False);q.to(device);dev=str(q.moe_cortex.columns[0].pyr.v_s.device);src=ExpandedSource(q,seed);initial=_checkpoint(q);w=_native_sha(q);ticks=history=0;out=[]
 try:
    with q.evaluation_context(strict_content=True):
      for ph in PHASES[:1] if quick else PHASES:
        while history<ph:_actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
        anchor=phase_digest(q);groups=[]
        for i,j in ENTITIES:
          rows=[];sp={m:[] for m in ARMS};me={m:[] for m in ARMS};eq={m:[] for m in ARMS}
          for c in CONTEXTS:
            a={m:fork(q,src,(i,j,c),m,seed,anchor,w) for m in ARMS};b={m:fork(q,src,(j,i,c),m,seed,anchor,w) for m in ARMS};ticks+=2*len(ARMS)
            row={};checks={side:{m:check_pair(case,m,n) for m,n in [('analytic','analytic_sham'),('ladder','ladder_sham'),('search_random','random'),('search_permuted','permuted')]} for side,case in [('a',a),('b',b)]}
            for m in ARMS:
              r,s,d=pair_stats(a[m],b[m]);sp[m].append(s);me[m].append(d);eq[m].append(r['eq_count']);row[m]=r
            rows.append(dict(context=c,arms=row,checks=checks))
          groups.append(dict(entities=[i,j],rows=rows,arms={m:dict(spike_alignment=align(sp[m],eq[m]),mesh_alignment=align(me[m],eq[m])) for m in ARMS}))
        print('search context',seed,device,ph,[(m,sum(x['arms'][m]['bits']>0 and x['arms'][m]['eq_count'] for g in groups for x in g['rows'])) for m in ARMS],flush=True);out.append(dict(phase=ph,groups=groups))
    if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('history rollback')
    return dict(seed=seed,actual_ticks=ticks,history=history,columns=columns,neurons=neurons,device=dev,source_sha=src.table_sha,cue_sha=src.cue_sha,weight_sha=w,phases=out)
 finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=2);p.add_argument('--neurons',type=int,default=32);p.add_argument('--device',default='cpu');p.add_argument('--quick',action='store_true');p.add_argument('--short',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 if a.short:PHASES=(1,22,89)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,a.quick);a.output.write_text(json.dumps(r,allow_nan=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else (_ for _ in ()).throw(TypeError(type(v).__name__))))
