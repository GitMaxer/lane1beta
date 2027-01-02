"""Native same identity-pair swaps across unrelated context views: compare
full, role-only, context-only and wrong lane control with matched random decks.
Role-view is predefined typed readout, not autonomous semantic identification.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from source_panel import ExpandedSource,FIT
from scaled_owner import scaled_owner
from phase_scan import _actual_tick,_checkpoint,_native_sha,CONTACT_BUDGET,DOSE_FRACTION,flatten,phase_digest
from observe_pre import observe_pre
from mesh_replay import MeshTyped
from role_view import ViewAdapter,VIEWS
from contact_scan import pair_stats
from expanded_scan import check_pair
from context_alignment import align
PHASES=(1,3,7,22,34,144,200);ENTITIES=((16,17),(22,23));CONTEXTS=(18,19,20,21)
ARMS=('typed',)+tuple(a for m in VIEWS for a in (m,m+'_random'))
def fork(q,src,k,mode,seed,anchor,w):
 kw=dict(mode='typed',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
 a=MeshTyped(q,**kw) if mode=='typed' else ViewAdapter(q,**kw,mix=.5,control='random',sham=mode.endswith('_random'),view=mode.removesuffix('_random'))
 with q.evaluation_context(strict_content=True):
    with observe_pre(q) as (diag,prior):
        if mode!='typed':a.prior=prior
        rows=[_actual_tick(q,src,k,'typed',a,learn=False)]
 if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError('physical rollback drift')
 if mode!='typed':
    for key,(e,m) in a.predictions.items():
        if not np.array_equal(e.reshape(diag[key]['emitted'].shape),diag[key]['emitted']!=0):raise RuntimeError('event prediction mismatch')
 return dict(rows=rows,diag=flatten(diag,rows),mesh=a.mesh)
def run(seed,root,columns,neurons,device,quick=False):
 q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=False);q.to(device);dev=str(q.moe_cortex.columns[0].pyr.v_s.device);src=ExpandedSource(q,seed);initial=_checkpoint(q);w=_native_sha(q);ticks=history=0;out=[]
 try:
    with q.evaluation_context(strict_content=True):
      for ph in PHASES[:1] if quick else PHASES:
        while history<ph:_actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
        anchor=phase_digest(q);groups=[]
        for i,j in ENTITIES:
          rows=[];sp={m:[] for m in ARMS};me={m:[] for m in ARMS};eq={m:[] for m in ARMS};aa=[];bb=[]
          for c in CONTEXTS:
            a={m:fork(q,src,(i,j,c),m,seed,anchor,w) for m in ARMS};b={m:fork(q,src,(j,i,c),m,seed,anchor,w) for m in ARMS};ticks+=2*len(ARMS)
            row={};checks={side:{m:check_pair(case,m,m+'_random') for m in VIEWS} for side,case in [('a',a),('b',b)]}
            for m in ARMS:
              r,s,d=pair_stats(a[m],b[m]);sp[m].append(s);me[m].append(d);eq[m].append(r['eq_count']);row[m]=r
            rows.append(dict(context=c,arms=row,checks=checks));aa.append(a);bb.append(b)
          ret=[]
          for side,cases in [('A',aa),('B',bb)]:
            for i0,j0 in __import__('itertools').combinations(range(len(cases)),2):
                x,y=cases[i0],cases[j0];values={}
                def vector(a,b):
                    ss=np.asarray(a['rows'][0]['spikes'],float).reshape(-1)-np.asarray(b['rows'][0]['spikes'],float).reshape(-1);u=a['mesh']['activity'].astype(float).reshape(-1);v=b['mesh']['activity'].astype(float).reshape(-1);return ss,u/max(np.linalg.norm(u),1e-30)-v/max(np.linalg.norm(v),1e-30)
                base_s,base_m=vector(x['typed'],y['typed'])
                for m in ARMS:
                    ds,dm=vector(x[m],y[m]);sn=np.linalg.norm(ds)*np.linalg.norm(base_s);mn=np.linalg.norm(dm)*np.linalg.norm(base_m)
                    values[m]=dict(spike_distinct=bool(np.any(ds!=0)),mesh_distinct=bool(np.any(dm!=0)),typed_spike_distinct=bool(np.any(base_s!=0)),typed_mesh_distinct=bool(np.any(base_m!=0)),spike_cosine=float(ds@base_s/sn) if sn>1e-12 else None,mesh_cosine=float(dm@base_m/mn) if mn>1e-12 else None)
                ret.append(dict(side=side,contexts=[CONTEXTS[i0],CONTEXTS[j0]],arms=values))
          groups.append(dict(entities=[i,j],rows=rows,context_retention=ret,arms={m:dict(spike_alignment=align(sp[m],eq[m]),mesh_alignment=align(me[m],eq[m])) for m in ARMS}))
        print('view context',seed,device,ph,[(m,sum(x['arms'][m]['bits']>0 and x['arms'][m]['eq_count'] for g in groups for x in g['rows'])) for m in ARMS],flush=True);out.append(dict(phase=ph,groups=groups))
    if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('history rollback')
    return dict(seed=seed,actual_ticks=ticks,history=history,columns=columns,neurons=neurons,device=dev,source_sha=src.table_sha,cue_sha=src.cue_sha,weight_sha=w,entity_panel=ENTITIES,context_panel=CONTEXTS,phases=out)
 finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=2);p.add_argument('--neurons',type=int,default=32);p.add_argument('--device',default='cpu');p.add_argument('--quick',action='store_true');p.add_argument('--short',action='store_true');p.add_argument('--alternate-panel',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 if a.short:PHASES=(1,22,89)
 if a.alternate_panel:ENTITIES=((8,9),(14,15));CONTEXTS=(10,11,12,13)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,a.quick);a.output.write_text(json.dumps(r,allow_nan=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else (_ for _ in ()).throw(TypeError(type(v).__name__))))
