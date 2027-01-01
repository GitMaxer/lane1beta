"""Probe-free antecedent forecast of physical qualification opportunity.
Features come only from current prior physiological state and past ordinary
stock ticks. FIT probe is a diagnostic target used to train/score predictor,
not an input to forecast selection. No held source response in training.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from source_panel import expanded_owner,ExpandedSource,FIT
from scaled_owner import scaled_owner
from phase_scan import _actual_tick,_checkpoint,_native_sha,phase_digest
from observe_pre import observe_pre
from reachability import reachable
from reachable_scan import fork as bound_fork
GRID=tuple(range(0,201,4))+(1,3,7,13,22,55,89,111,177,197)
GRID=tuple(sorted(set(GRID)))

FEATURES=['clock','open_frac','proxy_min_abs_margin','proxy_near_1','proxy_near_3','proxy_mean','proxy_std','vd_mean','vd_std','va_mean','theta_mean','theta_std','ca_mean','energy_mean','ado_mean','r_ip_mean','past_valid','past_open_frac','past_min_abs_margin','past_near025','past_near1','past_spikes','past_reach','past_up','past_down','past_g_tree','global_atp','global_ado']
def features(q,ph,past):
    p=[c.pyr for c in q.moe_cortex.columns];a={n:np.concatenate([getattr(v,n).detach().cpu().numpy().reshape(-1) for v in p]) for n in ('v_s','theta','v_d','v_a','refr','ca','energy','ado_i','r_ip')};m=a['v_s']-a['theta'];opened=a['refr']<=0;z=abs(m[opened]);z=z if z.size else np.array([100.]);
    f=[float(ph),float(opened.mean()),float(z.min()),float(np.mean(z<1.)),float(np.mean(z<3.)),float(m.mean()),float(m.std()),float(a['v_d'].mean()),float(a['v_d'].std()),float(a['v_a'].mean()),float(a['theta'].mean()),float(a['theta'].std()),float(a['ca'].mean()),float(a['energy'].mean()),float(a['ado_i'].mean()),float(a['r_ip'].mean())]
    f+=past if past is not None else [0.,0.,100.,0.,0.,0.,0.,0.,0.,0.]
    f += [float(q.chemistry.zone_atp.mean()),float(q.chemistry.zone_ado.mean())]
    if len(f)!=len(FEATURES) or not np.isfinite(f).all():raise RuntimeError('invalid antecedent feature vector')
    return f

def past_measure(diag,prior,rows):
    m=[];opens=0;cells=0;u=d=0;gt=[]
    for key,p in prior.items():
        a=diag[key];g=torch.tensor(a['g_tree']);r=reachable(p,g,angle=.35);u+=int(r['up'].sum());d+=int(r['down'].sum());opened=r['open'];v=a['margin'].reshape(-1);m.extend(abs(v[opened]));opens+=int(opened.sum());cells+=v.size;gt.extend(a['g_tree'].reshape(-1))
    z=np.asarray(m) if m else np.array([100.]);return [1.,opens/max(cells,1),float(z.min()),float(np.mean(z<.25)),float(np.mean(z<1.)),float(rows['spike_count']),float(u+d),float(u),float(d),float(np.mean(gt))]

def run(seed,root,grid=GRID,columns=2,neurons=32):
    q=expanded_owner(seed,root) if (columns,neurons)==(2,32) else scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=False);src=ExpandedSource(q,seed);w=_native_sha(q);initial=_checkpoint(q);history=0;ticks=0;rows=[];past=None
    try:
      with q.evaluation_context(strict_content=True):
        for ph in grid:
            while history<ph:
                k=FIT[history%len(FIT)]
                if history+1==ph:
                    with observe_pre(q) as (diag,prior):r=_actual_tick(q,src,k,'stock')
                    past=past_measure(diag,prior,r)
                else:_actual_tick(q,src,k,'stock')
                history+=1;ticks+=1
            x=features(q,ph,past);anchor=phase_digest(q);a=bound_fork(q,src,FIT[0],'typed',seed,anchor,w,angle=.35);ticks+=1
            u=sum(int(v['up'].sum()) for v in a['reach'].values());d=sum(int(v['down'].sum()) for v in a['reach'].values());rows.append(dict(phase=ph,features=x,up=u,down=d,reachable=u+d,opponent_possible=bool(u and d)))
      if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('forecast history rollback')
      return dict(seed=seed,columns=columns,neurons=neurons,features=FEATURES,actual_ticks=ticks,history_ticks=history,probe_ticks=len(grid),source_sha=src.table_sha,cue_sha=src.cue_sha,weight_sha=w,rows=rows)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=2);p.add_argument('--neurons',type=int,default=32);p.add_argument('--output',type=Path,required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),GRID[:4] if a.quick else GRID,a.columns,a.neurons);a.output.write_text(json.dumps(r,allow_nan=False,indent=2))
