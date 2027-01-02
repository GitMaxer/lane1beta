"""AGN experimental temporal eligibility over distinct native input ticks.
Each path has three different context presentations; no multipass MESH and
no decoder change. Common exogenous field, exact initial owner rollback.
Only first tick is same-state/equal-angle; later physiological divergence
is part of the causal path, explicitly not treated as an equal-state fork.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np,torch
from scaled_owner import scaled_owner
from wide_source import WideSource
from source_panel import FIT as HISTORY
from phase_scan import _checkpoint,_native_sha,_actual_tick,phase_digest,CONTACT_BUDGET,DOSE_FRACTION
from mesh_trajectory import mesh_weights
from native_scope import scoped
from agn2_native.phys_trace import observe_actual
from receiver_adapter import ReceiverAdapter
from native_campaign import field_for,common_noise,check_endpoints,summarize,aggregate
from plasticity import context_retention
from consolidation import Memory,propose
from eligibility import permute_delta
from trajectory_credit import acquire_trajectory
from homeostatic_gate import arm_gate
NAMES=('A','B','C')
FIT=((0,1,(2,3,6),(2,7,6)),(4,5,(2,3,10),(2,11,10)),(12,13,(2,3,14),(2,15,14)))
CAL=tuple((a,b,(8,25,9),(8,26,9)) for a,b,_,_ in FIT)
HELD=((0,1,(16,29,17),(16,30,17)),(4,5,(18,29,19),(18,30,19)),(12,13,(20,29,21),(20,30,21)))

def paths(group):
 a,b,x,y=group
 return [tuple((a,b,c) for c in x),tuple((b,a,c) for c in x),tuple((a,b,c) for c in y),tuple((b,a,c) for c in y)]

def path_fork(q,src,keys,seed,anchor,w,field,arm,specs,collect=False):
    out=[];errors=[];events=[]
    with q.evaluation_context(strict_content=True):
        for k in keys:
            a=ReceiverAdapter(q,mode='typed',seed=seed+2000,arm=arm,specs=specs,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
            with scoped(q,field,'portable_both') as receipt:
                with observe_actual(q) as diag:r=_actual_tick(q,src,k,'typed',a,learn=False)
                t=r['tick'];draws={z:receipt[(t,z)] for z in r['active_experts']}
                if set(receipt)!={(t,z) for z in draws} or not draws or a.mesh['tick']!=t:raise RuntimeError('trajectory physical coverage')
                if any(v['background_uniform'] is None or 'ou_innovation' not in v or v['ou_n']<=0 for v in draws.values()):raise RuntimeError('trajectory stochastic coverage')
                errors.extend(a.verify_actual(r,diag));events.append(a.events(r,diag) if collect else {})
                out.append(dict(row=r,draws=draws,mesh=a.mesh))
    if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError('trajectory exact rollback')
    return out,events,errors

def seq_panel(q,src,seed,w,mw,stage,group,phases,specs,collect=False):
    initial=_checkpoint(q);history=ticks=0;rows=[];pairs=[];errors=[];hist=field_for(seed,'agn-trajectory-history',0,0)
    z=q.moe_cortex.n_columns;n=q.moe_cortex.neurons_per_column;arms=list(specs);paths0=paths(group);pcount=len(paths0[0]);assert all(len(p)==pcount for p in paths0)
    with q.evaluation_context(strict_content=True):
      for ph in phases:
        with scoped(q,hist,'portable_both') as trace:
          while history<ph:
            r=_actual_tick(q,src,HISTORY[history%len(HISTORY)],'stock');history+=1;ticks+=1
            if any((r['tick'],i) not in trace for i in r['active_experts']):raise RuntimeError('history random coverage')
        anchor=phase_digest(q);field=field_for(seed,'agn-trajectory-'+stage,ph,0)
        cases={a:[] for a in arms};ev={a:[] for a in arms};first=[];later_noise=0;later_mask=0;later_routes=0;later_total=0
        for path in paths0:
          forks={a:path_fork(q,src,path,seed,anchor,w,field,a,specs,collect and a=='base') for a in arms};ticks+=len(arms)*pcount
          first.append(check_endpoints({a:f[0][0] for a,f in forks.items()}))
          for a,(c,e,err) in forks.items():cases[a].append(c);ev[a].append(e);errors.extend(err)
          for a in arms[1:]:
            for k in range(1,pcount):
              x,y=forks['base'][0][k],forks[a][0][k]
              nn,mm=common_noise(x,y);later_noise+=nn;later_mask+=mm;later_routes+=int(set(x['draws'])==set(y['draws']));later_total+=1
        for a in arms:
          for i,j in ((0,1),(2,3)):
            for k in range(pcount):
              x,y=cases[a][i][k],cases[a][j][k]
              if x['row']['sensory_sha']!=y['row']['sensory_sha']:raise RuntimeError('role trajectory cue mismatch')
              common_noise(x,y,same_route=k==0)
        if collect:
          for i,j in ((0,1),(2,3)):pairs.append(dict(phase=ph,paths=(ev['base'][i],ev['base'][j])))
        metrics={};spikes={};temporal={};dose={}
        for a,c in cases.items():
          metrics[a],spikes[a]=summarize([p[-1] for p in c],z,n)
          temporal[a]=[summarize([p[k] for p in c],z,n)[0] for k in range(pcount)]
          # Gate on the complete physical path budget, not only terminal tick.
          metrics[a]=dict(metrics[a]);metrics[a]['load']=float(np.mean([m['load'] for m in temporal[a]]));metrics[a]['atp_drop']=float(np.sum([m['atp_drop'] for m in temporal[a]]));metrics[a]['physical_ns']=sum(m['physical_ns'] for m in temporal[a]);metrics[a]['tangent_math_ns']=sum(m['tangent_math_ns'] for m in temporal[a])
          # Report path-dependent actual normalized physical dose/angle, not
          # a fictional exact match after trajectories have diverged.
          dose[a]=dict(contact=sum(sum(b['delivered_norm'] for b in t['row']['branches']) for p in c for t in p),angle=sum(sum(b['tangent_angle'] for b in t['row']['branches']) for p in c for t in p),load=float(np.mean([sum(t['row']['observed_load']) for p in c for t in p])))
        rows.append(dict(phase=ph,group=0,metrics=metrics,context_retention={a:context_retention(spikes['base'],spikes[a]) for a in arms},trajectory=temporal,doses=dose,first_checks=first,later_noise=later_noise,later_mask=later_mask,later_routes=later_routes,later_total=later_total))
      if _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('trajectory weight change')
    if _checkpoint(q)!=initial:raise RuntimeError('trajectory panel rollback')
    assert ticks==history+len(phases)*len(arms)*4*pcount
    print(stage,seed,'ticks',ticks,'max_error',max(errors),flush=True)
    return dict(stage=stage,ticks=ticks,history=history,path_length=pcount,rows=rows,realized_margin_slots=len(errors),max_realized_margin_error=max(errors)),pairs

def run(seed,root,columns,neurons,device,quick=False):
 q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=True);q.to(device);src=WideSource(q,seed,root);initial=_checkpoint(q);w=_native_sha(q);mw=mesh_weights(q)
 if any(any(int((cl.dendrite.mask==i).sum())==0 for i in range(7)) for cl in q.moe_cortex.columns):q.close();raise ValueError('empty branch')
 mem=[Memory.empty(neurons) for _ in range(columns)];base=[m.stable for m in mem];allp=[];results=[]
 fp=(3,13) if quick else (1,7,22,55,89);cp=(5,17) if quick else (3,13,34,61);hp=(9,19) if quick else (5,17,47,97)
 try:
  for i,name in enumerate(NAMES):
   fit,pairs=seq_panel(q,src,seed,w,mw,'traj-fit'+name,FIT[i],fp,dict(base=base),collect=True);allp.append(fit)
   ds={k:acquire_trajectory(pairs,mem,.65,k) for k in ('ordered','last','reverse','uniform')};specs=dict(base=base);norms={}
   # Match receiver proposal norm per zone to the ordered candidate where
   # possible; no amplification of weak evidence. Same angular physical dose
   # is checked exactly for first tick, later actual dose reported separately.
   ordered=ds['ordered'][0]
   for k,(d,e) in ds.items():
    d=[x.scaled(min(1.,o.norm/max(x.norm,1e-30))) for x,o in zip(d,ordered,strict=True)];specs[k]=[propose(m,x,r['readiness'])[1] for m,x,r in zip(mem,d,e,strict=True)];norms[k]=[x.norm for x in specs[k]]
   specs['sham']=[propose(m,permute_delta(x,seed+100*i+z),e['readiness'])[1] for z,(m,x,e) in enumerate(zip(mem,ordered,ds['ordered'][1],strict=True))];norms['sham']=[x.norm for x in specs['sham']]
   cal,_=seq_panel(q,src,seed,w,mw,'traj-cal'+name,CAL[i],cp,specs);allp.append(cal)
   gates={k:arm_gate(cal,k) for k in specs if k!='base'};g=gates['ordered'];picked=bool(g['calibrated'] and g['gain']>max(gates[k]['gain'] for k in ('last','reverse','uniform','sham'))+1e-12)
   held,_=seq_panel(q,src,seed,w,mw,'traj-held'+name,HELD[i],hp,specs);allp.append(held);h=aggregate(held)
   results.append(dict(stage=name,evidence={k:v[1] for k,v in ds.items()},map_norms=norms,cal=aggregate(cal),gates=gates,picked=picked,held=h,qualified=bool(picked and h['ordered']['score']>max(h[k]['score'] for k in ('base','last','reverse','uniform','sham'))+1e-12)))
  if _checkpoint(q)!=initial or _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('trajectory native rollback')
  return dict(version='AGN-trajectory-v1',seed=seed,device=device,actual_device=str(q.moe_cortex.columns[0].pyr.noise.device),columns=columns,neurons=neurons,source_sha=src.table_sha,cue_sha=src.cue_sha,quick=quick,actual_ticks=sum(p['ticks'] for p in allp),realized_margin_slots=sum(p['realized_margin_slots'] for p in allp),max_realized_margin_error=max(p['max_realized_margin_error'] for p in allp),results=results,phase_panels=allp,rollback=True,native_weights_unchanged=True,admitted_updates=0)
 finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=4);p.add_argument('--neurons',type=int,default=64);p.add_argument('--device',choices=('cpu','cuda'),default='cpu');p.add_argument('--quick',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('actual CUDA missing')
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,a.quick)
 a.output.write_text(json.dumps(r,allow_nan=False,indent=2)+'\n');print({k:v for k,v in r.items() if k not in ('phase_panels','results')},flush=True)
