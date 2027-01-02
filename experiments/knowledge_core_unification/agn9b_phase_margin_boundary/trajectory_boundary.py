"""Small predeclared boundary diagnostic for AGN trajectory credit.
Recreate FIT proposals exactly, test fixed CAL phase 3, not HELD selection.
Does not change learning or admission; actual per-tick g/spikes/MESH.
Only scalar aggregates are returned; compare on common feature where feasible.
"""
import argparse,json,tempfile
from pathlib import Path
import numpy as np,torch
from native_trajectory import (FIT,CAL,NAMES,paths,path_fork,seq_panel,HISTORY,
 scaled_owner,WideSource,_checkpoint,_native_sha,mesh_weights,phase_digest,
 field_for,scoped,_actual_tick,Memory,acquire_trajectory,propose,permute_delta,check_endpoints)
from consolidation import matrix

def compare(a,b,x,y,maps,ref='ordered',alt='last'):
    # Compare learned operator action on the same actually delivered feature.
    za={i['zone']:i for i in a['row']['branches']};zb={i['zone']:i for i in b['row']['branches']}
    zones=set(za)&set(zb)&set(x)&set(y);r=dict(zones=len(zones),missing_zones=len(set(za)^set(zb)),operator=0,action=0,feature=0,tree=0,spikes_zone=0,spikes=0,mesh=0,action_max=0.,tree_max=0.)
    for z in zones:
        f=x[z]['feature'];u=maps[ref][z].respond(f);v=maps[alt][z].respond(f)
        err=float(np.linalg.norm(u-v));r['action_max']=max(r['action_max'],err)
        r['operator']+=int(not np.allclose(matrix(maps[ref][z]),matrix(maps[alt][z]),rtol=0.,atol=1e-12))
        r['action']+=int(err>1e-12);r['feature']+=int(not np.array_equal(f,y[z]['feature']))
        g=np.asarray(za[z]['tree_conductance'],np.float32);h=np.asarray(zb[z]['tree_conductance'],np.float32)
        r['tree']+=int(not np.array_equal(g,h));r['tree_max']=max(r['tree_max'],float(np.max(np.abs(g-h))))
        r['spikes_zone']+=int(not np.array_equal(x[z]['spikes'],y[z]['spikes']))
    r['spikes']=int(not np.array_equal(a['row']['spikes'],b['row']['spikes']))
    r['mesh']=int(not(np.array_equal(a['mesh']['activity'],b['mesh']['activity']) and np.array_equal(a['mesh']['final'],b['mesh']['final'])))
    return r

def run(seed,root,columns,neurons,device):
    q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=True);q.to(device);src=WideSource(q,seed,root)
    initial=_checkpoint(q);w=_native_sha(q);mw=mesh_weights(q);mem=[Memory.empty(neurons) for _ in range(columns)];base=[m.stable for m in mem]
    reports=[];ticks=0;slots=0;maxerror=0.
    try:
        for i,name in enumerate(NAMES):
            fit,pairs=seq_panel(q,src,seed,w,mw,'traj-fit'+name,FIT[i],(1,7,22,55,89),dict(base=base),collect=True)
            ticks+=fit['ticks'];slots+=fit['realized_margin_slots'];maxerror=max(maxerror,fit['max_realized_margin_error'])
            ds={k:acquire_trajectory(pairs,mem,.65,k) for k in ('ordered','last','reverse','uniform')};maps=dict(base=base);ordered=ds['ordered'][0]
            for k,(d,e) in ds.items():
                d=[x.scaled(min(1.,o.norm/max(x.norm,1e-30))) for x,o in zip(d,ordered,strict=True)]
                maps[k]=[propose(m,x,r['readiness'])[1] for m,x,r in zip(mem,d,e,strict=True)]
            maps['sham']=[propose(m,permute_delta(x,seed+100*i+z),e['readiness'])[1] for z,(m,x,e) in enumerate(zip(mem,ordered,ds['ordered'][1],strict=True))]
            hist=field_for(seed,'agn-trajectory-history',0,0);rows=[];ph=3
            with q.evaluation_context(strict_content=True):
                with scoped(q,hist,'portable_both') as trace:
                    for j in range(ph):
                        r=_actual_tick(q,src,HISTORY[j%len(HISTORY)],'stock');ticks+=1
                        if any((r['tick'],z) not in trace for z in r['active_experts']):raise RuntimeError('history coverage')
                anchor=phase_digest(q);field=field_for(seed,'agn-trajectory-traj-cal'+name,ph,0)
                for path in paths(CAL[i]):
                    forks={k:path_fork(q,src,path,seed,anchor,w,field,k,maps,True) for k in maps}
                    ticks+=3*len(maps);check_endpoints({k:v[0][0] for k,v in forks.items()})
                    for k,v in forks.items():slots+=len(v[2]);maxerror=max(maxerror,max(v[2]))
                    for k in ('last','reverse','uniform','sham'):
                        a,x,_=forks['ordered'];b,y,_=forks[k]
                        for step in range(3):rows.append(dict(arm=k,step=step,**compare(a[step],b[step],x[step],y[step],maps,alt=k)))
            if _checkpoint(q)!=initial or _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('rollback')
            # Aggregate over all four predeclared role/context trajectories.
            sums=[]
            for arm in ('last','reverse','uniform','sham'):
                for step in range(3):
                    a=[r for r in rows if r['arm']==arm and r['step']==step];assert len(a)==4
                    sums.append(dict(arm=arm,step=step,paths=4,**{k:(max(r[k] for r in a) if k.endswith('_max') else sum(r[k] for r in a)) for k in a[0] if k not in ('arm','step')}))
            reports.append(dict(stage=name,fit_ticks=fit['ticks'],diagnostic_ticks=ph+3*len(maps)*4,summary=sums))
        return dict(version='AGN-trajectory-boundary-v1',seed=seed,device=device,actual_device=str(q.moe_cortex.columns[0].pyr.noise.device),actual_ticks=ticks,realized_margin_slots=slots,max_realized_margin_error=maxerror,stages=reports,rollback=True,admitted_updates=0)
    finally:q.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,required=True);p.add_argument('--neurons',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,'cpu')
    assert r['actual_ticks']==sum(s['fit_ticks']+s['diagnostic_ticks'] for s in r['stages']) and r['max_realized_margin_error']<2e-4
    a.output.write_text(json.dumps(r,allow_nan=False,indent=2)+'\n')
