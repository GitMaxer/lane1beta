"""One fixed native middle-tick fork after shared ordered onset.
No temporal-history confound in local comparison. Predeclared A / phase3,
all four role/context paths, both original seeds. Same pre-state/random/dose.
"""
import argparse,json,tempfile
from pathlib import Path
import numpy as np,torch
from native_trajectory import (FIT,CAL,paths,seq_panel,path_fork,HISTORY,scaled_owner,
 WideSource,_checkpoint,_native_sha,mesh_weights,phase_digest,field_for,scoped,_actual_tick,
 Memory,acquire_trajectory,propose,permute_delta,check_endpoints,ReceiverAdapter,CONTACT_BUDGET,DOSE_FRACTION,observe_actual)
from trajectory_boundary import compare

def margin_compare(x,y):
    if set(x)!=set(y):raise RuntimeError('same-state routing')
    out=dict(cells=0,open_both=0,gate_changed=0,margin_sign_changed=0,open_sign_changed=0,emitted_changed=0,max_margin_delta_mv=0.,min_open_abs_margin_mv=None)
    for z in x:
        a,b=x[z],y[z];m=np.asarray(a['margin']);n=np.asarray(b['margin']);oa=np.asarray(a['open'],bool);ob=np.asarray(b['open'],bool)
        both=oa&ob;sign=(m>=0)!=(n>=0);sp=np.asarray(a['spikes'])!=np.asarray(b['spikes'])
        out['cells']+=len(m);out['open_both']+=int(both.sum());out['gate_changed']+=int((oa!=ob).sum());out['margin_sign_changed']+=int(sign.sum());out['open_sign_changed']+=int((sign&both).sum());out['emitted_changed']+=int(sp.sum());out['max_margin_delta_mv']=max(out['max_margin_delta_mv'],float(np.max(abs(m-n))))
        if np.any(both):
            o=float(np.min(abs(m[both])));out['min_open_abs_margin_mv']=o if out['min_open_abs_margin_mv'] is None else min(o,out['min_open_abs_margin_mv'])
    return out

def run(seed,root,columns,neurons,device):
    q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=True);q.to(device);src=WideSource(q,seed,root)
    initial=_checkpoint(q);w=_native_sha(q);mw=mesh_weights(q);mem=[Memory.empty(neurons) for _ in range(columns)];base=[m.stable for m in mem]
    try:
        fit,pairs=seq_panel(q,src,seed,w,mw,'traj-fitA',FIT[0],(1,7,22,55,89),dict(base=base),collect=True)
        ds={k:acquire_trajectory(pairs,mem,.65,k) for k in ('ordered','last','reverse','uniform')};maps=dict(base=base);ordered=ds['ordered'][0]
        for k,(d,e) in ds.items():
            d=[x.scaled(min(1.,o.norm/max(x.norm,1e-30))) for x,o in zip(d,ordered,strict=True)];maps[k]=[propose(m,x,r['readiness'])[1] for m,x,r in zip(mem,d,e,strict=True)]
        maps['sham']=[propose(m,permute_delta(x,seed+z),e['readiness'])[1] for z,(m,x,e) in enumerate(zip(mem,ordered,ds['ordered'][1],strict=True))]
        rows=[];ticks=fit['ticks'];errs=[fit['max_realized_margin_error']];checks=[]
        for path in paths(CAL[0]):
            with q.evaluation_context(strict_content=True):
                hist=field_for(seed,'agn-trajectory-history',0,0)
                with scoped(q,hist,'portable_both') as trace:
                    for j in range(3):
                        r=_actual_tick(q,src,HISTORY[j%len(HISTORY)],'stock');ticks+=1
                        if any((r['tick'],z) not in trace for z in r['active_experts']):raise RuntimeError('history coverage')
                field=field_for(seed,'agn-trajectory-traj-calA',3,0)
                # Same ordered onset for every subsequent arm; no early sham
                # divergence can masquerade as middle-tick susceptibility.
                a=ReceiverAdapter(q,mode='typed',seed=seed+2000,arm='ordered',specs=maps,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
                with scoped(q,field,'portable_both') as trace:
                    with observe_actual(q) as diag:r=_actual_tick(q,src,path[0],'typed',a,learn=False)
                    errs.extend(a.verify_actual(r,diag));ticks+=1
                    if any((r['tick'],z) not in trace for z in r['active_experts']):raise RuntimeError('onset field')
                anchor=phase_digest(q);forks={k:path_fork(q,src,(path[1],),seed,anchor,w,field,k,maps,True) for k in maps};ticks+=len(maps)
                checks.append(check_endpoints({k:v[0][0] for k,v in forks.items()}))
                a,x,_=forks['ordered']
                for k,v in forks.items():
                    errs.extend(v[2])
                    if k=='ordered':continue
                    b,y,_=v;rows.append(dict(arm=k,**compare(a[0],b[0],x[0],y[0],maps,alt=k),**margin_compare(x[0],y[0])))
            if _checkpoint(q)!=initial or _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('rollback')
        out=[]
        for k in ('base','last','reverse','uniform','sham'):
            rr=[r for r in rows if r['arm']==k];assert len(rr)==4
            d=dict(arm=k,paths=4)
            for n in rr[0]:
                if n=='arm':continue
                if n=='min_open_abs_margin_mv':d[n]=min((x[n] for x in rr if x[n] is not None),default=None)
                elif n.endswith('_max') or n.startswith('max_'):d[n]=max(x[n] for x in rr)
                else:d[n]=sum(x[n] for x in rr)
            out.append(d)
        assert ticks==fit['ticks']+4*(3+1+len(maps)) and max(errs)<2e-4
        return dict(version='AGN-middle-fork-v1',seed=seed,device=device,actual_ticks=ticks,fit_replay_ticks=fit['ticks'],diagnostic_ticks=ticks-fit['ticks'],max_realized_margin_error=max(errs),checks={k:sum(c[k] for c in checks) for k in checks[0]},summary=out,rollback=True,admitted_updates=0)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,required=True);p.add_argument('--neurons',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,'cpu')
 a.output.write_text(json.dumps(r,allow_nan=False,indent=2)+'\n')
