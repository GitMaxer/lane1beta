"""Role-relative margin objective: no forced sibling spike copying.
Actual witnessed FIT pairs and physical slopes, exact finite receptor geometry,
independent native CAL/confirm/HELD; no changes to thresholds or writes.
"""
import argparse,json,tempfile
from pathlib import Path
import numpy as np,torch
from native_inverse import capture_fit,acquire as endpoint_inverse,WideSource,scaled_owner,_checkpoint,_native_sha,mesh_weights,panel,aggregate,FIT,CAL,HELD,NAMES,FP,CP,HP,CONFIRM,CONF_PHASE,Memory,acquire_residual_fit,match_global,arm_gate,permute_delta,scoped_pack_cache
from native_shared_state import coverage
from pair_local import observed
from phase_witness import bank,cross_phase_teacher
from relative_credit import fit
from fit_joint_templates import templates

def examples(pairs,z):
    out=[];stats=dict(role_witness=0,peer_witness=0,cross_phase=0,role_eligible=0,context_constraints=0,conflict=0)
    if len(pairs)%2 or any(pairs[i]['phase']!=pairs[i+1]['phase'] for i in range(0,len(pairs),2)):raise ValueError('context provenance')
    n=next((len(p['zones'][z][0]['margin']) for p in pairs if z in p['zones']),0);phases=bank(pairs,z,n)
    for i in range(0,len(pairs),2):
        a,b=[p['zones'].get(z) for p in pairs[i:i+2]]
        if a is None or b is None:continue
        obs=[observed(*v) for v in (a,b)];ctx=[observed(a[k],b[k])[0] for k in (0,1)]
        for j,ends in enumerate((a,b)):
            t,spread,_=obs[j];peer,ps,_=obs[1-j];stats['role_witness']+=int(np.count_nonzero(t));stats['peer_witness']+=int(np.count_nonzero((t==0)&(peer!=0)));stats['conflict']+=int(np.count_nonzero(t*peer<0))
            local_conflict=t*peer<0;weak=np.where(local_conflict,0.,np.where(t==0,.5*peer,.5*t));cross=cross_phase_teacher(phases,pairs[i]['phase'],n);cross=np.where(local_conflict,0.,cross);stats['cross_phase']+=int(np.count_nonzero((weak==0)&(cross!=0)))
            sign=np.sign(np.where(weak*cross<0,0.,np.where(weak==0,.25*cross,weak)));teacher=np.where(weak*cross<0,0.,np.where(weak==0,.25*cross,weak))
            r0,r1=ends;m0,m1=[np.asarray(r['margin'],float) for r in ends];v0,v1=[r['inv'] for r in ends]
            spread=np.maximum(spread,ps);sd=np.sqrt(np.asarray(r0['sd'])**2+np.asarray(r1['sd'])**2+spread**2+.025**2)
            physical=np.sqrt((.55*abs(np.asarray(r0['slope']))*v0['coef'])**2+(.55*abs(np.asarray(r1['slope']))*v1['coef'])**2+sd**2)
            delta=sign*(m0-m1);possible=np.where(sign>0,v0['mh']-v1['ml'],v1['mh']-v0['ml'])
            # Target relative signed contrast, not a demanded spike identity.
            # Do not impose unattested teacher on another cell.
            target=np.minimum(np.maximum(delta,0.)+.10*physical,np.maximum(possible,0.))
            chem=min(float(r0['chemistry']),float(r1['chemistry']))
            eligible=(sign!=0)&v0['cert']&v1['cert']&r0['open']&r1['open']&(v0['coef']>1e-12)&(v1['coef']>1e-12)&(chem>0)&(possible>=0.)&(target>delta+1e-8)
            weight=np.sqrt(abs(teacher)*chem)*eligible
            stats['role_eligible']+=int(eligible.sum())
            if not np.any(eligible):continue
            ep=[]
            for k,r in enumerate(ends):
                v=r['inv'];m=np.asarray(r['margin'],float);ct=ctx[k]*(1 if j==0 else -1);ctxsign=np.sign(ct);ctxmask=(ct!=0)&r['open']&v['cert'];stats['context_constraints']+=int(ctxmask.sum())
                ep.append(dict(feature=r['feature'],basis=r['basis'],direction=v['direction'],base=v['base'],coef=v['coef'],target=v['base'],sign=np.zeros(n),weight=np.zeros(n),margin=m,slope=np.asarray(r['slope']),actual=v['base']+v['coef']*v['direction'],ctx_sign=ctxsign,ctx_target=np.minimum(abs(m),.10*physical),ctx_weight=ctxmask*np.sqrt(float(r['chemistry']))))
            out.append(dict(endpoints=ep,role_sign=sign,role_target=target,role_weight=weight))
    return out,stats

def acquire(pairs,mem,guard):
    out=[];stats=[]
    for z,m in enumerate(mem):
        rows,info=examples(pairs,z);ready=float(np.mean([x['chemistry'] for v in pairs for x in v['zones'].get(z,())])) if rows else 0.
        d,r=fit(rows,m.witness.basis,m.stable.n,ready,guard=guard);out.append(d);stats.append(dict(**info,**r,readiness=ready))
    return out,stats

def qualify(cal,confirm,held):
    gates={a:arm_gate(cal,a) for a in cal['rows'][0]['metrics'] if a!='base'}
    conf={a:arm_gate(confirm,a) for a in confirm['rows'][0]['metrics'] if a!='base'}
    h=aggregate(held);controls=('linear','endpoint','relative','sham')
    pick=bool(gates['guarded_relative']['calibrated'] and gates['guarded_relative']['gain']>max(gates[k]['gain'] for k in controls)+1e-12)
    confirmed=bool(pick and conf['guarded_relative']['calibrated'] and conf['guarded_relative']['gain']>max(conf[k]['gain'] for k in controls)+1e-12)
    qual=bool(confirmed and h['guarded_relative']['score']>max(h[k]['score'] for k in ('base',*controls))+1e-12 and h['guarded_relative']['distinct']>0)
    return dict(picked=pick,confirmed=confirmed,qualified=qual,cal_gates=gates,confirm_gates=conf,held=h)

def run(seed,root,columns,neurons,device,quick):
    q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=True)
    if any(any(int((cl.dendrite.mask==i).sum())==0 for i in range(7)) for cl in q.moe_cortex.columns):q.close();raise ValueError('empty branch')
    q.to(device);src=WideSource(q,seed,root);initial=_checkpoint(q);w=_native_sha(q);mw=mesh_weights(q);mem=[Memory.empty(neurons) for _ in range(columns)];base=[m.stable for m in mem];allp=[];res=[]
    fp=(1,2,7) if quick else FP;cp=(3,13) if quick else CP;cf=(9,19) if quick else CONF_PHASE;hp=(5,17) if quick else HP
    try:
        for i,name in enumerate(NAMES):
            with capture_fit():fitp,pairs,features=panel(q,src,seed,w,mw,'relative-fit'+name,FIT[i],fp,dict(base=base),'base',collect=True)
            allp.append(fitp);joint=templates(pairs,columns);linear,le=acquire_residual_fit(pairs,mem,'fit');endpoint,ee=endpoint_inverse(pairs,mem,False);rel,re=acquire(pairs,mem,0.);guard,ge=acquire(pairs,mem,1.)
            names=('linear','endpoint','relative','guarded_relative','sham');sham=[permute_delta(x,seed+100*i+z) for z,x in enumerate(guard)];maps,norms,cap=match_global(linear,endpoint,rel,guard,sham)
            specs=dict(base=base,**dict(zip(names,maps,strict=True)))
            cal,_,calf=panel(q,src,seed,w,mw,'relative-cal'+name,[CAL[i]],cp,specs,'base',collect=True);allp.append(cal)
            con,_,conf=panel(q,src,seed,w,mw,'relative-confirm'+name,CONFIRM[i],cf,specs,'base',collect=True);allp.append(con)
            held,_,heldf=panel(q,src,seed,w,mw,'relative-held'+name,[HELD[i],(HELD[i][0],HELD[i][1],29,30)],hp,specs,'base',collect=True);allp.append(held)
            res.append(dict(stage=name,joint_feasibility=joint,evidence=dict(linear=le,endpoint=ee,relative=re,guarded_relative=ge),norms_before=norms,matched_norm=cap,norms_after=[float(np.sqrt(sum(x.norm**2 for x in m))) for m in maps],coverage=dict(fit=coverage(features,specs),cal=coverage(calf,specs),confirm=coverage(conf,specs),held=coverage(heldf,specs)),**qualify(cal,con,held)))
        if _checkpoint(q)!=initial or _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('rollback')
        checks=[c for p in allp for r in p['rows'] for c in r['checks']]
        return dict(version='AGN-relative-v1',seed=seed,device=device,actual_device=str(q.moe_cortex.columns[0].pyr.noise.device),quick=quick,actual_ticks=sum(p['ticks'] for p in allp),checks={k:sum(c[k] for c in checks) for k in checks[0]},realized_margin_slots=sum(p['predictor_slots'] for p in allp),max_realized_margin_error=max(p['max_realized_margin_error'] for p in allp),stages=res,phase_panels=allp,rollback=True,admitted_updates=0)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,required=True);p.add_argument('--neurons',type=int,required=True);p.add_argument('--device',choices=('cpu','cuda'),default='cpu');p.add_argument('--quick',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('actual CUDA missing')
 with tempfile.TemporaryDirectory() as t:
  with scoped_pack_cache(8) as cache:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,a.quick);r['pack_cache']=cache.stats()
 a.output.write_text(json.dumps(r,allow_nan=False,indent=2)+'\n');print({k:v for k,v in r.items() if k not in ('stages','phase_panels')},flush=True)
