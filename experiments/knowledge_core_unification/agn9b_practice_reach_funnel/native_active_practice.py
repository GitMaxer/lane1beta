"""Cross-zone shared contact-coordinate receiver: native causal diagnostics.
Not a durable update: first qualify shared transfer on independent physical
CAL/confirm/HELD before considering consolidation or semantic claims.
"""
import argparse,json,tempfile
from pathlib import Path
import numpy as np,torch
from wide_source import WideSource
from scaled_owner import scaled_owner
from phase_scan import _checkpoint,_native_sha
from mesh_trajectory import mesh_weights
from native_acquisition import panel
from native_campaign import aggregate
from native_consolidation import FIT,CAL,HELD,NAMES,FP,CP,HP
from native_distribution import CONFIRM,CONF_PHASE
from consolidation import Memory
from receptor import Receiver
from physical_residual_fit import acquire_residual_fit
from shared_receptor import acquire_shared,match_global
from homeostatic_gate import arm_gate
from active_practice import phase_evidence,choose,report
from pack_cache import scoped_pack_cache

def coverage(features,maps):
    return {k:dict(total=sum(len(v) for v in features),nonzero=sum(int(np.linalg.norm(d.respond(f))>1e-12) for d,fs in zip(ds,features,strict=True) for f in fs),zone_total=[len(v) for v in features],zone_nonzero=[sum(int(np.linalg.norm(d.respond(f))>1e-12) for f in fs) for d,fs in zip(ds,features,strict=True)]) for k,ds in maps.items()}

def qualify(cal,confirm,held):
    gates={a:arm_gate(cal,a) for a in cal['rows'][0]['metrics'] if a!='base'}
    conf={a:arm_gate(confirm,a) for a in confirm['rows'][0]['metrics'] if a!='base'}
    h=aggregate(held);controls=('fixed','random','sham')
    pick=bool(gates['active']['calibrated'] and gates['active']['gain']>max(gates[k]['gain'] for k in controls)+1e-12)
    confirmed=bool(pick and conf['active']['calibrated'] and conf['active']['gain']>max(conf[k]['gain'] for k in controls)+1e-12)
    qual=bool(confirmed and h['active']['score']>max(h[k]['score'] for k in ('base',*controls))+1e-12 and h['active']['distinct']>0)
    return dict(picked=pick,confirmed=confirmed,qualified=qual,cal_gates=gates,confirm_gates=conf,held=h)

def run(seed,root,columns,neurons,device,quick):
    q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=True)
    if any(any(int((cl.dendrite.mask==i).sum())==0 for i in range(7)) for cl in q.moe_cortex.columns):q.close();raise ValueError('empty branch')
    q.to(device);src=WideSource(q,seed,root);initial=_checkpoint(q);w=_native_sha(q);mw=mesh_weights(q)
    mem=[Memory.empty(neurons) for _ in range(columns)];base=[m.stable for m in mem];allp=[];res=[]
    ff=[cl.w_ff.w_slow.detach().cpu().numpy().copy() for cl in q.moe_cortex.columns]
    fp=(1,2,7) if quick else FP;cp=(3,13) if quick else CP;cf=(9,19) if quick else CONF_PHASE;hp=(5,17) if quick else HP
    try:
        for i,name in enumerate(NAMES):
            fit,pairs,features=panel(q,src,seed,w,mw,'active-practice-scout'+name,FIT[i],fp,dict(base=base),'base',collect=True);allp.append(fit)
            ev=phase_evidence(pairs,fp);choices=choose(ev,2 if quick else 3,seed+100*i)
            maps0=[];evidence={};budget={};receipts={}
            for arm,ph in choices.items():
                pract,pp,pf=panel(q,src,seed,w,mw,'active-practice-fit'+name,FIT[i],ph,dict(base=base),'base',collect=True)
                pract['stage']+='-'+arm;allp.append(pract);budget[arm]=pract['ticks']
                d,le=acquire_residual_fit(pairs+pp,mem,'fit');maps0.append(d);evidence[arm]=le
                receipts[arm]=report(phase_evidence(pp,ph))
            if len(set(budget.values()))!=1:raise RuntimeError('practice costs differ')
            from eligibility import permute_delta
            names=('active','fixed','random','sham');maps,norms,cap=match_global(*maps0,[permute_delta(m,seed+12345+i*100+z) for z,m in enumerate(maps0[0])])
            specs=dict(base=base,**dict(zip(names,maps,strict=True)))
            cal,_,calf=panel(q,src,seed,w,mw,'active-practice-cal'+name,[CAL[i]],cp,specs,'base',collect=True);allp.append(cal)
            con,_,conf=panel(q,src,seed,w,mw,'active-practice-confirm'+name,CONFIRM[i],cf,specs,'base',collect=True);allp.append(con)
            held,_,heldf=panel(q,src,seed,w,mw,'active-practice-held'+name,[HELD[i],(HELD[i][0],HELD[i][1],29,30)],hp,specs,'base',collect=True);allp.append(held)
            res.append(dict(stage=name,scout=report(ev),scout_witness={str(k):[list(t)+[v] for t,v in sorted(x.items())] for k,x in ev.items()},choices=choices,practice_budget=budget,practice_receipts=receipts,evidence=evidence,norms_before=norms,matched_norm=cap,norms_after=[float(np.sqrt(sum(x.norm**2 for x in v))) for v in maps],
              coverage=dict(fit=coverage(features,specs),cal=coverage(calf,specs),confirm=coverage(conf,specs),held=coverage(heldf,specs)),**qualify(cal,con,held)))
        if _checkpoint(q)!=initial or _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('rollback')
        checks=[c for p in allp for r in p['rows'] for c in r['checks']]
        return dict(version='AGN-active-practice-v1',seed=seed,device=device,actual_device=str(q.moe_cortex.columns[0].pyr.noise.device),quick=quick,actual_ticks=sum(p['ticks'] for p in allp),
            checks={k:sum(c[k] for c in checks) for k in checks[0]},realized_margin_slots=sum(p['predictor_slots'] for p in allp),max_realized_margin_error=max(p['max_realized_margin_error'] for p in allp),
            stages=res,phase_panels=allp,rollback=True,admitted_updates=0)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,required=True);p.add_argument('--neurons',type=int,required=True);p.add_argument('--device',choices=('cpu','cuda'),default='cpu');p.add_argument('--quick',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('actual CUDA missing')
 with tempfile.TemporaryDirectory() as t:
  with scoped_pack_cache(8) as cache:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,a.quick);r['pack_cache']=cache.stats()
 a.output.write_text(json.dumps(r,allow_nan=False,indent=2)+'\n');print({k:v for k,v in r.items() if k not in ('stages','phase_panels')},flush=True)
