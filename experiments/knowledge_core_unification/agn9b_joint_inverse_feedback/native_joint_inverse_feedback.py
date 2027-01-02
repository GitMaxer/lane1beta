"""Joint physical FIT feedback over a new source cohort. No invented spike
labels, no candidate chosen on CAL/HELD, no writes. If no FIT-qualified arm
stop that stage; a zero map is not a negative acquisition experiment.
"""
import argparse,json,tempfile
from pathlib import Path
import numpy as np,torch
from native_open_inverse import capture_fit,acquire,WideSource,scaled_owner,_checkpoint,_native_sha,mesh_weights,panel,aggregate,FIT,CAL,HELD,NAMES,FP,CP,HP,CONFIRM,CONF_PHASE,Memory,acquire_residual_fit,match_global,arm_gate,permute_delta,PolicyMap,scoped_open
from training_source import TrainingSource
from joint_feedback import select
FP2=(4,12,31,50,78,116)
def run(seed,root,columns,neurons,device,quick):
    q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=True)
    if any(any(int((cl.dendrite.mask==i).sum())==0 for i in range(7)) for cl in q.moe_cortex.columns):q.close();raise ValueError('empty branch')
    q.to(device);oldsrc=WideSource(q,seed,root);src=TrainingSource(q,seed,root)
    if not(np.array_equal(oldsrc.table,src.table[:33]) and all(torch.equal(x,y) for x,y in zip(oldsrc.cues,src.cues[:33],strict=True))):q.close();raise RuntimeError('source prefix')
    initial=_checkpoint(q);w=_native_sha(q);mw=mesh_weights(q);mem=[Memory.empty(neurons) for _ in range(columns)];base=[m.stable for m in mem];allp=[];res=[]
    fp=(1,2,7) if quick else FP;fbp=(4,12) if quick else FP2;cp=(3,13) if quick else CP;cf=(9,19) if quick else CONF_PHASE;hp=(5,17) if quick else HP
    try:
        for i,name in enumerate(NAMES):
            with capture_fit():fitp,pairs,features=panel(q,src,seed,w,mw,'joint-inverse-fit'+name,FIT[i],fp,dict(base=base),'base',collect=True)
            allp.append(fitp);linear,le=acquire_residual_fit(pairs,mem,'fit');static,ie=acquire(pairs,mem,True,'static');aware,ge=acquire(pairs,mem,True,'open')
            ss=[permute_delta(x,seed+100*i+z) for z,x in enumerate(static)];sh=[permute_delta(x,seed+200*i+z) for z,x in enumerate(aware)]
            _,norms,norm=match_global(linear,static,aware,ss,sh);maps,_,_=match_global(linear,static,aware,ss,sh)
            if norm<1e-12:
                res.append(dict(stage=name,matched_norm=norm,norms_before=norms,skipped='zero norm',picked=None,qualified=False));continue
            base_specs=dict(base=base);candidates={}
            for scale in (.25,.5,1.):
                key=str(scale);lin,st,aw,shs,sha=([m.scaled(scale) for m in x] for x in maps)
                names=('linear'+key,'static'+key,'aware'+key,'static_sham'+key,'aware_sham'+key)
                arms=(lin,st,[PolicyMap(x,'open',seed+z) for z,x in enumerate(aw)],shs,[PolicyMap(x,'open',seed+z) for z,x in enumerate(sha)])
                base_specs.update(dict(zip(names,arms,strict=True)))
                candidates[names[1]]=('static',scale,names[0],names[3]);candidates[names[2]]=('aware',scale,names[0],names[4])
            a,b,_,_=FIT[i][0];groups=((a,b,33,34),(a,b,35,36))
            with scoped_open():fb,_,_=panel(q,src,seed,w,mw,'joint-inverse-feedback'+name,groups,fbp,base_specs,'base')
            allp.append(fb);picked,decisions=select(fb,candidates)
            report=dict(stage=name,matched_norm=norm,norms_before=norms,picked=picked,decisions=decisions,evidence=dict(linear=le,static=ie,aware=ge),qualified=False)
            if picked is None:res.append(report);continue
            specs=dict(base=base,candidate=base_specs[picked['arm']],linear=base_specs[picked['linear']],sham=base_specs[picked['sham']])
            with scoped_open():cal,_,_=panel(q,src,seed,w,mw,'joint-inverse-cal'+name,[CAL[i]],cp,specs,'base')
            allp.append(cal)
            with scoped_open():con,_,_=panel(q,src,seed,w,mw,'joint-inverse-confirm'+name,CONFIRM[i],cf,specs,'base')
            allp.append(con)
            with scoped_open():held,_,_=panel(q,src,seed,w,mw,'joint-inverse-held'+name,[HELD[i],(HELD[i][0],HELD[i][1],29,30)],hp,specs,'base')
            allp.append(held);g={x:arm_gate(cal,x) for x in ('candidate','linear','sham')};c={x:arm_gate(con,x) for x in g};h=aggregate(held)
            calok=g['candidate']['calibrated'] and g['candidate']['gain']>max(0.,g['linear']['gain'],g['sham']['gain'])+1e-12
            confok=calok and c['candidate']['calibrated'] and c['candidate']['gain']>max(0.,c['linear']['gain'],c['sham']['gain'])+1e-12
            qual=bool(confok and h['candidate']['score']>max(h[x]['score'] for x in ('base','linear','sham'))+1e-12 and h['candidate']['distinct']>0)
            report.update(cal=g,confirm=c,held=h,cal_ok=bool(calok),confirm_ok=bool(confok),qualified=qual);res.append(report)
        if _checkpoint(q)!=initial or _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('rollback')
        checks=[c for p in allp for r in p['rows'] for c in r['checks']]
        return dict(version='AGN-joint-inverse-feedback-v1',seed=seed,device=device,actual_device=str(q.moe_cortex.columns[0].pyr.noise.device),quick=quick,actual_ticks=sum(p['ticks'] for p in allp),checks={k:sum(c[k] for c in checks) for k in checks[0]},realized_margin_slots=sum(p['predictor_slots'] for p in allp),max_realized_margin_error=max(p['max_realized_margin_error'] for p in allp),stages=res,phase_panels=allp,rollback=True,admitted_updates=0)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,required=True);p.add_argument('--neurons',type=int,required=True);p.add_argument('--device',choices=('cpu','cuda'),default='cpu');p.add_argument('--quick',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('actual CUDA missing')
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,a.quick)
 a.output.write_text(json.dumps(r,allow_nan=False,indent=2)+'\n');print({k:v for k,v in r.items() if k not in ('stages','phase_panels')},flush=True)
