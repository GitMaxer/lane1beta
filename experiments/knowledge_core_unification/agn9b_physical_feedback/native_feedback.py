"""AGN-9B opt-in paired causal credit with independent CAL/confirm/HELD.
No language or checkpoint claim. Freeze native owner, common semantic noise,
real field doses and exact rollback. CAL selection cannot read confirm/HELD.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from wide_source import WideSource
from balanced_credit import acquire_balanced
from contrast_credit import acquire_contrast
from context_guard import acquire_guarded
from reach_diagnostic import summarize_reach
from distribution_credit import acquire_distribution
from feedback_credit import select_blocks
from receptor import Receiver
from distribution_adapter import scoped_distribution_receipts
from pack_cache import scoped_pack_cache
from scaled_owner import scaled_owner
from phase_scan import _checkpoint,_native_sha
from mesh_trajectory import mesh_weights
from native_campaign import aggregate
from native_acquisition import panel,totals
from consolidation import Memory,matrix,propose
from fast_eligibility import acquire_fast
from eligibility import acquire as acquire_hard,permute_delta
from pair_local import acquire_local
from homeostatic_gate import arm_gate,prior_gate
from native_consolidation import FIT,CAL,HELD,TRANSFER,NAMES,FP,CP,RP,HP
# Distinct context and physical phase; no final held source in either CAL.
CONFIRM=tuple(((a,b,25,26),(a,b,27,28)) for a,b,_,_ in CAL)
CONF_PHASE=(9,19,43,73,101,137,173,211)
DECK=(('soft1','soft',1.),('peer21','peer2',1.),('guard1','guard',1.),('feedback1','feedback',1.))
FEEDBACK_PHASE=(4,12,31,50,78,116)


def materialize(mem,delta,evidence,scale,perm_seed=None):
    out=[[],[],[]];rs=[]
    for z,m in enumerate(mem):
        d=delta[z].scaled(scale)
        if perm_seed is not None:d=permute_delta(d,perm_seed+z)
        f,c,n,r=propose(m,d,evidence[z]['readiness']);out[0].append(f);out[1].append(c);out[2].append(n);rs.append(r)
    return out,rs

def run(seed,root,columns,neurons,device,quick=False):
    q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=True)
    # Strict structural eligibility before any outcome: report all counts,
    # fail closed instead of changing native random contact ownership.
    topo=[[int((cl.dendrite.mask==k).sum()) for k in range(7)] for cl in q.moe_cortex.columns]
    if any(min(x)==0 for x in topo):q.close();raise ValueError(f'empty physical branch {topo}')
    q.to(device);src=WideSource(q,seed,root);initial=_checkpoint(q);w=_native_sha(q);mw=mesh_weights(q)
    mem=[Memory.empty(neurons) for _ in range(columns)];fixed=[m.stable for m in mem];before=[];after=[];sealed=[];allp=[];training=[];attempts=[];shams=[]
    fp=(1,2,7) if quick else FP;cp=(3,13) if quick else CP;cfp=(9,19) if quick else CONF_PHASE;rp=(11,) if quick else RP;hp=(5,17) if quick else HP
    try:
        for i,name in enumerate(NAMES):
            base=[m.stable for m in mem];before.append(base)
            fit,pairs,features=panel(q,src,seed,w,mw,'agn9b-fit'+name,FIT[i],fp,dict(base=base),'base',collect=True);allp.append(fit)
            soft,se=acquire_fast(pairs,mem);hard,_,he=acquire_hard(pairs,columns,neurons,[m.witness.basis.T for m in mem]);he=[dict(r,readiness=r['chemical_gate']) for r in he]
            local,le=acquire_local(pairs,mem,rank=2,mode='local');peer1,pe1=acquire_local(pairs,mem,rank=1,mode='peer');peer2,pe2=acquire_local(pairs,mem,rank=2,mode='peer')
            con,ce=acquire_contrast(pairs,mem);guard,ge=acquire_guarded(pairs,mem);balance,be=acquire_balanced(pairs,mem)
            over,oe=acquire_distribution(pairs,mem,'overlap');prod,pe=acquire_distribution(pairs,mem,'product')
            ds=dict(soft=(soft,se),hard=(hard,he),local=(local,le),peer1=(peer1,pe1),peer2=(peer2,pe2),contrast=(con,ce),guard=(guard,ge),balanced=(balance,be),overlap=(over,oe),product=(prod,pe))
            # Physical finite perturbation on independent FIT phases only.
            # Ablate each zone while keeping all other receiver maps unchanged.
            fb_specs=dict(base=base);fb_candidates={};fb_delta={}
            for z,m in enumerate(mem):
                for kind in ('peer2','guard','product'):
                    delta,ev=ds[kind]
                    for scale in (.5,1.):
                        dz=delta[z].scaled(scale)
                        if dz.norm<=1e-12:continue
                        _,compact,_,note=propose(m,dz,ev[z]['readiness'])
                        if not note['changed']:continue
                        arm=f'z{z}_{kind}_{scale}'
                        arr=list(base);arr[z]=compact;fb_specs[arm]=arr
                        fb_candidates[arm]=(z,kind,scale);fb_delta[arm]=(dz,ev[z])
            fb,_,_=panel(q,src,seed,w,mw,'agn9b-feedback-fit'+name,FIT[i],(4,12) if quick else FEEDBACK_PHASE,fb_specs,'base');allp.append(fb)
            winners,fbd=select_blocks(fb,fb_candidates,columns)
            fb_d=[Receiver.zero(neurons) for _ in mem];fb_e=[dict(readiness=0.) for _ in mem]
            for win in winners:fb_d[win['zone']],fb_e[win['zone']]=fb_delta[win['arm']]
            ds['feedback']=(fb_d,fb_e)
            specs=dict(base=base);proposals={};stats={}
            for k,kind,scale in DECK:
                maps,stat=materialize(mem,*ds[kind],scale);proposals[k]=maps;stats[k]=stat
                specs[k+'_fast']=maps[0];specs[k+'_compact']=maps[1]
            cal,_,calf=panel(q,src,seed,w,mw,'agn9b-cal'+name,[CAL[i]],cp,specs,'base',collect=True);allp.append(cal)
            decisions=[]
            for k,kind,scale in DECK:
                fa,co=arm_gate(cal,k+'_fast'),arm_gate(cal,k+'_compact');changed=any(x['changed'] for x in stats[k]);valid=bool(changed and fa['calibrated'] and co['calibrated'])
                decisions.append(dict(name=k,kind=kind,scale=scale,changed=changed,eligible=valid,fast=fa,compact=co))
            eligible=[x for x in decisions if x['eligible']];picked=max(eligible,key=lambda x:(x['compact']['gain'],-x['scale'],x['name'])) if eligible else None
            # Diagnostic attempted candidate always reported, but can't be
            # promoted unless it passed predeclared CAL before confirmation.
            chosen=picked or max(decisions,key=lambda x:(x['compact']['gain'],x['changed'],-x['scale'],x['name']))
            k,kind,scale=chosen['name'],chosen['kind'],chosen['scale'];maps=proposals[k];sham,_=materialize(mem,*ds[kind],scale,perm_seed=seed+12345+i*100)
            confspec=dict(base=base,fast=maps[0],compact=maps[1],naive=maps[2],sham=sham[1])
            con,_,conf=panel(q,src,seed,w,mw,'agn9b-confirm'+name,CONFIRM[i],cfp,confspec,'base',collect=True);allp.append(con)
            old=None
            if i:
                old,_,_=panel(q,src,seed,w,mw,'agn9b-prior'+name,CAL[:i],rp,confspec,'base');allp.append(old)
            oldok,prior=prior_gate(old,'compact',sealed);fastold,fastprior=prior_gate(old,'fast',sealed)
            fa,co,sh=arm_gate(con,'fast'),arm_gate(con,'compact'),arm_gate(con,'sham')
            wit=[];capacity=True;winfo=[]
            for z,m in enumerate(mem):
                new,ok,err=m.witness.extend(features[z]+calf[z]+conf[z]);wit.append(new);capacity=capacity and ok;winfo.append(dict(zone=z,before=m.witness.rank,proposed=new.rank,capacity_ok=ok,error=err))
            # Same-angle actual sham, separate confirm context. Reserve a
            # separate HELD panel, never used for admission.
            beats_sham=co['gain']>max(0.,sh['gain'])+1e-12
            admit=bool(picked and fa['calibrated'] and co['calibrated'] and beats_sham and capacity and oldok and fastold)
            attempts.append(maps[1]);shams.append(sham[1])
            prev=mem
            if admit:mem=[m.promote(c,v,True) for m,c,v in zip(mem,maps[1],wit,strict=True)];sealed.append(i)
            else:assert [m.digest() for m in mem]==[m.digest() for m in prev]
            stable=[m.stable for m in mem];after.append(stable)
            training.append(dict(stage=name,feedback_candidates=fb_candidates,feedback_decisions=fbd,feedback_winners=winners,reach=summarize_reach(pairs,columns),zone_evidence={k:v[1] for k,v in ds.items()},proposals=stats,decisions=decisions,chosen=chosen,picked=bool(picked),confirm=dict(fast=fa,compact=co,sham=sh,beats_sham=beats_sham),prior=prior,fast_prior=fastprior,old_ok=oldok,fast_old_ok=fastold,capacity_ok=capacity,witness=winfo,admitted=admit,actual_update_norm=float(np.sqrt(sum(np.linalg.norm(matrix(a)-matrix(b))**2 for a,b in zip(base,stable,strict=True)))),stable_ranks=[m.stable.rank for m in mem],witness_ranks=[m.witness.rank for m in mem]))
        restored=[Memory.from_state(json.loads(json.dumps(m.state(),allow_nan=False))) for m in mem]
        if [m.digest() for m in restored]!=[m.digest() for m in mem]:raise RuntimeError('receiver restore')
        final=[m.stable for m in restored];held={}
        for i,name in enumerate(NAMES):
            spec=dict(fixed=fixed,before=before[i],after=after[i],afterB=final,attempted=attempts[i],sham=shams[i])
            p,_,_=panel(q,src,seed,w,mw,'agn9b-held'+name,[HELD[i],(HELD[i][0],HELD[i][1],29,30)],hp,spec,'after',restore=i==0);allp.append(p)
            a=aggregate(p);prior=totals(p,'afterB');gain=a['after']['score']-a['before']['score'];acq=bool(i in sealed and gain>1e-12 and a['after']['distinct']>0 and a['after']['score']>a['sham']['score']+1e-12);ret=bool(prior['spike_exact']==prior['mesh_exact']==prior['total'] and prior['old_distinct_pairs']>0)
            held[name]=dict(metrics=a,own_gain=gain,acquired_held=acq,final_retention=prior,retained_after_all=bool(acq and ret))
        p,_,_=panel(q,src,seed,w,mw,'agn9b-transfer',((31,32,29,30),),hp,dict(fixed=fixed,afterB=final),'fixed');allp.append(p)
        if _checkpoint(q)!=initial or _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('native rollback')
        checks=[c for p in allp for r in p['rows'] for c in r['checks']];ticks=sum(p['ticks'] for p in allp)
        for p in allp:assert p['ticks']==p['history']+sum(4*len(r['metrics']) for r in p['rows'])+len(p['restored_physical'])
        return dict(version='AGN9B-v5-feedback',seed=seed,columns=columns,neurons=neurons,device=device,quick=quick,stochastic=True,topology=topo,source_sha=src.table_sha,cue_sha=src.cue_sha,actual_device=str(q.moe_cortex.columns[0].pyr.noise.device),actual_ticks=ticks,sealed=[NAMES[i] for i in sealed],training=training,held=held,transfer=aggregate(p),three_skill_retention=bool(len(sealed)==3 and all(x['retained_after_all'] for x in held.values())),memory_bytes=sum(m.nbytes for m in restored),stable_ranks=[m.stable.rank for m in restored],witness_ranks=[m.witness.rank for m in restored],checks={k:sum(c[k] for c in checks) for k in checks[0]},realized_margin_slots=sum(p['predictor_slots'] for p in allp),max_realized_margin_error=max(p['max_realized_margin_error'] for p in allp),phase_panels=allp,rollback=True,restored=True)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=4);p.add_argument('--neurons',type=int,default=64);p.add_argument('--device',choices=('cpu','cuda'),default='cpu');p.add_argument('--quick',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('actual CUDA required')
 with tempfile.TemporaryDirectory() as t:
  with scoped_distribution_receipts(),scoped_pack_cache(8) as cache:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,a.quick);r['pack_cache']=cache.stats()
 a.output.write_text(json.dumps(r,allow_nan=False,indent=2)+'\n');print(json.dumps({k:v for k,v in r.items() if k not in ('phase_panels','training','held','transfer')},allow_nan=False),flush=True)
