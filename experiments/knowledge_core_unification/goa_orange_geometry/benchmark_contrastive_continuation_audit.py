"""Frozen GEO38 continuation and all-old credit controls; no new model selection."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_predictive_geometry import SOURCE_SHA,load
from .predictive_geometry_uncertainty import group_weights
from .trust_region_view_revision import source_gate
from .local_contrastive_revision import make_inventory,merge,global_refit,global_score,fit_local,local_score,apply_local,winners
from .benchmark_local_contrastive_revision import ROOT_SHA,stats

def continue_fit(inv,coef,w,reg):
    history=[];t=np.asarray(coef,float)
    for _ in range(3):
        t,st=global_refit(inv,t,w,reg);history.append(st)
        if st['converged']:break
    return t,history

def run(path,result):
    old=json.loads(result.read_text())
    if old['source']!=SOURCE_SHA or old['root_sha']!=ROOT_SHA:raise ValueError('pinned observed source/model')
    actor,act,ds=load(path);out=[]
    for p in old['panels']:
        seed=p['seed'];rev=p['revised'];omit=p['omitted'];new=np.isin(act,list(rev));known=~new&(act!=omit)
        for f in p['views']:
            g=np.asarray(f['people']);bm=np.isin(actor,g[:17])&known;om=np.isin(actor,g[17:27])&known;nm=np.isin(actor,g[27:35])&new
            mp=np.isin(actor,g[27:35])&(act!=omit);cm=np.isin(actor,g[35:43])&(act!=omit);hm=np.isin(actor,g[43:])
            xm,xs,ym,ys=map(np.asarray,f['scales']);X=(ds[f['source']+'_invariant']-xm)/xs;Y=(ds[f['target']+'_invariant']-ym)/ys
            gate_all=source_gate(X,np.asarray(f['centroid']),f['radius'])
            cal=make_inventory(X,Y,actor,act,np.flatnonzero(cm),cm,seed+101);held=make_inventory(X,Y,actor,act,np.flatnonzero(hm),hm,seed+105)
            if cal.digest!=f['cal_digest']or held.digest!=f['held']['inventory_digest']:raise AssertionError('fixed query pool replay')
            bank=make_inventory(X,Y,actor,act,np.flatnonzero(bm),bm,seed+104);oldall=make_inventory(X,Y,actor,act,np.flatnonzero(om),om,seed+102)
            oldix=np.flatnonzero(om&gate_all)
            if not len(oldix):oldix=np.flatnonzero(om)
            oldlocal=make_inventory(X,Y,actor,act,oldix,om,seed+102);actual=make_inventory(X,Y,actor,act,np.flatnonzero(nm),mp,seed+103)
            li,lw=merge([oldlocal,actual],[.5,.5])
            if li.digest!=f['credit_inventory_digests']['actual']:raise AssertionError('fixed actual credit inventory replay')
            coef=np.asarray(f['base_records']['cross_full']['coefficients']);reg=f['base_records']['cross_full']['reg'];base=global_score(held,coef)
            if abs(stats(held,base,rev,omit)['new']['actor_mrr']-f['held']['base']['cross_full']['stats']['new']['actor_mrr'])>1e-14:raise AssertionError('fixed original baseline replay')
            cont,h0=continue_fit(bank,coef,group_weights(bank.actor),reg)
            oi,ow=merge([bank,oldall]);oldonly,h1=continue_fit(oi,cont,ow,reg)
            ni,nw=merge([bank,oldall,actual]);newcoef,h2=continue_fit(ni,np.asarray(f['refit']['coefficients']),nw,reg)
            m=f['primary'];mode=m.removesuffix('_actual');rec=f['records'][m];alpha=rec['trust']['alpha'];local=np.asarray(rec['coefficients'])
            gate=gate_all[held.ids];cg=gate_all[cal.ids];oldmask=~np.isin(cal.act,list(rev));bw=winners(cal,global_score(cal,cont))
            # Stronger frozen base + same actual credit/reg/mode/alpha, no CAL
            # retuning. Audit only; trust feasibility may change after base continuation.
            t,st=fit_local(li,cont,lw,mode,rec['reg'],seed)
            refined_base=global_score(held,cont);refined_local=apply_local(refined_base,local_score(held,t,mode),gate,alpha)
            if refined_base[~gate].tobytes()!=refined_local[~gate].tobytes():raise AssertionError('refined protected score changed')
            C=global_score(cal,cont);S=apply_local(C,local_score(cal,t,mode),cg,alpha)
            bm=stats(cal,C,rev,omit)['old']['actor_mrr'];am=stats(cal,S,rev,omit)['old']['actor_mrr'];chg=float(group_weights(cal.actor[oldmask])@(winners(cal,S)[oldmask]!=bw[oldmask]))
            models={'original_base':base,'original_local':apply_local(base,local_score(held,local,mode),gate,alpha),
                    'continued_base':refined_base,'old_only_global_refit':global_score(held,oldonly),
                    'continued_new_global_refit':global_score(held,newcoef),'continued_base_local_same_reg_alpha':refined_local}
            out.append(dict(seed=seed,source=f['source'],root_original_converged=f['base_records']['cross_full']['converged'],continued_base_fit=h0,old_only_fit=h1,new_global_fit=h2,
                 refined_local_fit=st,refined_local_cal_old_mrr_change=am-bm,refined_local_cal_old_winner_change=chg,
                 refined_local_same_alpha_feasible=bool(am>=bm-.01-1e-12 and chg<=.05+1e-12),protected_scores=int(held.mask[~gate].sum()),
                 modes={k:stats(held,v,rev,omit)for k,v in models.items()}))
    return out
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--descriptors',type=Path,required=True);a.add_argument('--result',type=Path,required=True);a.add_argument('--out',type=Path,required=True);args=a.parse_args();args.out.write_text(json.dumps(run(args.descriptors,args.result),separators=(',',':'),allow_nan=False))
