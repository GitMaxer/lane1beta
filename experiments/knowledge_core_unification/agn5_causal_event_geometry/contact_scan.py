from __future__ import annotations
import argparse,json,tempfile,itertools
from pathlib import Path
import numpy as np
import torch
from source_panel import ExpandedSource,FIT,CAL,HELD,PAIRS
from scaled_owner import scaled_owner
from phase_scan import _actual_tick,_checkpoint,_native_sha,CONTACT_BUDGET,DOSE_FRACTION,flatten,phase_digest,cmp,metrics,observe_actual
from observe_pre import observe_pre
from mesh_replay import MeshTyped
from contact_readout import ContactReadout
from expanded_scan import check_pair
from context_alignment import diff,align
PHASES=(1,7,22,34,89,144,200)
ARMS=('typed','branch','branch_sham','hybrid','hybrid_sham','contact','contact_sham')
MIX={'branch':0.,'hybrid':.5,'contact':1.}

def fork(q,src,k,mode,seed,anchor,w,analytic):
 kw=dict(mode='typed',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
 a=MeshTyped(q,**kw) if mode=='typed' else ContactReadout(q,**kw,mix=MIX[mode.removesuffix('_sham')],sham=mode.endswith('_sham'),analytic=analytic)
 with q.evaluation_context(strict_content=True):
    if analytic:
        with observe_pre(q) as (diag,prior):
            if mode!='typed':a.prior=prior
            rows=[_actual_tick(q,src,k,'typed',a,learn=False)]
    else:
        with observe_actual(q) as diag:rows=[_actual_tick(q,src,k,'typed',a,learn=False)]
 if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError('physical rollback drift')
 if a.mesh['tick']!=rows[0]['tick']:raise RuntimeError('stale mesh')
 return dict(rows=rows,diag=flatten(diag,rows),mesh=a.mesh)

def pair_stats(a,b):
 c=cmp(a,b);z=c['counts'];sa,ma=diff(a,b);sc=a['rows'][0]['spike_count'];sb=b['rows'][0]['spike_count'];
 if not c['same_sensory'] or not c['same_route'] or z['positive_matched']!=z['common_slots']:raise RuntimeError('matched role pair')
 return dict(bits=int(z['whole_spike_changed']),eq_count=bool(sc==sb),spikes_a=int(sc),spikes_b=int(sb),neutral_bits=int(z['whole_spike_changed']-abs(sc-sb)),mesh_changed=not np.array_equal(a['mesh']['activity'],b['mesh']['activity']),mesh_distance=float(np.linalg.norm(ma)),positive_matched=int(z['positive_matched'])),sa,ma

def select(panel,cohort):
 rows=[p for h in panel for p in h['pairs'] if p['cohort']==cohort];s={}
 for m in MIX:
    x=[r['arms'][m] for r in rows];y=[r['arms'][m+'_sham'] for r in rows]
    s[m]=dict(bits=sum(t['bits'] for t in x),neutral=sum(t['neutral_bits'] for t in x),changed=sum(t['bits']>0 for t in x),equal_count=sum(t['bits']>0 and t['eq_count'] for t in x),sham_changed=sum(t['bits']>0 for t in y),sham_neutral=sum(t['neutral_bits'] for t in y),count_drift=sum(abs(t['spikes_a']-t['spikes_b']) for t in x),mesh=sum(t['mesh_changed'] for t in x))
 def score(m):
    z=s[m];return z['neutral']+.25*z['bits']-.25*z['count_drift']-.5*z['sham_neutral']-.25*z['sham_changed']
 selected=max(MIX,key=lambda m:(score(m),-MIX[m]));return selected,s

def run(seed,root,columns,neurons,device,stochastic,quick=False):
 q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=stochastic);q.to(device);dev=str(q.moe_cortex.columns[0].pyr.v_s.device);src=ExpandedSource(q,seed);initial=_checkpoint(q);w=_native_sha(q);ticks=history=0;out=[];analytic=not stochastic
 try:
    with q.evaluation_context(strict_content=True):
      for ph in PHASES[:1] if quick else PHASES:
        while history<ph:_actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
        anchor=phase_digest(q);pairs=[];checks=[];corr=[]
        for cohort,keys in [('FIT',FIT),('CAL',CAL),('HELD',HELD)]:
          for i,j in PAIRS:
            a={m:fork(q,src,keys[i],m,seed,anchor,w,analytic) for m in ARMS};b={m:fork(q,src,keys[j],m,seed,anchor,w,analytic) for m in ARMS};ticks+=2*len(ARMS)
            row={m:pair_stats(a[m],b[m])[0] for m in ARMS};pairs.append(dict(cohort=cohort,pair=[i,j],arms=row))
            for k,case in [(i,a),(j,b)]:
              check={m:check_pair(case,m,m+'_sham') for m in MIX};checks.append(dict(cohort=cohort,key=k,checks=check))
              for v in case['branch']['rows'][0]['branches']:corr.append(v['contact_branch_cos'])
        print('contact',seed,device,ph,[(m,sum(x['arms'][m]['bits']>0 for x in pairs if x['cohort']=='HELD')) for m in ARMS],flush=True)
        out.append(dict(phase=ph,pairs=pairs,checks=checks,mean_branch_contact_cos=float(np.mean(corr))))
    if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('history rollback')
    fit,fstats=select(out,'FIT');cal,cstats=select(out,'CAL');_,hstats=select(out,'HELD');base=cstats['branch'];cand=cstats[fit];qualified=fit!='branch' and cand['changed']>base['changed'] and cand['changed']>cand['sham_changed'] and cand['neutral']>=base['neutral'];selected=fit if qualified else 'branch'
    return dict(seed=seed,actual_ticks=ticks,history=history,columns=columns,neurons=neurons,device=dev,stochastic=stochastic,source_sha=src.table_sha,cue_sha=src.cue_sha,weight_sha=w,fit_selected=fit,cal_best=cal,cal_qualified=qualified,selected=selected,stats={'FIT':fstats,'CAL':cstats,'HELD':hstats},phases=out)
 finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=2);p.add_argument('--neurons',type=int,default=32);p.add_argument('--device',default='cpu');p.add_argument('--stochastic',type=int,default=0);p.add_argument('--quick',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,bool(a.stochastic),a.quick);a.output.write_text(json.dumps(r,allow_nan=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else (_ for _ in ()).throw(TypeError(type(v).__name__))))
