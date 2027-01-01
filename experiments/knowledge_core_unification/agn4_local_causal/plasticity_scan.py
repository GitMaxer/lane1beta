"""FIT actual prestate snapshots -> local map A/B -> independent actual Flat.
Never writes or publishes actual native checkpoint/physiology tensors. Source
IDs 0..7 train, 8..15 CAL held, 16..23 HELD. All original native W frozen.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from source_panel import expanded_owner,ExpandedSource,FIT,CAL,HELD,PAIRS
from phase_scan import _actual_tick,_checkpoint,_native_sha,CONTACT_BUDGET,DOSE_FRACTION,BranchAdapter,observe_actual,flatten,phase_digest,cmp,metrics
from observe_pre import observe_pre
from physical_prediction import predict
from local_plasticity import Record,MapAdapter,train,permuted,softprob,TEMP
from blue_contact_native.upstream.native_adapter import digest
TRAIN_PHASE=(1,13,34,89,144,200)
OLD_PHASE=(21,55,111,177)
TEST_PHASE=(1,21,55,89,111,144,177,200)

def collect(q,src,seed,w,phases):
    initial=_checkpoint(q);history=0;ticks=0;pairs={0:[],1:[]};maxerr=0.;cells=0
    with q.evaluation_context(strict_content=True):
      for ph in phases:
        while history<ph:_actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
        anchor=phase_digest(q);cases=[]
        for k in FIT:
            a=BranchAdapter(q,mode='typed',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
            with q.evaluation_context(strict_content=True):
              with observe_pre(q) as (diag,prior):rows=[_actual_tick(q,src,k,'typed',a,learn=False)]
              rr={}
              for b in rows[0]['branches']:
                z=b['zone'];key=(rows[0]['tick'],z);p=prior[key];g=torch.tensor(b['tree_conductance'],dtype=torch.float32);delta=torch.tensor(np.asarray(b['presented_raw_projection'])-np.asarray(b['base_raw_projection']),dtype=torch.float64);alpha=q.moe_cortex.columns[z].dendrite.alpha.detach().clone().double();rn=torch.tensor(np.random.default_rng(seed+2000+9000+z).normal(size=alpha.shape[0]),dtype=torch.float64);m,_=predict(p,g);m=m.detach();actual=diag[key]['margin'];err=float(np.max(abs(actual-m.numpy())));maxerr=max(maxerr,err);cells+=actual.size
                if err>2e-5 or np.any((actual>0)!=(m.numpy()>0)):raise RuntimeError('training predictor mismatch')
                prob=(torch.sigmoid(m/TEMP)*p.open_mask.float()).reshape(-1);rr[z]=Record(p,g,delta,alpha,rn,prob,np.asarray(b['soma_spikes']).copy())
            if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError('collect rollback')
            cases.append(dict(records=rr,rows=rows,diag=flatten(diag,rows)));ticks+=1
        for i,j in PAIRS:
            r=cmp(cases[i],cases[j]);c=r['counts'];
            if not r['same_sensory'] or not r['same_route'] or c['positive_matched']!=c['common_slots']:raise RuntimeError('training source/dose mismatch')
            for z in cases[i]['records']:
                # A and B use distinct source combinations, not separate IDs.
                pairs[z].append((i<4,cases[i]['records'][z],cases[j]['records'][z]))
        print('plastic collect',seed,ph,flush=True)
    if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('collect history rollback')
    return pairs,dict(ticks=ticks,history=history,max_predict_error=maxerr,predict_cells=cells)

def fork(q,src,k,mode,seed,anchor,w,maps):
    a=MapAdapter(q,mode='typed',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION,residuals=maps[mode])
    with q.evaluation_context(strict_content=True):
        with observe_actual(q) as diag:rows=[_actual_tick(q,src,k,'typed',a,learn=False)]
    if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError('held same-state rollback')
    return dict(rows=rows,diag=flatten(diag,rows))

def eval_panel(q,src,seed,w,phases,keys,maps,cohort):
    initial=_checkpoint(q);history=0;ticks=0;out=[]
    with q.evaluation_context(strict_content=True):
      for ph in phases:
        while history<ph:_actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
        anchor=phase_digest(q);cases=[];results=[]
        for k in keys:
            arms={m:fork(q,src,k,m,seed,anchor,w,maps) for m in maps};ticks+=len(arms)
            comparison={m:cmp(v,arms['fixed']) for m,v in arms.items() if m!='fixed'};errors={}
            for m,r in comparison.items():
                c=r['counts'];
                if c['positive_matched']!=c['common_slots'] or not r['same_route']:raise RuntimeError('learned dose/route mismatch')
                err=[]
                for a,b in zip(arms[m]['rows'][0]['branches'],arms['fixed']['rows'][0]['branches'],strict=True):
                    if any(a[k]!=b[k] for k in ('zone','delivered','native_tree_before_redistribution','source','afferent_sha')):raise RuntimeError('native source/tree mismatch')
                    x=np.asarray(a['tree_conductance'],float);y=np.asarray(b['tree_conductance'],float);orig=np.asarray(a['native_tree_before_redistribution'],float)
                    actual=next(d['g_tree'] for key,d in arms[m]['diag'].items() if key[1]==a['zone']);
                    if not np.array_equal(x,actual):raise RuntimeError('actual native delivered conductance mismatch')
                    err.append(dict(zone=a['zone'],angle=a['redistribution_angle'],fixed_angle=b['redistribution_angle'],sum_error=abs(x.sum()-orig.sum()),l2_error=abs(np.linalg.norm(x)-np.linalg.norm(orig)),delta_norm=a['redistribution_delta_norm']))
                errors[m]=err
            retention=None
            if 'afterA' in arms and 'afterB' in arms:retention=cmp(arms['afterA'],arms['afterB'])
            cases.append(arms);results.append(dict(key=k,arms={m:metrics(v) for m,v in arms.items()},comparisons=comparison,conservation=errors,retention=retention))
        pairs=[]
        for i in range(0,len(keys),2):
            p={m:cmp(cases[i][m],cases[i+1][m]) for m in maps};
            if any(not v['same_sensory'] or not v['same_route'] or v['counts']['positive_matched']!=v['counts']['common_slots'] for v in p.values()):raise RuntimeError('role source/dose mismatch')
            pairs.append(dict(pair=[i,i+1],arms=p))
        out.append(dict(prefix_ticks=ph,cases=results,role_pairs=pairs));print('plastic eval',seed,cohort,ph,[(m,sum(p['arms'][m]['counts']['whole_spike_changed']>0 for p in pairs)) for m in maps],flush=True)
    if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('held history rollback')
    return dict(cohort=cohort,actual_ticks=ticks,history_ticks=history,phases=out)

def run(seed,root,quick=False):
    q=expanded_owner(seed,root);src=ExpandedSource(q,seed);w=_native_sha(q);initial=_checkpoint(q)
    try:
      pairs,collection=collect(q,src,seed,w,TRAIN_PHASE[:1] if quick else TRAIN_PHASE);alpha=[c.dendrite.alpha.detach().clone().double() for c in q.moe_cortex.columns];zero=[torch.zeros_like(x) for x in alpha];A=[];B=[];U=[];S=[];reports=[]
      for z,x in enumerate(alpha):
        pa=[(a,b) for a_flag,a,b in pairs[z] if a_flag];pb=[(a,b) for a_flag,a,b in pairs[z] if not a_flag]
        a,ar=train(pa,x,zero[z],steps=3 if quick else 20)
        with torch.no_grad():protected=[(r,softprob(r,a).detach().clone()) for a0,b0 in pa for r in (a0,b0)]
        b,br=train(pb,x,a,steps=3 if quick else 20,protected=protected,penalty=.75);u,ur=train(pb,x,a,steps=3 if quick else 20);s=permuted(b,seed+30000+z)
        A.append(a);B.append(b);U.append(u);S.append(s)
        reports.append(dict(zone=z,A=ar,B=br,B_unprotected=ur,fit_A_pairs=len(pa),fit_B_pairs=len(pb),map_B_digest=digest(b.numpy()),permuted_digest=digest(s.numpy()),permuted_norm=float(torch.linalg.vector_norm(s))))
        print('plastic train',seed,z,'A updates',ar['updates'],'B updates',br['updates'],flush=True)
      maps=dict(fixed=zero,afterA=A,afterB=B,permutedB=S,unprotectedB=U)
      old=eval_panel(q,src,seed,w,OLD_PHASE[:1] if quick else OLD_PHASE,FIT[:4],maps,'OLD_A');cal=eval_panel(q,src,seed,w,TEST_PHASE[:1] if quick else TEST_PHASE,CAL,maps,'CAL_SOURCE');held=eval_panel(q,src,seed,w,TEST_PHASE[:1] if quick else TEST_PHASE,HELD,maps,'HELD_SOURCE');
      if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('full rollback')
      return dict(seed=seed,actual_ticks=collection['ticks']+sum(x['actual_ticks'] for x in (old,cal,held)),source_sha=src.table_sha,cue_sha=src.cue_sha,weight_sha=w,collection=collection,learning=reports,campaigns=[old,cal,held])
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:
    r=run(a.seed,Path(t),a.quick);a.output.write_text(json.dumps(r,allow_nan=False,indent=2))
