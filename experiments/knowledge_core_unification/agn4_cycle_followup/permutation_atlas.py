"""Six-way actual role permutation capacity on identity-disjoint triples.
All 6 orders share unordered direct cue, no label used in native readout.
External six-class centroid only a diagnostic; no SLL or language claim.
"""
from __future__ import annotations
import argparse,itertools,json,tempfile
from pathlib import Path
import numpy as np
import torch
from source_panel import expanded_owner,ExpandedSource,FIT
from scaled_owner import scaled_owner
from phase_scan import _actual_tick,_checkpoint,_native_sha,CONTACT_BUDGET,DOSE_FRACTION,flatten,phase_digest,cmp,metrics
from observe_pre import observe_pre
from mesh_replay import MeshTyped,MeshConserved,MeshReceipt
from adaptive_readout import AdaptiveAdapter
from expanded_scan import check_pair
from blue_contact_native.upstream.native_adapter import digest
PHASES=(1,7,22,34,89,144,200)
ARMS=('typed','fixed','fixed_sham','analytic','analytic_sham')
TRIPLES={'FIT':((0,1,2),(4,5,7)),'CAL':((8,9,10),(12,13,15)),'HELD':((16,17,18),(20,21,23))}
class MeshAdaptive(MeshReceipt,AdaptiveAdapter):pass

def fork(q,src,k,mode,seed,anchor,w):
    kw=dict(mode='typed',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
    if mode=='typed':a=MeshTyped(q,**kw)
    elif mode.startswith('fixed'):a=MeshConserved(q,**kw,angle=.60,sham=mode.endswith('sham'))
    else:a=MeshAdaptive(q,**kw,policy=tuple(1. for _ in q.moe_cortex.columns),variant='sham' if mode.endswith('sham') else 'direct',angle=.35)
    with q.evaluation_context(strict_content=True):
        with observe_pre(q) as (diag,prior):
            if mode.startswith('analytic'):a.prior=prior
            rows=[_actual_tick(q,src,k,'typed',a,learn=False)]
    if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError('same-state rollback')
    if a.mesh['tick']!=rows[0]['tick']:raise RuntimeError('stale mesh')
    return dict(rows=rows,diag=flatten(diag,rows),mesh=a.mesh)

def group_metrics(arms):
    sp=[np.asarray(a['rows'][0]['spikes']) for a in arms];me=[a['mesh']['activity'] for a in arms];fin=[a['mesh']['final'] for a in arms];svec=[x.reshape(-1).astype(float) for x in sp];mvec=[x.reshape(-1).astype(float) for x in me];pairs=matched=diff=eq=mesh=equal_mesh=0;dists=[]
    for i,j in itertools.combinations(range(6),2):
        p=cmp(arms[i],arms[j]);c=p['counts'];pairs+=1
        if not p['same_sensory'] or not p['same_route']:raise RuntimeError('permutation cue/route mismatch')
        if c['positive_matched']!=c['common_slots']:continue
        matched+=1;h=c['whole_spike_changed'];mchanged=not np.array_equal(me[i],me[j]);diff+=h>0;eq+=int(h>0 and sp[i].sum()==sp[j].sum());mesh+=mchanged;equal_mesh+=int(mchanged and sp[i].sum()==sp[j].sum());
        u,v=mvec[i],mvec[j];dists.append(float(np.linalg.norm(u/max(np.linalg.norm(u),1e-30)-v/max(np.linalg.norm(v),1e-30))))
    return dict(unique_spikes=len({digest(x) for x in sp}),unique_mesh=len({digest(x) for x in me}),unique_mesh_support=len({digest(x!=0) for x in me}),unique_final_source=len({digest(x) for x in fin}),pairs=pairs,matched_pairs=matched,spike_diff=diff,equal_count_spike_diff=eq,mesh_diff=mesh,equal_count_mesh_diff=equal_mesh,mean_mesh_distance=float(np.mean(dists)) if dists else None),svec,mvec

def centered(v):
    a=np.asarray(v,float);a-=a.mean(0);n=np.linalg.norm(a,axis=1,keepdims=True);return np.divide(a,n,out=np.zeros_like(a),where=n>1e-10)
def classify(fit,test,seed,sham=False):
    rng=np.random.default_rng(seed);labels=np.tile(np.arange(6),len(fit));x=np.concatenate(fit,0)
    if sham:labels=np.concatenate([rng.permutation(6) for _ in fit]);
    centers=np.stack([x[labels==i].mean(0) for i in range(6)]);n=np.linalg.norm(centers,axis=1,keepdims=True);centers=np.divide(centers,n,out=np.zeros_like(centers),where=n>1e-10);y=np.concatenate(test,0);sim=y@centers.T;pred=sim.argmax(1);true=np.tile(np.arange(6),len(test));ties=np.sum(np.isclose(sim,sim.max(1,keepdims=True),rtol=0,atol=1e-10),axis=1)>1;ok=(np.linalg.norm(y,axis=1)>1e-10)&~ties
    return dict(correct=int(np.count_nonzero(ok&(pred==true))),covered=int(ok.sum()),assigned=len(true))

def run(seed,root,columns,neurons,quick=False):
    q=expanded_owner(seed,root) if (columns,neurons)==(2,32) else scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=False);src=ExpandedSource(q,seed);w=_native_sha(q);initial=_checkpoint(q);history=0;ticks=0;out=[];probes={m:{k:{'spikes':[],'mesh':[]} for k in TRIPLES} for m in ARMS}
    try:
      with q.evaluation_context(strict_content=True):
        for ph in PHASES[:1] if quick else PHASES:
            while history<ph:_actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
            anchor=phase_digest(q);rows=[]
            for cohort,triples in TRIPLES.items():
              for tr in triples:
                perms=list(itertools.permutations(tr));cases=[];checks=[]
                for k in perms:
                    a={m:fork(q,src,k,m,seed,anchor,w) for m in ARMS};ticks+=len(a);cases.append(a);checks.append(dict(fixed=check_pair(a,'fixed','fixed_sham'),analytic=check_pair(a,'analytic','analytic_sham')))
                summary={}
                for m in ARMS:
                    v,svec,mvec=group_metrics([a[m] for a in cases]);summary[m]=v;probes[m][cohort]['spikes'].append(centered(svec));probes[m][cohort]['mesh'].append(centered(mvec))
                rows.append(dict(cohort=cohort,triple=tr,arms=summary,checks=checks))
            out.append(dict(phase=ph,groups=rows));print('atlas',seed,columns,neurons,ph,[(m,sum(x['arms'][m]['spike_diff'] for x in rows if x['cohort']=='HELD'),max(x['arms'][m]['unique_spikes'] for x in rows if x['cohort']=='HELD')) for m in ARMS],flush=True)
      if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('history rollback')
      results={m:{c:{t:{'actual':classify(probes[m]['FIT'][t],probes[m][c][t],seed),'label_sham':classify(probes[m]['FIT'][t],probes[m][c][t],seed,True)} for t in ('spikes','mesh')} for c in ('CAL','HELD')} for m in ARMS}
      return dict(seed=seed,columns=columns,neurons=neurons,actual_ticks=ticks,history_ticks=history,source_sha=src.table_sha,cue_sha=src.cue_sha,native_weight_sha=w,phases=out,diagnostic_probe=results)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=2);p.add_argument('--neurons',type=int,default=32);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons);a.output.write_text(json.dumps(r,allow_nan=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else (_ for _ in ()).throw(TypeError(type(x).__name__))))
