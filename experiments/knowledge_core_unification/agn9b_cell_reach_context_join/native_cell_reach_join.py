"""Exact replay of previously recorded native CAL panels, now joining at cells."""
import argparse,json,tempfile
from pathlib import Path
from contextlib import contextmanager
import numpy as np,torch
import native_acquisition as na
import open_tangent as ot
from native_cal_reach import diagnostic
from native_shared_open import (WideSource,scaled_owner,_checkpoint,_native_sha,mesh_weights,FIT,CAL,NAMES,FP,CP,Memory,acquire_residual_fit,acquire_shared,match_global,PolicyMap)
from native_campaign import aggregate
from cell_reach_join import join_group,ARMS

@contextmanager
def observe(stats):
    old=na.fork; pending={};group=[];keys=[]
    def fork(q,src,k,seed,anchor,w,field,arm,specs,collect=False):
        r=old(q,src,k,seed,anchor,w,field,arm,specs,True)
        if 'shared_open' not in specs: raise RuntimeError('diagnostic outside controlled panel')
        if arm in pending:raise RuntimeError('duplicate arm')
        if not pending:keys.append(k)
        elif keys[-1]!=k:raise RuntimeError('source join mismatch')
        records={}
        for br in r['row']['branches']:
            z=br['zone'];rec=r['events'][z]
            records[z]={**rec,'conductance':np.asarray(br['tree_conductance'],np.float32).reshape(-1).copy()}
        pending[arm]=records
        if set(pending)==set(specs):
            group.append(dict(pending));pending.clear()
            if len(group)==4:
                join_group(group,stats);group.clear();keys.clear()
        if not collect:r['events']={}
        return r
    na.fork=fork
    try:yield
    finally:na.fork=old
    if pending or group or keys:raise RuntimeError('incomplete group')

def run(seed,root,columns,neurons,device):
    q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=True)
    if any(any(int((cl.dendrite.mask==i).sum())==0 for i in range(7)) for cl in q.moe_cortex.columns):q.close();raise ValueError('empty branch')
    q.to(device);src=WideSource(q,seed,root);initial=_checkpoint(q);w=_native_sha(q);mw=mesh_weights(q);mem=[Memory.empty(neurons) for _ in range(columns)];base=[m.stable for m in mem];ff=[cl.w_ff.w_slow.detach().cpu().numpy().copy() for cl in q.moe_cortex.columns];out=[]
    try:
        for i,name in enumerate(NAMES):
            with ot.scoped_open():fit,pairs,_=na.panel(q,src,seed,w,mw,'shared-open-fit'+name,FIT[i],FP,dict(base=base),'base',collect=True)
            local,_=acquire_residual_fit(pairs,mem,'fit');t,_=acquire_shared(pairs,ff,seed+100*i)
            names=('local','shared','shared_sham');maps,_,norm=match_global(local,*[t[k] for k in names[1:]])
            specs=dict(base=base,**dict(zip(names,maps,strict=True)))
            for key,policy in (('shared_conditioned','conditioned'),('shared_open','open'),('shared_shuffled_open','shuffled_open')):
                specs[key]=[PolicyMap(m,policy,seed+z) for z,m in enumerate(specs['shared'])]
            envelopes=dict(all={},phase={},phase_now=name,endpoint_calls=0);stats={}
            with ot.scoped_open(),diagnostic(envelopes),observe(stats):
                cal,_,_=na.panel(q,src,seed,w,mw,'shared-open-cal'+name,[CAL[i]],CP,specs,'base',collect=True)
            out.append(dict(stage=name,fit_replay=fit['ticks'],diagnostic=cal['ticks'],history=cal['history'],rows=len(cal['rows']),max_margin_error=max(fit['max_realized_margin_error'],cal['max_realized_margin_error']),stats=stats,envelope_counts=envelopes['all'],matched_norm=norm,cal_metrics={k:{m:v[m] for m in ('score','distinct','equal_count_distinct','context_sign_retained','context_sign_available')} for k,v in aggregate(cal).items()}))
        if _checkpoint(q)!=initial or _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('rollback')
        return dict(version='AGN-cell-reach-join-v1',seed=seed,device=device,actual_ticks=sum(x['fit_replay']+x['diagnostic'] for x in out),stages=out,rollback=True,admitted_updates=0)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,required=True);p.add_argument('--neurons',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,'cpu')
 a.output.write_text(json.dumps(r,allow_nan=False,indent=2)+'\n');print(r,flush=True)
