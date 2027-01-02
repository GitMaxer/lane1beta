"""Small same-state replay of v13 with exact per-presentation physical funnel.
No new training, gates, thresholds or native state writes. FIT replay separate.
"""
import argparse,json,tempfile
from pathlib import Path
from contextlib import contextmanager
import numpy as np,torch
import native_acquisition as na
import open_tangent as ot
from native_shared_open import (WideSource,scaled_owner,_checkpoint,_native_sha,mesh_weights,FIT,CAL,NAMES,FP,CP,Memory,acquire_residual_fit,acquire_shared,match_global,PolicyMap)
from exact_reach import add
from native_campaign import aggregate
def different(a,b):return not np.array_equal(a,b)

@contextmanager
def observe(stats):
    oldfork=na.fork;oldpack=ot.open_pack
    current=[];pending={};arms=('base','local','shared','shared_sham','shared_conditioned','shared_open','shared_shuffled_open')
    def pack(g,alpha,branch,ff,contacts,weights,maps,opened):
        y,a,d,r=oldpack(g,alpha,branch,ff,contacts,weights,maps,opened)
        dirs=r.get('directions',{});v=r.get('supported',{});rn=r.get('residual_norm',{})
        for k in ('shared_open','shared_shuffled_open'):
            if k not in maps:continue
            ref='shared'
            f=r['feature'];raw=maps[k].respond(f);nz=bool(np.linalg.norm(raw)>1e-12);used=bool(v.get(k,False));angle=bool(a>0)
            # All-arm proposals in each physical fork; later count only one
            # matching actual arm per presentation so no repeated work counted.
            x=dict(nonzero_map=int(nz),nonzero_projected_residual=int(rn.get(k,0.)>1e-12),support_used=int(used),angle_admitted=int(angle),
                direction_changed=int(angle and different(dirs[k],dirs[ref])),proposed_conductance_changed=int(different(y[k],y[ref])),
                open_count=int(np.sum(opened)))
            current.append((k,x,np.asarray(y[k]).copy(),np.asarray(y[ref]).copy()))
        return y,a,d,r
    def fork(q,src,k,seed,anchor,w,field,arm,specs,collect=False):
        if current:raise RuntimeError('stale pack')
        r=oldfork(q,src,k,seed,anchor,w,field,arm,specs,True)
        if 'shared_open' not in specs:return r
        if arm in pending:raise RuntimeError('unmatched arm')
        branches=r['row']['branches'];records={}
        # Each pack emits exactly two entries in branch order, both candidate
        # policies. Record actual arm's own conductance and verified proposal.
        if len(current)!=len(branches)*2:raise RuntimeError('pack/branch count')
        for j,br in enumerate(branches):
            z=br['zone'];rs=current[2*j:2*j+2];y=np.asarray(br['tree_conductance'],np.float32).reshape(-1)
            rec=r['events'][z]
            for p,x,a,b in rs:
                if arm in (p,'shared') and not np.array_equal(y,a if arm==p else b):raise RuntimeError('actual conductance receipt')
            records[z]=dict(y=y,margin=rec['margin'],open=rec['open'],spikes=rec['spikes'],proposals={p:x for p,x,_,_ in rs})
        current.clear();pending[arm]=(records,r['mesh'])
        # Panel forks all arms in the same order within each presentation.
        if set(pending)==set(specs):
            ref,rm=pending['shared']
            for p in ('shared_open','shared_shuffled_open'):
                obs,om=pending[p];s=stats.setdefault(p,{})
                if set(ref)!=set(obs):raise RuntimeError('route mismatch')
                add(s,dict(presentations=1,mesh_activity_changed=int(different(rm['activity'],om['activity'])),mesh_final_changed=int(different(rm['final'],om['final']))))
                for z in ref:
                    a,b=ref[z],obs[z];x=b['proposals'][p];y=different(a['y'],b['y']);sign=(a['margin']>=0)!=(b['margin']>=0);opened=a['open']&b['open'];sp=(a['spikes']!=0)!=(b['spikes']!=0)
                    add(s,dict(zone_deliveries=1,**x,actual_conductance_changed=int(y),open_sign_cells=int((sign&opened).sum()),open_sign_zone=int(np.any(sign&opened)),spike_cells=int(sp.sum()),spike_zone=int(np.any(sp)),gate_changed_cells=int(np.count_nonzero(a['open']!=b['open']))))
            pending.clear()
        if not collect:r['events']={}
        return r
    na.fork=fork;ot.open_pack=pack
    try:yield
    finally:
        na.fork=oldfork;ot.open_pack=oldpack
    if pending or current:raise RuntimeError('incomplete funnel')

def run(seed,root,columns,neurons,device):
    q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=True)
    if any(any(int((cl.dendrite.mask==i).sum())==0 for i in range(7)) for cl in q.moe_cortex.columns):q.close();raise ValueError('empty branch')
    q.to(device);src=WideSource(q,seed,root);initial=_checkpoint(q);w=_native_sha(q);mw=mesh_weights(q);mem=[Memory.empty(neurons) for _ in range(columns)];base=[m.stable for m in mem];ff=[cl.w_ff.w_slow.detach().cpu().numpy().copy() for cl in q.moe_cortex.columns];out=[]
    try:
        for i,name in enumerate(NAMES):
            fit,pairs,_=na.panel(q,src,seed,w,mw,'shared-open-fit'+name,FIT[i],FP,dict(base=base),'base',collect=True)
            local,_=acquire_residual_fit(pairs,mem,'fit');t,_=acquire_shared(pairs,ff,seed+100*i)
            names=('local','shared','shared_sham');maps,_,norm=match_global(local,*[t[k] for k in names[1:]])
            specs=dict(base=base,**dict(zip(names,maps,strict=True)))
            for key,policy in (('shared_conditioned','conditioned'),('shared_open','open'),('shared_shuffled_open','shuffled_open')):
                specs[key]=[PolicyMap(m,policy,seed+z) for z,m in enumerate(specs['shared'])]
            stats={}
            with ot.scoped_open(),observe(stats):cal,_,_=na.panel(q,src,seed,w,mw,'shared-open-cal'+name,[CAL[i]],CP,specs,'base',collect=True)
            out.append(dict(stage=name,fit_replay=fit['ticks'],diagnostic=cal['ticks'],cal_history=cal['history'],cal_rows=len(cal['rows']),max_margin_error=max(fit['max_realized_margin_error'],cal['max_realized_margin_error']),stats=stats,matched_norm=norm,cal_metrics={k:{m:v[m] for m in ('score','distinct','equal_count_distinct','context_sign_retained','context_sign_available')} for k,v in aggregate(cal).items()}))
        if _checkpoint(q)!=initial or _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('rollback')
        return dict(version='AGN-open-funnel-v1',seed=seed,device=device,actual_ticks=sum(x['fit_replay']+x['diagnostic'] for x in out),stages=out,rollback=True,admitted_updates=0)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,required=True);p.add_argument('--neurons',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,'cpu')
 a.output.write_text(json.dumps(r,allow_nan=False,indent=2)+'\n');print(r,flush=True)
