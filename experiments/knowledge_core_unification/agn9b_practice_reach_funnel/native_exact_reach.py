"""Native exact comparator envelope on predeclared FIT-only states.
All counterfactual margins are diagnostics (no simulated spikes, no writes).
The actual sampled native base event is the only observed spike.
"""
import argparse,json,tempfile
from pathlib import Path
from contextlib import contextmanager
import numpy as np,torch
import receiver_adapter as ra
from receptor import orthogonal_chart,MAX_RESIDUAL
from exact_reach import envelope,counts,add
from pair_local import observed
from wide_source import WideSource
from scaled_owner import scaled_owner
from phase_scan import _checkpoint,_native_sha
from mesh_trajectory import mesh_weights
from native_acquisition import panel
from native_consolidation import FIT,FP,NAMES
from consolidation import Memory

def vec(x):return x.detach().cpu().numpy().reshape(-1)
@contextmanager
def diagnostic(stats):
    old=ra.ReceiverAdapter.events
    def events(self,row,diag):
        records=old(self,row,diag)
        for br in row['branches']:
            z=br['zone'];rec=records[z];pre=self.pre[z];col=self.owner.moe_cortex.columns[z];g=np.asarray(br['tree_before_tangent'],float).reshape(-1)
            t=torch.as_tensor(g.reshape(1,-1),dtype=torch.float32,device=col.pyr.noise.device)
            weights,_,_,_=ra.distribution(pre,t)
            branch=np.asarray(br['presented_raw_projection'],float)-np.asarray(br['base_raw_projection'],float)
            u,rho,d,Q=orthogonal_chart(g,ra.array(col.dendrite.alpha).astype(float),branch,ra.array(col.w_ff.w_slow).astype(float),np.asarray(br['delivered'],float),weights)
            # If no admitted angle, no residual is actually delivered.
            lo,hi=envelope(g,u,rho,d,Q,rec['angle'],MAX_RESIDUAL)
            def pred(y):return vec(ra.predict(pre.base,torch.as_tensor(y.reshape(t.shape),dtype=t.dtype,device=t.device))[0])
            actual=np.asarray(br['tree_conductance'],float).reshape(-1);det=pred(actual);m=rec['margin'];offset=m-det
            # Under positive conductances and all basal driving potentials
            # <= Ee, the passive scalar basal ODE is monotonic in g_tree;
            # tau switching at Din==old_d is continuous, clamp monotone.
            s=pre.base.state;c=pre.base.cfg;mods=pre.base.mods
            nonneg=all(float(x)>=0 for x in (c['g_l'],c['g_d'],mods.get('p_rel',1.),mods.get('scco_basal_gain',1.),mods.get('a1_gain',1.)))
            cert=(vec(s['v_d'])<=c['e_exc'])&(vec(s['v_s'])<=c['e_exc'])&(c['e_l']<=c['e_exc'])&nonneg
            l=pred(lo)+offset;h=pred(hi)+offset
            if np.any((l>h+2e-4)&cert) or np.any(((m<l-2e-4)|(m>h+2e-4))&cert):raise RuntimeError('envelope violated')
            e=counts(m,l,h,rec['open'],cert,rec['spikes'])
            valid=np.asarray(rec['open'],bool)&cert&((m>=0)==(np.asarray(rec['spikes'])!=0));possible=valid&(l<=2e-4)&(h>=-2e-4)&(rec['angle']>0)
            if rec['angle']==0:e.update(possible=0,rise=0,fall=0,both=0)
            rec['reach_possible']=possible;rec['reach_valid']=valid
            add(stats['all'],e);add(stats['phase'].setdefault(str(stats['phase_now']),{}),e);stats['endpoint_calls']+=1
        return records
    ra.ReceiverAdapter.events=events
    try:yield
    finally:ra.ReceiverAdapter.events=old

def run(seed,root,columns,neurons,device):
    q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=True)
    if any(any(int((cl.dendrite.mask==i).sum())==0 for i in range(7)) for cl in q.moe_cortex.columns):q.close();raise ValueError('empty branch')
    q.to(device);src=WideSource(q,seed,root);initial=_checkpoint(q);w=_native_sha(q);mw=mesh_weights(q);base=[Memory.empty(neurons).stable for _ in range(columns)]
    results=[];stats=dict(all={},phase={},phase_now='all',endpoint_calls=0)
    try:
        # Keep panels identical to previous FIT (same scopes/clock) and use
        # actual integrated events. Counters stratify stage, not phase.
        for i,name in enumerate(NAMES):
            stats['phase_now']=name
            with diagnostic(stats):p,pairs,_=panel(q,src,seed,w,mw,'shared-state-fit'+name,FIT[i],FP,dict(base=base),'base',collect=True)
            sister=dict(missing=0,certified=0,possible=0)
            for j in range(0,len(pairs),2):
                a,b=pairs[j:j+2]
                for x,y in ((a,b),(b,a)):
                    for z in set(x['zones'])&set(y['zones']):
                        t,_,_=observed(*y['zones'][z])
                        for r,sign in zip(x['zones'][z],(1,-1),strict=True):
                            sp=np.asarray(r['spikes'])!=0
                            miss=((t*sign>0)&~sp)|((t*sign<0)&sp)
                            sister['missing']+=int(miss.sum());sister['certified']+=int((miss&r['reach_valid']).sum());sister['possible']+=int((miss&r['reach_possible']).sum())
            results.append(dict(sister=sister,stage=name,ticks=p['ticks'],history=p['history'],rows=len(p['rows']),predictor_slots=p['predictor_slots'],max_margin_error=p['max_realized_margin_error']))
        if _checkpoint(q)!=initial or _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('rollback')
        return dict(version='AGN-exact-reach-v1',seed=seed,device=device,actual_ticks=sum(p['ticks'] for p in results),panels=results,stats=stats,rollback=True,admitted_updates=0)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,required=True);p.add_argument('--neurons',type=int,required=True);p.add_argument('--device',choices=('cpu','cuda'),default='cpu');p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('actual CUDA missing')
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device)
 a.output.write_text(json.dumps(r,allow_nan=False,indent=2)+'\n');print(r,flush=True)
