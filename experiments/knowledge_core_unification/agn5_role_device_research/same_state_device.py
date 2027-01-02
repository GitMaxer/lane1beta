"""One actual diagnostic native tick from identical CPU-produced histories,
exact locked sensory cue, then CPU vs migrated CUDA owner. Localize primitive
physical differences before comparator; no cumulative device history.
Each history is a real integrated tick; no counterfactual is counted twice.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from scaled_owner import scaled_owner
from source_panel import ExpandedSource,FIT,HELD
from phase_scan import _actual_tick,_checkpoint,_native_sha,phase_digest
from agn2_native.phys_trace import observe_actual
from blue_contact_native.upstream.native_adapter import array,digest
from mesh_trajectory import mesh_weights
from mesh_replay import MeshTyped
PHASES=(1,22,89)

def locked_source(src,dev):
 orig=src.sensory
 src.sensory=lambda k:orig(k).to(dev)
 return src

def run(seed,root,columns,neurons,stochastic,phases):
 if not torch.cuda.is_available():raise RuntimeError('real CUDA unavailable')
 ticks=0;rows=[]
 for ph in phases:
    q1=scaled_owner(seed,root/'a',columns=columns,neurons=neurons,stochastic=stochastic);q2=scaled_owner(seed,root/'b',columns=columns,neurons=neurons,stochastic=stochastic);s1=ExpandedSource(q1,seed);s2=ExpandedSource(q2,seed);w=_native_sha(q1);m=mesh_weights(q1)
    try:
      traces={};anchors={}
      # Reserve one native owner at a time; the public evaluation ownership
      # contract deliberately forbids interleaving two active owner scopes.
      for label,q,src,devname in [('a',q1,s1,'cpu'),('b',q2,s2,'cuda')]:
        with q.evaluation_context(strict_content=True):
          for i in range(ph):_actual_tick(q,src,FIT[i%8],'stock');ticks+=1
          anchors[label]=phase_digest(q)
          if label=='b':
            if anchors['a']!=anchors['b'] or _native_sha(q)!=w or mesh_weights(q)!=m:raise RuntimeError('CPU histories differed')
            q.to('cuda');src=locked_source(src,'cuda')
            cert=all(c.pyr.v_s.device.type=='cuda' and c.w_ff.w_slow.device.type=='cuda' for c in q.moe_cortex.columns)
            if not cert or _native_sha(q)!=w or mesh_weights(q)!=m:raise RuntimeError('migration physical weights/device')
          ts=[]
          for k in HELD[:4]:
            before=phase_digest(q);a=MeshTyped(q,mode='disabled',seed=seed+2000,contact_budget=32,fraction=.25)
            with q.evaluation_context(strict_content=True):
                with observe_actual(q) as d:r=_actual_tick(q,src,k,'disabled',a,learn=False)
            if phase_digest(q)!=before or _native_sha(q)!=w:raise RuntimeError('same-device fork rollback')
            if not all(c.pyr.v_s.device.type==devname for c in q.moe_cortex.columns):raise RuntimeError('device drift')
            ts.append((d,r,a.mesh));ticks+=1
          traces[label]=ts
          if label=='b':q.to('cpu')
      out=[]
      for k,(d1,x,ma),(d2,y,mb) in zip(HELD[:4],traces['a'],traces['b'],strict=True):
            if x['sensory_sha']!=y['sensory_sha'] or x['active_experts']!=y['active_experts'] or set(d1)!=set(d2):raise RuntimeError('physical cue/route equivalence failed')
            slots=[]
            for key in sorted(d1):
                u,v=d1[key],d2[key];diff={}
                for name in ('raw_branch','g_tree','g_ampa','g_rec','g_nmda','basal','margin','theta','energy','vd','va','branch_voltage'):
                    a,b=u[name],v[name];diff[name]=dict(max_abs=float(np.max(abs(a.astype(float)-b.astype(float)))),bits_changed=int(np.count_nonzero(a!=b)))
                sign=(u['margin']>0)!=(v['margin']>0);em=(u['emitted']!=0)!=(v['emitted']!=0);minmargin=np.minimum(abs(u['margin']),abs(v['margin']))
                slots.append(dict(zone=int(key[1]),diff=diff,sign_disagree=int(sign.sum()),event_disagree=int(em.sum()),max_disagree_margin=float(minmargin[em].max()) if em.any() else 0.,refr_disagree=int(np.count_nonzero(u['refr']!=v['refr'])),down_disagree=int(np.count_nonzero(u['down']!=v['down'])),max_margin_abs=float(np.max(abs(u['margin'].astype(float)-v['margin'].astype(float))))))
            out.append(dict(key=k,cue_sha=x['sensory_sha'],active_experts=x['active_experts'],spike_bits=int(np.count_nonzero(np.asarray(x['spikes'])!=np.asarray(y['spikes']))),spike_counts=[x['spike_count'],y['spike_count']],mesh_l2=float(np.linalg.norm(ma['activity'].astype(float)-mb['activity'].astype(float))),mesh_exact=bool(np.array_equal(ma['activity'],mb['activity'])),slots=slots))
      rows.append(dict(phase=ph,source_sha=s1.table_sha,cue_sha=s1.cue_sha,weight_sha=w,prehistory_exact=True,device_verified=cert,pairs=out));print('same state',seed,ph,[(r['spike_bits'],max(s['max_margin_abs'] for s in r['slots'])) for r in out],flush=True)
    finally:q1.close();q2.close()
 return dict(seed=seed,actual_ticks=ticks,columns=columns,neurons=neurons,device='paired_cpu_cuda',cpu_ticks=sum(2*ph+4 for ph in phases),cuda_ticks=4*len(phases),stochastic=stochastic,torch_version=torch.__version__,cuda_name=torch.cuda.get_device_name(0),phases=rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=4);p.add_argument('--neurons',type=int,default=64);p.add_argument('--stochastic',type=int,default=0);p.add_argument('--quick',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:
    root=Path(t);(root/'a').mkdir();(root/'b').mkdir();r=run(a.seed,root,a.columns,a.neurons,bool(a.stochastic),PHASES[:1] if a.quick else PHASES);a.output.write_text(json.dumps(r,allow_nan=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else (_ for _ in ()).throw(TypeError(type(v).__name__))))
