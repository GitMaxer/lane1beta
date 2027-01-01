"""CPU arithmetic benchmark using actual pre-tree receipts, not physical speed.
All proposals synthetic bounded conductance perturbations; only source capture
has actual native ticks. Direct repeated predictor vs factorized batch.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
from time import perf_counter_ns,process_time_ns
import numpy as np
import torch
from source_panel import ExpandedSource,FIT
from scaled_owner import scaled_owner
from observe_pre import observe_pre
from phase_scan import _actual_tick,_checkpoint
from physical_prediction import predict
from factorized_prediction import Kernel

@torch.no_grad()
def bench(seed,columns,neurons,root,repeats=32):
    q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=False);src=ExpandedSource(q,seed);before=_checkpoint(q);states=[];rng=np.random.default_rng(seed)
    try:
      with q.evaluation_context(strict_content=True):
        for i in range(6):
          with observe_pre(q) as (d,p):_actual_tick(q,src,FIT[i],'stock')
          for key,pre in p.items():states.append((pre,torch.tensor(d[key]['g_tree'])))
      if _checkpoint(q)!=before:raise RuntimeError('capture rollback')
      rows=[]
      for n in (1,3,5,11,16):
        td=[];tf=[];tr=[];cd=[];cf=[];cr=[];exact=0;cells=0
        for pre,g in states:
            vals=torch.tensor(np.clip(g.numpy()+rng.normal(0,.1,size=(n,neurons)),0,8),dtype=torch.float32)
            ref=torch.cat([predict(pre,x[None,:])[0] for x in vals],0);bat=Kernel(pre).evaluate(vals)[0];
            if not torch.equal(ref,bat):raise RuntimeError('batch changed native FP32')
            exact+=vals.shape[0];cells+=vals.numel();k=Kernel(pre)
            for i in range(repeats):
                order=rng.permutation(3)
                for j in order:
                    t=perf_counter_ns();ct=process_time_ns()
                    if j==0:torch.cat([predict(pre,x[None,:])[0] for x in vals],0);td.append(perf_counter_ns()-t);cd.append(process_time_ns()-ct)
                    elif j==1:Kernel(pre).evaluate(vals)[0];tf.append(perf_counter_ns()-t);cf.append(process_time_ns()-ct)
                    else:k.evaluate(vals)[0];tr.append(perf_counter_ns()-t);cr.append(process_time_ns()-ct)
        rows.append(dict(K=n,exact_proposals=exact,exact_cells=cells,median_direct_ns=float(np.median(td)),median_factorized_ns=float(np.median(tf)),median_reused_kernel_ns=float(np.median(tr)),factor=float(np.median(td)/np.median(tf)),reused_factor=float(np.median(td)/np.median(tr)),median_direct_cpu_ns=float(np.median(cd)),median_factorized_cpu_ns=float(np.median(cf)),median_reused_cpu_ns=float(np.median(cr)),cpu_factor=float(np.median(cd)/np.median(cf)),cpu_reused_factor=float(np.median(cd)/np.median(cr))))
      return dict(seed=seed,columns=columns,neurons=neurons,actual_ticks=6,native_states=len(states),repeats=repeats,results=rows)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,required=True);p.add_argument('--neurons',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=bench(a.seed,a.columns,a.neurons,Path(t));a.output.write_text(json.dumps(r,allow_nan=False,indent=2))
