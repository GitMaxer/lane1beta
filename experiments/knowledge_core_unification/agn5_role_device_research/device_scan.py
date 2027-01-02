"""Matched physical-device run on same Colab software image; no GPU claims
unless the native cortical tensor actually resides on CUDA throughout.
Uses AGN4 fixed and matched-angle arms, same seed/source/clock per device.
"""
import argparse,json,tempfile,time
from pathlib import Path
import torch
import scaled_scan,expanded_scan
from scaled_owner import scaled_owner as owner

def run(seed,columns,neurons,stochastic,device,root,quick=False,short=False):
    seen={'verified_ticks':0}
    def device_check(q):
        ds={str(c.pyr.v_s.device) for c in q.moe_cortex.columns};ws={str(c.w_ff.w_slow.device) for c in q.moe_cortex.columns}
        if any(not x.startswith(device) for x in ds|ws):raise RuntimeError('native device changed')
    original=scaled_scan._actual_tick
    def tick(q,*a,**kw):
        device_check(q);r=original(q,*a,**kw);device_check(q);seen['verified_ticks']+=1;return r
    def factory(*args,**kw):
        q=owner(*args,**kw);q.to(device)
        seen['initial_device']=str(q.moe_cortex.columns[0].pyr.v_s.device)
        seen['weight_device']=str(q.moe_cortex.columns[0].w_ff.w_slow.device)
        if not seen['initial_device'].startswith(device):raise RuntimeError('native device admission')
        return q
    old=scaled_scan.scaled_owner;oldph=scaled_scan.PHASES;oldtick=expanded_scan._actual_tick;scaled_scan.scaled_owner=factory;scaled_scan.PHASES=(1,34) if short else (1,34,144);scaled_scan._actual_tick=tick;expanded_scan._actual_tick=tick
    t=time.perf_counter()
    try:
        r=scaled_scan.run(seed,root,columns,neurons,stochastic,quick)
        if device=='cuda':torch.cuda.synchronize()
        if seen['verified_ticks']!=r['actual_ticks']:raise RuntimeError('device receipt count')
        r.update(device=device,device_receipt=seen,torch_version=torch.__version__,cuda_name=torch.cuda.get_device_name(0) if device=='cuda' else None,wall_seconds=time.perf_counter()-t)
        return r
    finally:scaled_scan.scaled_owner=old;scaled_scan.PHASES=oldph;scaled_scan._actual_tick=original;expanded_scan._actual_tick=oldtick
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=2);p.add_argument('--neurons',type=int,default=32);p.add_argument('--stochastic',type=int,default=0);p.add_argument('--device',choices=('cpu','cuda'),required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--quick',action='store_true');p.add_argument('--short',action='store_true');a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,a.columns,a.neurons,bool(a.stochastic),a.device,Path(t),a.quick,a.short);a.output.write_text(json.dumps(r,allow_nan=False,indent=2))
