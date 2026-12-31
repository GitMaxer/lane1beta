"""Independent direct native Mesh/SLL parity (no held-field factorized candidate).
The upstream historical Wave42 suite is not imported as a qualified namespace;
fixture/settle helpers from its original research source are reused without
calling any guarded factorized arm. Every replay uses native integrate.
"""
import argparse,json,sys
from pathlib import Path
from dataclasses import fields
from copy import deepcopy
from types import SimpleNamespace
from .birth import RUNTIMES
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256

def main():
 import torch,ziwago
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--mode',choices=RUNTIMES,required=True);p.add_argument('--research',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 assert runtime_package_sha256(a.root)==RUNTIMES[a.mode] and Path(ziwago.__file__).resolve().parents[1]==a.root.resolve()
 # import exact original Wave42 fixture; factorized arm is never executed.
 sys.path.append(str(a.research))
 from tools.probes.zano_research.audit_factorized_settlement import fixture,settle,decoder_fields

 torch.set_num_threads(1);out=[]
 for seed,width in ((17,8),(29,32),(53,128),(12439,32),(12443,128)):
  owner,inputs,mask=fixture(seed,width);before=data_sha256(vars(owner));state=deepcopy(owner);frames=[];calls=0
  with torch.no_grad():
   for held in inputs:
    for t in range(held.epoch.start,held.epoch.end):
     frame=state.integrate(held.spikes,held.zone_weights,held.snapshot(t),t,capture_eligibility=t in mask);calls+=1
     frames.append(frame)
  assert calls==128 and len(frames)==128 and data_sha256(vars(owner))==before
  r=SimpleNamespace(owner=state,frames=frames,native_calls=calls)
  # Hash actual native frames (all recorded fields, retained tensor bytes).
  frame_sha=data_sha256([{f.name:getattr(x,f.name) for f in fields(x)} for x in r.frames])
  loop,scores,result,credit,receipt,l1,eventless=settle(r,inputs,seed,mask)
  out.append(dict(seed=seed,width=width,native_ticks=r.native_calls,frame_sha=frame_sha,owner=data_sha256(vars(r.owner)),decoder=data_sha256(loop.export_state_dict()),scores=data_sha256(scores),credit=data_sha256(credit),eventless=eventless,l1=l1,updated=bool(result['updated'])))
 a.out.write_text(json.dumps(dict(mode=a.mode,runtime=RUNTIMES[a.mode],rows=out),sort_keys=True,indent=2)+'\n')
if __name__=='__main__':main()
