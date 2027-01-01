"""Preregister joint exact slot plans from actual stock anchor FP32 input only."""
from fractions import Fraction
import numpy as np
from hashlib import sha256
def packed(a):
 a=np.ascontiguousarray(a);raw=a.tobytes();return dict(shape=list(a.shape),dtype=a.dtype.str,data=raw.hex(),sha=sha256(raw).hexdigest())
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y440.exact import allocate as old_allocate
from experiments.knowledge_core_unification.yellow.y475.joint_dose import joint_slot,verify_base,digest,mass,rational
from experiments.knowledge_core_unification.yellow.y467.adapter import plans
MODES=('carrier_lexical','event','neutral','sham')

def prepare_joint(mapping,q,m,anchor):
 p=plans(mapping,q,m);valid,sham=p['event'],p['sham'];slots=[];out={k:[np.zeros_like(v) for v in valid[0]] for k in MODES};feasible=True
 if len(anchor['rows'])!=2 or any(len(z)!=mapping.ticks for z in anchor['rows']):raise ValueError('actual stock anchor rows required')
 for z in range(2):
  zr=[]
  for t in range(mapping.ticks):
   x=unpack(anchor['rows'][z][t]['raw_input']);v=valid[0][z][t];s=sham[0][z][t]
   if not np.any(v) and not np.any(s):zr.append(None);continue
   requested=(v,s);base=(x,x);cand,meta=joint_slot(base,requested)
   old=[old_allocate(x,q0)[1]['status'] for q0 in (v,s)];info=dict(meta=meta,old_fixed_total_16ulp_all=all(v0=='exact' for v0 in old),old_status=old,requested=[packed(a) for a in requested],stock_base_sha=digest(x))
   if cand is None:feasible=False;info['outputs']=None
   else:
    oldjoint=[]
    for i,(d,q0) in enumerate(zip(cand,requested)):
     verify_base(x,d,meta,i)
     for k in (MODES[:3] if i==0 else MODES[3:]):out[k][z][t]=d
     ulp=np.abs(d.view(np.uint32).astype(np.int64)-q0.view(np.uint32).astype(np.int64));oldjoint.append(bool(mass(d)==mass(q0) and ulp.max(initial=0)<=16))
    info.update(outputs=[packed(a) for a in cand],joint_output_satisfies_old=oldjoint)
   zr.append(info)
  slots.append(zr)
 return dict(feasible=feasible,slots=slots,outputs=out,scales={k:valid[1] if k!='sham' else sham[1] for k in MODES})


def serial(plan):return dict(feasible=plan['feasible'],slots=plan['slots'],scales=plan['scales'])
