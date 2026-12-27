"""Direct native source-budget test; invalid matrix should fail before writes."""
import json,math,torch
from ziwago.chemistry.volume import VolumeTransmission
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.volume_source_ledger import no_budget

def main():
 rows=[]
 for scale in (.5,1.,2.):
  for pos in (0,32,63):
   v=VolumeTransmission(64);v.kernel.mul_(scale);x=torch.zeros(64,dtype=torch.float64);x[pos]=1.;z=torch.zeros_like(x)
   before=v.no.clone();old=data_sha256(export_runtime_tree(v))
   row=dict(scale=scale,position=pos,mass=float(v.kernel.double().sum()))
   try:
    out=v.step(x,z)
    row['status']='accepted';row['budget']=no_budget(before,x,out,v.kernel,tau_ms=v.tau_no)
    unit_nominal=v.tau_no*(-math.expm1(-1./v.tau_no))*float((x*(x>.5)).sum())
    row['unit_stencil_nominal']=unit_nominal
    row['raw_source_normalization_bias']=row['budget']['nominal_held_source']-unit_nominal
   except ValueError as e:
    row.update(status='rejected',error=str(e),state_unchanged=data_sha256(export_runtime_tree(v))==old)
   rows.append(row)
 print(json.dumps(rows,sort_keys=True,indent=2))
if __name__=='__main__':main()
