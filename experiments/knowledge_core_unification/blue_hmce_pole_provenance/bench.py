"""Controlled actual method measurements: not a native owner or trained model."""
import argparse,json,hashlib,inspect
from pathlib import Path
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from test_provenance import Bank,Core
from provenance import Witness

def main():
 p=argparse.ArgumentParser();p.add_argument('out');a=p.parse_args();torch.set_num_threads(1)
 rows=[]
 for seed in (3541,3547,3557,3571,3581):
  g=torch.Generator().manual_seed(seed)
  for eps in (0.,1e-7,1e-6,1e-5,1e-4,1e-3,.01,.05):
   for trial in range(8):
    ro=Bank();core=Core(ro);base=torch.nn.functional.normalize(torch.randn(64,generator=g),dim=0);u=torch.randn(64,generator=g);u=torch.nn.functional.normalize(u-(u@base)*base,dim=0);other=torch.nn.functional.normalize(base+eps*u,dim=0)
    ro.w_ca3_attractors=torch.stack((base,other));ro.w_ca3_salience=torch.ones(2);w=Witness(ro);v,info=w.cleanup(lambda q,sdr:ReadoutMath.clean_up_stimulus_in_ca3_attractor(ro,q,sdr),base,ro.w_ca3_sdr[1]);picked=ro.last_top_pole_idx;core.record([v],[info[0][0]]);old=core.last_selected_ca3_pole_indices[0];resolved,res=ReadoutMath.resolve_episode_pole(ro,v);w.telemetry(core,[v],[info[0][0]],core.record);new=core.last_selected_ca3_pole_indices[0];clone=v.clone();w.telemetry(core,[clone],[info[0][0]],core.record);cl=core.last_selected_ca3_pole_indices[0];w.close()
    assert picked==1 and new==picked and cl==old
    rows.append(dict(seed=seed,epsilon=eps,trial=trial,cosine=float(base@other),native_cleanup=picked,native_telemetry=old,provenance_telemetry=new,clone_fallback=cl,native_apical_resolver=resolved,resonance=res,sha=hashlib.sha256(v.numpy().tobytes()).hexdigest()))
 result={'source_sha':{c.__name__:hashlib.sha256(Path(inspect.getsourcefile(c)).read_bytes()).hexdigest() for c in (Flat,ReadoutMath)},'rows':rows,'summary':{str(e):{'n':sum(r['epsilon']==e for r in rows),'native_telemetry_mismatch':sum(r['epsilon']==e and r['native_telemetry']!=r['native_cleanup'] for r in rows),'native_apical_mismatch':sum(r['epsilon']==e and r['native_apical_resolver']!=r['native_cleanup'] for r in rows),'witness_mismatch':sum(r['epsilon']==e and r['provenance_telemetry']!=r['native_cleanup'] for r in rows)}for e in sorted(set(r['epsilon']for r in rows))}}
 Path(a.out).write_text(json.dumps(result,indent=2)+'\n');print(result['summary'])
if __name__=='__main__':main()
