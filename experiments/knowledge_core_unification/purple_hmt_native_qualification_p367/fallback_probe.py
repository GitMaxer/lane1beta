"""P384: actual same-state source-first localization for HMT3 fallback rule.
Read-only causal comparison on three authorized self-generated native states.
No physical training, no semantic claim from query hashes.
"""
import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from .birth import OLD,OLD_HELD,ASSETS
from .staged_pa import CHECKPOINTS,file_sha
from .hmt3_requal import RUNTIMES_QUAL
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
FACTORS=(('cold','warm','dry','wet'),('falling','rising','low','high'),('dark','light','red','tan'))
TEMPLATES=('The material is {} and {}. Give its assigned label.','A sample has {} and {}. State its label.','Which label applies to {} and {}?','Given {} and {}, report the classification.')
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--mode',choices=('hmt3','hmt3-fallback'),required=True);p.add_argument('--seed',type=int,choices=CHECKPOINTS,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);q=p.parse_args();runtime=runtime_package_sha256(q.root);assert runtime==RUNTIMES_QUAL[q.mode] and Path(ziwago.__file__).resolve().parents[1]==q.root.resolve();assert file_sha(q.checkpoint)==CHECKPOINTS[q.seed]
 for f,h in ASSETS.items():assert file_sha(q.assets/'data/gpt2'/f)==h
 seed=q.seed;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(1);core=Flat(q.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  obj=torch.load(q.checkpoint,map_location='cpu',weights_only=False);core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);dg=lambda:data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}));assert dg()==obj['pin'];del obj
  initial=core.export_runtime_state();pin=dg();tr=torch.random.get_rng_state();nr=np.random.get_state();rr=random.getstate();clock=int(core.chemistry.tick);W=data_sha256(core.spiking_language_loop.w_projector)
  cases=[(str(g),i,j,k,t.format(x,y))for g,(x0,x1,y0,y1) in enumerate(FACTORS)for i,x in enumerate((x0,x1))for j,y in enumerate((y0,y1))for k,t in enumerate(TEMPLATES)]+[('old',i,0,0,p)for i,(p,t) in enumerate(OLD+OLD_HELD)]
  out=[]
  for group,i,j,k,text in cases:
   assert dg()==pin;ids=core.encode_text(text);raw=core.compute_stimulus_vec64(ids);cids=core.clause_content_ids(ids);poles=core.compute_clause_attractor_poles(text);assert int(core.chemistry.tick)==clock and data_sha256(core.spiking_language_loop.w_projector)==W
   out.append(dict(group=group,i=i,j=j,template=k,source=sha256(text.encode()).hexdigest(),raw=data_sha256(raw),poles=[data_sha256(x)for x in poles],content_ids=cids,selected=list(core.last_selected_ca3_pole_indices)))
   core.load_runtime_state(initial,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert dg()==pin
  q.out.write_text(json.dumps(dict(seed=seed,mode=q.mode,runtime=runtime,pin=pin,physical_ticks=0,rows=out),sort_keys=True,indent=2)+'\n')
 finally:core.close()
if __name__=='__main__':main()
