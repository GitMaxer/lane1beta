"""One actual source-free stock anchor, capture native MeshChemicalSnapshot.zone_state.
No sidecar drive, no learning, exact native rollback. No post-anchor delivery.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,FACETS
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed,scoped
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y433.run import run
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=27651);a=p.parse_args();seed=a.seed
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
  core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
  trees=[c.dendrite for c in core.moe_cortex.columns];codecs=[BranchCodec.fit(t,tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4))) for z,t in enumerate(trees)]
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);q=QualifiedPacket.issue(m,(*HOME,'sense','agent','held-0','patient'))
  snapshot=lambda:data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
  baseline=snapshot();zone=[];step=core._cortical_step
  def capture(*args,**kw):
   o=step(*args,**kw)
   for f in o.zone_event_frames:
    if f.chemistry is None or f.chemistry.tick_id!=f.tick_id:raise RuntimeError('missing current chemistry frame')
    zone.append(dict(tick=f.tick_id,zone_state=packed(f.chemistry.zone_state)))
   return o
  with scoped(core,'_cortical_step',capture):r=run(core,q,m,'stock',codecs)
  if snapshot()!=baseline or len(zone)!=r['physical_ticks'] or [v['tick'] for v in zone]!=[f['tick'] for f in r['frames']]:raise RuntimeError('physical anchor/rollback mismatch')
  for f,z in zip(r['frames'],zone):f['zone_state']=z['zone_state']
  a.out.write_text(json.dumps(dict(seed=seed,baseline=baseline,rollback_exact=True,codecs=[c.__dict__ for c in codecs],runs=[r],scope='fresh actual no-sidecar source-free stock anchor, native zone_state captured; no post-anchor delivery'),allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()
