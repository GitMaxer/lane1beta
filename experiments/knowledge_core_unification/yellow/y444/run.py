"""Physical signed x-afferent pilot, includes prior positive-only refusal owner.
Same prompt, same qualified HKB field, exact rollback and full observed slots.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,FACETS
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y427.authority import QualifiedPacket
from ..y431.branch_codec import BranchCodec
from ..y433.run import run
from .signed import SignedBranchCodec,global_schedule,adjust
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

SEEDS=(27651,27661,27663,27667);MODES=('stock','temporal','slot_sham')
def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();seed=a.seed;assert seed in SEEDS
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
  trees=[c.dendrite for c in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)]
  positive=[]
  for z,t in enumerate(trees):
   try:BranchCodec.fit(t,pos[z]);positive.append('admitted')
   except ValueError as e:positive.append(str(e))
  codecs=[SignedBranchCodec.fit(t,p) for t,p in zip(trees,pos)]
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);out=[]
  for name in ('held-0','held-1','held-2','held-3'):
   packet=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'))
   for mode in MODES:
    r=run(core,packet,m,mode,codecs,schedule_fn=global_schedule,adjust_fn=adjust);out.append(r);print(seed,name,mode,r['physical_ticks'],r['configured_l1'],flush=True)
  a.out.write_text(json.dumps(dict(seed=seed,positive_preflight=positive,codecs=[c.__dict__ for c in codecs],runs=out,rollback_exact=True,scope='signed algebraic native x-afferent branch pilot; no biological polarity claim'),allow_nan=False))
 finally:core.close()
if __name__=='__main__':main()
