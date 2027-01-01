"""Live exact per-slot post-CA3 branch study, fixed source-free sham."""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,FACETS
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y427.authority import QualifiedPacket
from ..y431.branch_codec import BranchCodec
from ..y433.run import run,schedule
from ..y438.dose import quantize,slot_sham
from .exact import torch_adjust
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

SEEDS=(27651,27653,27657);MODES=('stock','quantized','slot_sham')
def qs(codecs,fields,mode):
    d,scale=schedule(codecs,fields,'stock' if mode=='stock' else 'temporal');q=[]
    for c,a in zip(codecs,d):
        x,_=quantize(a);q.append(slot_sham(x,c.electrodes) if mode=='slot_sham' else x)
    return q,scale

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();seed=a.seed;assert seed in SEEDS
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
  trees=[c.dendrite for c in core.moe_cortex.columns];codecs=[BranchCodec.fit(t,tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4))) for z,t in enumerate(trees)]
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);out=[]
  for name in ('held-0','held-1','held-2','held-3'):
   packet=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'))
   for mode in MODES:
    r=run(core,packet,m,mode,codecs,schedule_fn=qs,adjust_fn=torch_adjust);out.append(r);print(seed,name,mode,r['physical_ticks'],r['configured_mass'],flush=True)
  a.out.write_text(json.dumps(dict(seed=seed,codecs=[c.__dict__ for c in codecs],runs=out,rollback_exact=True,scope='native frozen query prep; dyadic configured per-slot and actual realized dose-checked'),allow_nan=False))
 finally:core.close()
if __name__=='__main__':main()
