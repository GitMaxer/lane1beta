"""One actual owner, source-qualified HKB Field, 5 arms; no score claims."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hkb.contract import encode
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
if __package__:
    from .authority import QualifiedPacket
else:
    from authority import QualifiedPacket
if __package__:
    from .native_adapter import ARMS,run
else:
    from native_adapter import ARMS,run

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=27501);a=p.parse_args()
 torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
  core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
  w=world(a.seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=a.seed)
  s=sorted(w.states)[0];key=(*HOME,'sense','agent',s,'patient')
  packet=QualifiedPacket.issue(m,key);rows=[]
  for arm in ARMS:
   r=run(core,'Report the recorded observation of '+s+'.',packet,m,[1.,1.],.4,arm);rows.append(r)
   print(arm,'ticks',r['physical_ticks'],'calls',len(r['cleanup']),'post', [v['delivered_configured_ampa'] for v in r['rows']], flush=True)
  a.out.write_text(json.dumps(dict(seed=a.seed,source=s,source_key=list(key),scope='fresh untrained owner; native query prep only; no full-vocabulary/EOS or learning claims',result=rows),indent=2,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()
