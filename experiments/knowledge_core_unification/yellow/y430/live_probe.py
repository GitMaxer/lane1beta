"""Disposable CPU live evidence capture. No native learning, no report score."""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
if __package__:
    from .evidence_join import Cohort,LiveJoin
else:
    from evidence_join import Cohort,LiveJoin

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=27591);a=p.parse_args()
 torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
  core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
  w=world(a.seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=a.seed)
  qs=[QualifiedPacket.issue(m,(*HOME,'sense','agent',s,'patient')) for s in sorted(w.states)]
  cohort=Cohort(m,qs[:4],qs[4:8],qs[8:]);join=LiveJoin(cohort,core,study='y430-live',owner=f'flat-{a.seed}')
  results=[]
  for q in qs:
   prompt='Report the recorded observation of '+q.address[5]+'.'
   x=join.capture(q,prompt=prompt,g=(1.,1.),budget=.4,arm='post',route_mode='adaptive');y=join.capture(q,prompt=prompt,g=(1.,1.),budget=.4,arm='sham',route_mode='sham')
   z=join.compare(q,x,y)
   results.append(dict(source=q.address[5],partition=x.partition,valid=z.valid,reason=z.reason,learned_credit=z.learned_credit,ticks=len(x.rows)+len(y.rows),source_pin=x.source_pin,h_sha=x.h_sha,baseline_sha=x.baseline_sha,rng_sha=x.rng_sha,raw_sha=[x.raw_sha,y.raw_sha],chemistry=[x.zone_atp,x.zone_ado],mesh_events=[sum(r.mesh_events for r in x.rows),sum(r.mesh_events for r in y.rows)],spikes=[sum(sum(r.zone_spikes) for r in x.rows),sum(sum(r.zone_spikes) for r in y.rows)],dose=[[str(sum((v for _,v in r.doses))) for r in e.rows] for e in (x,y)]))
  a.out.write_text(json.dumps(dict(seed=a.seed,scope='one fresh frozen native owner; 12 source-qualified preparation pairs; no learning or speech score',results=results),indent=2,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()
