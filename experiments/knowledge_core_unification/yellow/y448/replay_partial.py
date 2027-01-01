"""Deterministic replay of failed 27687/held-9 sham, per-host-tick capture.
No claim original missing partial ticks were observed; separately count replay.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,FACETS
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y425.zone_activation import Topology
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y428.routed_resonance import JoinPin,PhysicalMap
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y432.adaptive_cover import Observation as CAL
from experiments.knowledge_core_unification.yellow.y442.physio_cover import choose_pair,unpack
from experiments.knowledge_core_unification.yellow.y446.weighted import schedule
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
if __package__:
 from .run import warm_up,current_observation,capture
else:
 from run import warm_up,current_observation,capture

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();orig=json.loads(a.original.read_text());seed=orig['seed'];source_index=9
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
  trees=[c.dendrite for c in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)];codecs=[BranchCodec.fit(t,p) for t,p in zip(trees,pos)]
  warm=warm_up(core);baseline=warm['warmed_sha'];rng=warm['warmed_rng'];obs,pool=current_observation(core,warm['queries'][-1]['frames'][-1],seed,baseline)
  if (baseline,rng,json.loads(json.dumps(pool)))!=(orig['baseline'],orig['baseline_rng'],orig['current_pool']):
   a.out.write_text(json.dumps(dict(seed=seed,status='warm_replay_checkpoint_mismatch',baseline=baseline,baseline_rng=rng,warmup=warm,pool=pool,original_baseline=orig['baseline'],original_rng=orig['baseline_rng']),allow_nan=False));return
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);cal=tuple(CAL(QualifiedPacket.issue(m,(*HOME,'sense','agent',f'held-{i}','patient')),m,f'fit-{i}') for i in range(8));mp=PhysicalMap.contiguous();top=Topology('fixed-8-unit-cost',(1,)*8,())
  q0=QualifiedPacket.issue(m,(*HOME,'sense','agent','held-8','patient'));anchor=capture(core,q0,m,'stock',codecs,baseline,rng);ar=anchor['receipt'];h=unpack(ar['cleanup'][0]['q']);h.flags.writeable=False
  q=QualifiedPacket.issue(m,(*HOME,'sense','agent',f'held-{source_index}','patient'));join=JoinPin.capture(h,q,m,mp,top);g=choose_pair(h,q,m,join,mp,top,cal,obs,expected_owner=str(seed),expected_seed=seed,expected_baseline=baseline,expected_tick=obs.tick,budget=8)
  pp=next(p for p in orig['pairs'] if p['source_index']==source_index)
  if list(g.adaptive.gains)!=pp['g_adaptive'] or list(g.frozen.gains)!=pp['g_frozen']:raise RuntimeError('replay g mismatch')
  ds,sc,units=schedule(codecs,q.packet.h().reshape(2,128),g.adaptive.gains,sham=True);fn=lambda c,field,mode:(ds,1.)
  r=capture(core,q,m,'sham',codecs,baseline,rng,schedule_fn=fn)
  a.out.write_text(json.dumps(dict(seed=seed,source_index=source_index,scope='separate deterministic replay of original partial refusal, not replacement',baseline=baseline,baseline_rng=rng,warmup_ticks=32,anchor_ticks=8,warmup=warm,anchor=ar,pool=pool,result=r),allow_nan=False))
 finally:core.close()
if __name__=='__main__':main()
