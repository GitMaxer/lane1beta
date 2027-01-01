"""Native event-time slot scheduling from neutral stock anchor; no extra ticks.
Compare early vs event-aligned layout and each same-slot control.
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
from ..y436.minimax_schedule import plan,schedule,PacketPin
from ..y438.dose import quantize
from ..y440.exact import torch_adjust
from .event import opportunities,recover
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.trainer_handoff import data_sha256
SEEDS=(27691,27693,27697);MODES=('stock','event_temporal','event_sham','early_temporal','early_sham')
def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();seed=a.seed;assert seed in SEEDS
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
  trees=[c.dendrite for c in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)]
  try:codecs=tuple(BranchCodec.fit(t,p) for t,p in zip(trees,pos))
  except ValueError as ex:a.out.write_text(json.dumps(dict(seed=seed,preflight_refused=str(ex),physical_ticks=0,planned=4)));return
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);q0=QualifiedPacket.issue(m,(*HOME,'sense','agent','held-0','patient'));base=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}));anchor=run(core,q0,m,'stock',codecs);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==base
  event=opportunities(anchor['frames']);early=np.zeros_like(event);early[:3]=True
  try:maps={name:plan(codecs,op,support_version='Y451-fixed-factual-facets',method='facet',min_active_facets=4) for name,op in [('event',event),('early',early)]}
  except ValueError as ex:a.out.write_text(json.dumps(dict(seed=seed,preflight_refused=str(ex),physical_ticks=anchor['physical_ticks'],planned=4,anchor=anchor)));return
  out=[]
  for i in range(4):
   q=QualifiedPacket.issue(m,(*HOME,'sense','agent',f'held-{i}','patient'));pin=PacketPin.capture(q,m)
   for mode in MODES:
    name='event' if mode=='stock' else mode.split('_')[0];mp=maps[name];opp=event if name=='event' else early
    raw,scale=schedule(mp,q,m,pin=pin,dose=.9,actual_opportunities=opp,mode='sham' if mode.endswith('sham') else 'temporal');ds=[quantize(v.astype('f4'))[0] for v in raw]
    if mode=='stock':ds=[d*0 for d in ds]
    fn=lambda cc,field,mode:(ds,scale);r=run(core,q,m,mode,codecs,schedule_fn=fn,adjust_fn=torch_adjust)
    full,seen,qualified,slots=recover(mp,trees,r['rows'],r['frames'],scale,require_events=False);gated,observed,_,_=recover(mp,trees,r['rows'],r['frames'],scale,require_events=True);f=q.packet.h().reshape(2,128)
    r['event_receipt']=dict(map_sha=mp.map_sha,qualified_slots=qualified,total_slots=slots,observed_support=int(np.count_nonzero(observed&(f>0))),required_support=int(np.count_nonzero(f>0)),full_max_error=float(np.max(abs(full-f))),event_max_error=float(np.max(abs(gated-f))),event_complete=bool(np.all(observed[f>0])),map_assignments=mp.assignments,event_mask=opportunities(r['frames']).tolist())
    out.append(r);print(seed,i,mode,r['physical_ticks'],qualified,slots,r['event_receipt']['event_complete'],flush=True)
  a.out.write_text(json.dumps(dict(seed=seed,anchor=anchor,baseline=base,codecs=[c.__dict__ for c in codecs],maps={k:dict(map_sha=v.map_sha,assignments=v.assignments,opportunities=v.opportunities) for k,v in maps.items()},runs=out,scope='source-free observed opportunity anchor; actual event-qualified field receipt, no learned g'),allow_nan=False))
 finally:core.close()
if __name__=='__main__':main()
