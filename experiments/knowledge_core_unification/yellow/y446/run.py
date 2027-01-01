"""Prospective anchor-conditioned fixed-chemistry g versus frozen/sham.
No learned g, source-free first physical tick and exact frozen rollback.
Analog delivery experiment only: event-qualified Y442 remains unavailable.
"""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,FACETS
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y425.zone_activation import Topology
from ..y427.authority import QualifiedPacket
from ..y427.native_adapter import packed,scoped
from ..y428.routed_resonance import JoinPin,PhysicalMap
from ..y431.branch_codec import BranchCodec
from ..y432.adaptive_cover import Observation as CAL
from ..y433.run import run
from ..y442.physio_cover import frame_observation,choose_pair,unpack
from ..y440.exact import torch_adjust
from .weighted import schedule
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.trainer_handoff import data_sha256
SEEDS=(27671,27673,27677);MODES=('adaptive','chemical_frozen','sham')
def capture(core,q,m,mode,codecs,**kwargs):
 zones=[];step=core._cortical_step
 def wrapper(*a,**kw):
  o=step(*a,**kw)
  for f in o.zone_event_frames:
   assert f.chemistry is not None and f.chemistry.tick_id==f.tick_id
   zones.append(dict(tick=f.tick_id,zone_state=packed(f.chemistry.zone_state)))
  return o
 with scoped(core,'_cortical_step',wrapper):r=run(core,q,m,mode,codecs,**kwargs)
 assert len(zones)==r['physical_ticks'] and [z['tick'] for z in zones]==[f['tick'] for f in r['frames']]
 for f,z in zip(r['frames'],zones):f['zone_state']=z['zone_state']
 return r

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();seed=a.seed;assert seed in SEEDS
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
  trees=[c.dendrite for c in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)]
  try:codecs=[BranchCodec.fit(t,p) for t,p in zip(trees,pos)]
  except ValueError as e:
   a.out.write_text(json.dumps(dict(seed=seed,preflight_refused=str(e),physical_ticks=0,planned=4)));return
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);cal=tuple(CAL(QualifiedPacket.issue(m,(*HOME,'sense','agent',f'held-{i}','patient')),m,f'fit-{i}') for i in range(8));mp=PhysicalMap.contiguous();top=Topology('fixed-8-unit-cost',(1,)*8,())
  q0=QualifiedPacket.issue(m,(*HOME,'sense','agent','held-8','patient'));baseline=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}));anchor=capture(core,q0,m,'stock',codecs);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==baseline
  af=anchor['frames'][0];obs=frame_observation(af,owner=str(seed),seed=seed,baseline=baseline,zone_state=af['zone_state']);h=unpack(anchor['cleanup'][0]['q']);h.flags.writeable=False;out=[]
  for i in range(8,12):
   q=QualifiedPacket.issue(m,(*HOME,'sense','agent',f'held-{i}','patient'));join=JoinPin.capture(h,q,m,mp,top);g=choose_pair(h,q,m,join,mp,top,cal,obs,expected_owner=str(seed),expected_seed=seed,expected_baseline=baseline,expected_tick=obs.tick,budget=8)
   pp=dict(source=q.packet.source_pin,source_index=i,source_field_sha=q.packet.h_sha,ingress_sha=join.ingress_sha,adaptive_status=g.adaptive.status,frozen_status=g.frozen.status,adaptive_reason=g.adaptive.reason,frozen_reason=g.frozen.reason,cost_match=g.matched_cost,physical_status=g.physical_status,g_adaptive=g.adaptive.gains,g_frozen=g.frozen.gains,decisions=dict(adaptive=g.adaptive.zones,frozen=g.frozen.zones),runs=[])
   if g.matched_cost and g.adaptive.support_complete and g.frozen.support_complete and g.adaptive.status==g.frozen.status=='configured_only':
    for mode in MODES:
     gain=g.frozen.gains if mode=='chemical_frozen' else g.adaptive.gains
     f=q.packet.h().reshape(2,128);ds,sc,units=schedule(codecs,f,gain,sham=mode=='sham');fn=lambda c,field,mode:(ds,1.)
     r=capture(core,q,m,mode,codecs,schedule_fn=fn,adjust_fn=torch_adjust)
     first_match=(r['frames'][0]==af);assert q.validate(m)==q.packet and data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==baseline
     pp['runs'].append(dict(mode=mode,gain=gain,slot_scales=sc,mass_units=units,first_anchor_match=first_match,receipt=r))
   out.append(pp);print(seed,i,pp['adaptive_status'],pp['frozen_status'],len(pp['runs']),flush=True)
  a.out.write_text(json.dumps(dict(seed=seed,baseline=baseline,anchor=anchor,codecs=[c.__dict__ for c in codecs],pairs=out,scope='live current-zone stock anchor, independent immutable g analog delivery; no learning'),allow_nan=False))
 finally:core.close()
if __name__=='__main__':main()
