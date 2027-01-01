"""Held wording factual branch-event lane using actual native event windows.
No external source name in prompt. Independent maps fit only to stock anchors.
"""
import argparse,json,random,gzip
from dataclasses import asdict
from pathlib import Path
from hashlib import sha256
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
from ..y451.event import opportunities
from .lane import admit
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.trainer_handoff import data_sha256
SEEDS=(27701,27703,27707);PROMPTS=('Report the recorded observation.','Describe the observation from the record.','What observation was recorded?','Tell me what was observed.');MODES=('event_temporal','event_sham','early_temporal')
def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();seed=a.seed;assert seed in SEEDS
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
  trees=[c.dendrite for c in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)]
  try:codecs=tuple(BranchCodec.fit(t,p) for t,p in zip(trees,pos))
  except ValueError as ex:a.out.write_text(json.dumps(dict(seed=seed,preflight_refused=str(ex),physical_ticks=0,planned=8*4*3)));return
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);q0=QualifiedPacket.issue(m,(*HOME,'sense','agent','held-0','patient'));base=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}));anchors=[];out=[];physical=0
  rawpath=a.out.with_suffix('.raw.jsonl.gz')
  with gzip.open(rawpath,'wt',compresslevel=3) as raw:
   for j,prompt in enumerate(PROMPTS):
    anchor=run(core,q0,m,'stock',codecs,prompt=prompt);physical+=anchor['physical_ticks'];assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==base
    event=opportunities(anchor['frames']);early=np.zeros_like(event);early[:3]=True
    try:maps={name:plan(codecs,op,support_version='Y456-fixed-factual-facets',method='facet',min_active_facets=4) for name,op in [('event',event),('early',early)]}
    except ValueError as ex:anchors.append(dict(prompt_index=j,physical_ticks=anchor['physical_ticks'],refused=str(ex)));continue
    aw=json.dumps(anchor,allow_nan=False,separators=(',',':'));raw.write(aw+'\n');anchors.append(dict(prompt_index=j,physical_ticks=anchor['physical_ticks'],anchor_sha=sha256(aw.encode()).hexdigest(),event_mask=event.tolist(),maps={k:dict(map_sha=v.map_sha,assignments=v.assignments) for k,v in maps.items()}))
    for i in range(8):
     q=QualifiedPacket.issue(m,(*HOME,'sense','agent',f'held-{i}','patient'));pin=PacketPin.capture(q,m)
     for mode in MODES:
      name=mode.split('_')[0];mp=maps[name];opp=event if name=='event' else early
      ds,scale=schedule(mp,q,m,pin=pin,dose=.9,actual_opportunities=opp,mode='sham' if mode.endswith('sham') else 'temporal');ds=[quantize(v.astype('f4'))[0] for v in ds]
      fn=lambda cc,field,mode:(ds,scale);r=run(core,q,m,mode,codecs,schedule_fn=fn,adjust_fn=torch_adjust,prompt=prompt);physical+=r['physical_ticks'];assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==base
      receipt=admit(mp,trees,q,m,pin,r);rec=asdict(receipt);rec['values']=None if receipt.values is None else receipt.values.hex();r['source_index']=i;r['prompt_index']=j
      wire=json.dumps(r,allow_nan=False,separators=(',',':'));raw.write(wire+'\n');out.append(dict(source_index=i,prompt_index=j,mode=mode,receipt=rec,raw_sha=sha256(wire.encode()).hexdigest(),physical_ticks=r['physical_ticks'],field_sha=q.packet.h_sha,source_pin=q.packet.source_pin))
    print(seed,j,len(out),physical,flush=True)
  a.out.write_text(json.dumps(dict(seed=seed,physical_ticks=physical,baseline=base,anchors=anchors,runs=out,planned=8*4*3,raw_sha=sha256(rawpath.read_bytes()).hexdigest(),scope='actual event-only branch factual receipt; no token votes or native learning'),allow_nan=False))
 finally:core.close()
if __name__=='__main__':main()
