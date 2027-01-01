"""Source-free native window observations for an independent g horizon policy.
Persistent physical ticks, no offered factual packet or answer influences them.
Train/calibration/held owners are disjoint by predeclared seed cohorts.
"""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,FACETS
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y427.authority import QualifiedPacket
from ..y431.branch_codec import BranchCodec
from ..y448.run import observe,clocks,state,learned
from ..y451.event import opportunities
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
FIT=(27801,27803,27805,27807,27809,27811);CAL=(27813,27815,27817);HELD=(27819,27821,27823,27825,27827,27829)
PROMPTS=('Observe the neutral laboratory reference.','Describe a neutral sensory reference.','Record the background context.','Retrieve the current reference frame.')
WINDOWS=(8,16,24);TARGET=3;N=6

def curr(core):
 c=core.chemistry;return dict(atp=c.zone_atp.detach().cpu().double().tolist(),ado=c.zone_ado.detach().cpu().double().tolist(),load=c.zone_load.detach().cpu().double().tolist(),global_ado=float(c.s.ado),phase=str(c.phase),clock=clocks(core))

def query(core,prompt):
 start=clocks(core);before=state(core)
 def fn():return core._prepare_language_query(prompt,core.compute_stimulus_vec64(core.encode_text(prompt)),fast=False,hippocampal_learning_override=False)
 _,f=observe(core,fn);assert len(f)==8 and clocks(core)==(start[0]+8,start[1]+8) and [r['tick'] for r in f]==list(range(start[0]+1,start[0]+9));return f,before,state(core)

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();seed=a.seed; assert seed in FIT+CAL+HELD
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((a.assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False);out=a.directory/f'{seed}.json';result=dict(seed=seed,cohort='fit' if seed in FIT else 'cal' if seed in CAL else 'held',rows=[],physical_ticks=0,status='running')
 def save():out.write_text(json.dumps(result,allow_nan=False,separators=(',',':')))
 try:
  # Alternate physical regimes by predeclared seed index; independent of targets.
  trained=(FIT+CAL+HELD).index(seed)%2==1;result['trained']=trained
  if trained:
   t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')];core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'));result['physical_ticks']+=clocks(core)[0]-t[0]
  core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
  trees=[c.dendrite for c in core.moe_cortex.columns]
  try:codecs=[BranchCodec.fit(t,tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4))) for z,t in enumerate(trees)];result['codecs']=[c.__dict__ for c in codecs]
  except ValueError as ex:result['transport_refusal']=str(ex);result['codecs']=[]
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);weight=learned(core);result['frozen_weight_sha']=weight
  hist,b,e=query(core,PROMPTS[0]);result['physical_ticks']+=8;result['warmup']=dict(frames=hist,before=b,after=e)
  for i in range(N):
   prompt=PROMPTS[(i+seed)%len(PROMPTS)];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',f'held-{i}','patient'));hp=q.validate(m).h();hraw=hp.tobytes();pre=curr(core);prior=opportunities(hist);frames=[];bounds=[];before=state(core)
   for _ in range(3):
    fr,b,e=query(core,prompt);frames+=fr;bounds.append((b,e));result['physical_ticks']+=8
   op=opportunities(frames);counts=[op[:h,:,0].sum(0).tolist() for h in WINDOWS];zone_horizon=[next((h for h,c in zip(WINDOWS,counts) if c[z]>=TARGET),None) for z in range(2)]
   assert q.validate(m).h().tobytes()==hraw and learned(core)==weight;row=dict(index=i,prompt=prompt,context=(i+seed)%len(PROMPTS),source=q.packet.source_pin,field_sha=q.packet.h_sha,source_address=q.address,h_bytes_sha=sha256(hraw).hexdigest(),h_bitwise=True,pre=pre,history=prior[:,:,0].tolist(),counts=counts,zone_horizon=zone_horizon,before=before,after=state(core),bounds=bounds,frames=frames);result['rows'].append(row);hist=frames[-8:];save()
  result['status']='complete';save();print(seed,result['physical_ticks'],[r['zone_horizon'] for r in result['rows']],flush=True)
 finally:core.close()
if __name__=='__main__':main()
