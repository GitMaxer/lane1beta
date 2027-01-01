"""Fresh prospective source-free recurrent geometry opportunity diagnostic."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np,torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y448.run import learned
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y508.capture import warm,freeze
from experiments.knowledge_core_unification.yellow.y558.run import chemistry,safety,stock_control,PROMPT
from experiments.knowledge_core_unification.yellow.y565.learn import select as iid
from experiments.knowledge_core_unification.yellow.y566.cover import select,history
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
SEEDS=(28371,28373,28377)
def run(seed,assets,directory):
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,128),speech_representation='coincidence',collect_telemetry=False);f=directory/f'{seed}.json';d=dict(seed=seed,status='running',scope='actual neutral opportunity only; no source delivery',physical_ticks=0)
 def save():f.write_text(json.dumps(d,separators=(',',':'),allow_nan=False))
 try:
  assert core.moe_cortex.n_columns==4 and core.moe_cortex.top_k_active==2
  t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')]
  core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'));d['training_ticks']=clocks(core)[0]-t[0];d['physical_ticks']+=d['training_ticks'];freeze(core);d['warmup']=warm(core,PROMPT);d['physical_ticks']+=8
  caps=tuple(len(valid(c.dendrite)) for c in core.moe_cortex.columns);pin=state_hash(core);rp=rng_pin();wt=learned(core);clock=clocks(core);ch=chemistry(core);h,_=history(pin,d['warmup']);d.update(capacities=caps,baseline=pin,rng=rp,weight=wt,clock=clock,chemistry=ch,history_sha=h.seal,plans=[])
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed)
  for name in sorted(w.states)[:2]:
   q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));before=q.packet.payload
   try:
    obj=dict(source=name,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,variants={k:iid(q.packet.h()>0,caps,safety(ch),h,k) for k in ('fast','slow','mix')},robust=select(q.packet.h()>0,caps,safety(ch),pin,d['warmup']),status='mapped')
   except ValueError as ex:obj=dict(source=name,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,status='refused',reason=str(ex))
   assert q.validate(m).payload==before;d['plans'].append(obj)
  d['seal']=digest([pin,rp,clock,ch,h.seal,d['plans']]);save()
  with core.evaluation_context():r=stock_control(core,32)
  assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==clock and learned(core)==wt
  d['held']=r;d['physical_ticks']+=r['physical_ticks'];d['status']='complete';save();print(seed,d['seal'],d['physical_ticks'],flush=True)
 except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();assert a.seed in SEEDS;a.directory.mkdir(parents=True,exist_ok=True);run(a.seed,a.assets,a.directory)
