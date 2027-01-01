"""Fresh independent owners; reciprocal exact SLL learned-coordinate swap only.

No forced EOS, no decoder hook, no state reset during read, no memory writes.
Only disposable snapshots; actual full-vocab native generation.
"""
import argparse,json,random,gc
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,rng_pin,clocks
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe
from .weights import capture,apply

def run(seed,assets,outpath):
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for name,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/name).read_bytes()).hexdigest()==pin
 w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);rng=np.random.default_rng(seed+123);names=rng.permutation(sorted(w.states))[:2].tolist();answers=rng.permutation(['copper','marble','velvet','amber'])[:2].tolist()
 cases=[];authority={}
 for i,(name,answer) in enumerate(zip(names,answers,strict=True)):
  phase='A' if not i else 'B';key=(*HOME,'sense','agent',name,'patient');authority[name]=QualifiedPacket.issue(m,key)
  cases.append(dict(id=name,phase=phase,train=f'Record the measurement of source {name}.',test=f'Report the measurement of source {name}.',answer=answer))
 out=dict(seed=seed,cases=cases,source_pins={k:v.packet.source_pin for k,v in authority.items()},h_sha={k:v.packet.h_sha for k,v in authority.items()},scope='same-owner temporal SLL learned-coordinate swap only; all nonselected state/weights exact',training=[],evaluations={},swaps={})
 def save():outpath.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 save();core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False);snap=outpath.with_suffix('.a_snapshot.pt')
 def read(name):
  pin=state_hash(core);rp=rng_pin();clock=clocks(core)
  o=run_native_generation_probe(core,[GenerationCase(c['id'],c['phase'],c['test'],(c['answer'],)) for c in cases],max_tokens=3,max_physical_ticks=500,max_seconds=180.,release_adaptation=False)
  assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==clock and o['registered_vocab_count']==50257
  out['evaluations'][name]=dict(owner_sha=pin,rng_sha=rp,clock=clock,rollback_exact=True,report=o);save()
  print(seed,name,[dict(id=r['case_id'],correct=r['completed_correct'],eos=r['learned_eos'],output=r['observed_output']) for r in o['rows']],o['physical_ticks'],flush=True)
 def teach(i):
  c=cases[i];pairs=[TokenizedDialogPair('source-owned-zap-fit',core.encode_text(c['train']),core.encode_text(c['answer']))]*2
  t=int(core.chemistry.tick);p=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i+1,training_modules=('spiking','hippocampus','dendritic'));n=int(core.chemistry.tick)-t
  out['training'].append(dict(phase=c['phase'],physical_ticks=n,ca3_poles=int(core.dendritic_plateau_readout.w_ca3_attractors.shape[0]),stats={k:v for k,v in p.items() if isinstance(v,(int,float)) and ('delta_norm' in k or 'spiking_updates' in k or 'tokens_trained' in k or 'eos_targets' in k)}));save();print(seed,'TRAIN',c['phase'],n,flush=True)
 try:
  core.spiking_language_loop.ensure_tokens(list(range(50257)));assert list(core.spiking_language_loop.token_ids)==list(range(50257));core.configure_online_learning(enabled=False)
  for c in cases:assert len(core.encode_text(c['answer']))==1 and not set(core.encode_text(c['answer']))&set(core.encode_text(c['test']))
  teach(0);read('A_native');A=capture(core);a_pin=state_hash(core);torch.save(core.export_runtime_state(),snap);gc.collect()
  teach(1);read('B_native');B=capture(core);b_pin=state_hash(core)
  out['swaps']['B_rest_A_sll']=apply(core,A);save();read('B_rest_A_sll');apply(core,B);assert state_hash(core)==b_pin
  a_state=torch.load(snap,weights_only=False,map_location='cpu');core.load_runtime_state(a_state,remove_missing_attributes=True);del a_state;gc.collect();assert state_hash(core)==a_pin
  out['swaps']['A_rest_B_sll']=apply(core,B);save();read('A_rest_B_sll');apply(core,A);assert state_hash(core)==a_pin
  out['status']='complete';save()
 except BaseException as e:out.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
 finally:
  core.close()
  if snap.exists():snap.unlink()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();run(a.seed,a.assets,a.out)
