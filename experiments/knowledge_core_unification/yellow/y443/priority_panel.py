"""Pre-registered paired native language panel. No answer passed to drive.

Two old and two new source labels randomly linked to lexical teachers BEFORE
training; HKB field recovery never sees teachers. The same prompt and frozen
native owner are reused across every read arm. Phase A and AB remain separate.
"""
import argparse,json,random,time
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from ziwago.evaluation.native_generation_probe import GenerationCase
from ziwago.organism.trainer_handoff import data_sha256
from .generation import run,ARMS
from experiments.knowledge_core_unification.yellow.y434.calibration import fit_anchor

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=27517);p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS);p.add_argument('--n-per-phase',type=int,choices=(1,2),default=1);p.add_argument('--waves',type=int,choices=(1,2),default=1);p.add_argument('--phase',choices=('A','AB'),default='AB');p.add_argument('--only-after-B',action='store_true');a=p.parse_args()
 torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
 for name,pin in ASSETS.items():assert sha256((a.assets/'data/gpt2'/name).read_bytes()).hexdigest()==pin
 w=world(a.seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=a.seed)
 rng=np.random.default_rng(a.seed+123);names=rng.permutation(sorted(w.states))[:a.n_per_phase*2].tolist();answers=rng.permutation(['copper','marble','velvet','amber'])[:len(names)].tolist()
 cases=[];authority={}
 for i,(name,answer) in enumerate(zip(names,answers,strict=True)):
  phase='A' if i<a.n_per_phase else 'B';key=(*HOME,'sense','agent',name,'patient');authority[name]=QualifiedPacket.issue(m,key)
  cases.append(dict(id=name,phase=phase,train=f'Record the measurement of source {name}.',test=f'Report the measurement of source {name}.',answer=answer))
 out=dict(scope='neutral-anchor source-priority versus coordinate roll, exact equal quantized tonic cost before admission; full native decoder; no text resolver claim',seed=a.seed,source_owner=authority[names[0]].owner,source_generation=m.generation,cases=cases,arms=a.arms,waves=a.waves,target_spikes_per_zone='neutral_anchor',training=[],anchors={},read={},assets=ASSETS,head='3f647c318603b81f6403acfc4e03cfcf93ec8a82')
 def save():a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 save();core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  core.spiking_language_loop.ensure_tokens(list(range(50257)));assert list(core.spiking_language_loop.token_ids)==list(range(50257))
  core.configure_online_learning(enabled=False)
  for case in cases:
   answer=core.encode_text(case['answer']);assert len(answer)==1 and answer[0] not in core.encode_text(case['train']) and answer[0] not in core.encode_text(case['test'])
  for phase_index,phase in enumerate(('A','B')):
   if phase=='B' and a.phase=='A':break
   lessons=[c for c in cases if c['phase']==phase]
   for wave in range(a.waves):
    pairs=[TokenizedDialogPair('source-owned-zap-fit',core.encode_text(c['train']),core.encode_text(c['answer'])) for c in lessons]*2
    before=int(core.chemistry.tick);report=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1+phase_index*a.waves+wave,training_modules=('spiking','hippocampus','dendritic'));after=int(core.chemistry.tick)
    t=dict(phase=phase,wave=wave,physical_ticks=after-before,ca3_poles=int(core.dendritic_plateau_readout.w_ca3_attractors.shape[0]),stats={k:v for k,v in report.items() if isinstance(v,(int,float)) and ('delta_norm' in k or 'spiking_updates' in k or 'tokens_trained' in k or 'eos_targets' in k)})
    out['training'].append(t);save();print('TRAIN',t,flush=True)
   assert core.dendritic_plateau_readout.w_ca3_attractors.shape[0]>0,'training did not establish CA3 poles'
   anchor,receipt=fit_anchor(core);out['anchors'][phase]=receipt;save();print('ANCHOR',phase,anchor.targets,flush=True)
   out['read'][phase]=[]
   if phase=='A' and a.only_after_B:continue
   for c in cases:
    if c['phase'] not in ('A',phase):continue
    case=GenerationCase(c['id'],c['phase'],c['test'],(c['answer'],))
    for arm in a.arms:
     rec=run(core,case,authority[c['id']],m,a.seed,arm,budget=.4,anchor=anchor)
     out['read'][phase].append(rec);save();r=rec['generation']['rows'][0];print('READ',phase,c['id'],arm,rec['generation_physical_ticks'],r['completed_correct'],r['learned_eos'],len(rec['rows']),flush=True)
  out['status']='complete';save()
 except BaseException as e:out.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
 finally:core.close()
if __name__=='__main__':main()
