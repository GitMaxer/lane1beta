"""P368: real BPE source-only HMT-2 morphogenesis and blind source geometry tests.
No semantic claim, no native W replacement, no runtime source modification.
"""
import argparse,json,random,hashlib
from pathlib import Path
from dataclasses import asdict
import numpy as np
from .birth import RUNTIMES,ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair
from ziwago.core import harmonic_microzones as h
from ziwago.core import adaptive_harmonic_morphogenesis as a
SEEDS=(12451,12457,12473)
WORDS=('red','blue','green','yellow','white','black','cold','warm','dry','wet','lamp','color','light','dark','water','stone','river','tree','grass','wind','rain','snow','sun','moon','apple','pear','orange','lemon','dog','cat','bird','fish')
def panel(owner,clock,ids,bins,name):
 return a.ContrastBatch(tuple(f'{name}:{i}:{j}:{k}' for i,j,k in ids),owner,(clock,)*len(ids),bins[:,0],bins[:,1],bins[:,2],np.ones((len(ids),8),bool))
def assess(g,b):
 x,y,z=map(g.encode,(b.anchor,b.left,b.right)); gap=h.sparse_overlap(b.anchor,b.left)-h.sparse_overlap(b.anchor,b.right);m=((x-z)**2).sum(-1)-((x-y)**2).sum(-1);ok=(m*np.sign(gap)>1e-12)&(gap!=0)
 global_gap=gap.sum(-1);global_m=m.sum(-1)
 return dict(module_correct=ok.sum(0).tolist(),module_eligible=(gap!=0).sum(0).tolist(),global_correct=int(((global_m*np.sign(global_gap)>1e-12)&(global_gap!=0)).sum()),global_eligible=int((global_gap!=0).sum()),ties=int((gap==0).sum()))
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--out',type=Path,required=True);q=p.parse_args()
 assert runtime_package_sha256(q.root)==RUNTIMES['hmt2'] and Path(ziwago.__file__).resolve().parents[1]==q.root.resolve()
 for f,s in ASSETS.items():assert hashlib.sha256((q.assets/'data/gpt2'/f).read_bytes()).hexdigest()==s
 seed=q.seed;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(1);rng=np.random.default_rng(seed)
 core=Flat(q.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(8,32),speech_representation='population',collect_telemetry=False)
 try:
  # All IDs are actual GPT-2 BPE source addresses: no synthetic perturbations.
  # Four disjoint triplet panels, chosen before seeing projected scores.
  ids=rng.choice(50256,size=(4,128,3),replace=False);flat=ids.ravel().tolist()
  core.online_learning_enabled=False;core.external_online_learning_allowed=False
  # Warm canonical address and legacy projection caches before verifying read-only capture.
  for tid in flat:core.get_vec64(int(tid))
  # actual one-token surface transformations where tokenizer yields exactly one ID each.
  role=[]
  for word in WORDS:
   x=core.encode_text(word);y=core.encode_text(' '+word)
   if len(x)==len(y)==1 and x!=y and x[0] not in flat and y[0] not in flat:role.append((word,x[0],y[0]))
  for _,x,y in role:core.get_vec64(x);core.get_vec64(y)
  pin=lambda:data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
  before=pin();rr=torch.random.get_rng_state().clone();clock=int(core.chemistry.tick)
  table=core.vsa_encoder.compile_harmonic_microzones(flat,dtype=np.float64)
  role_table=core.vsa_encoder.compile_harmonic_microzones([i for _,x,y in role for i in (x,y)],dtype=np.float64)
  assert pin()==before and torch.equal(rr,torch.random.get_rng_state()) and int(core.chemistry.tick)==clock
  owner_id=f'P368-{seed}-{before}';mapping=tuple(range(8));c0=a.capture_native_chemistry(core.chemistry,mapping,owner_id=owner_id)
  bins=table.bins.reshape(4,128,3,8,5);panels=[panel(owner_id,clock,ids[i],bins[i],name) for i,name in enumerate(('fit','held','protected','blind'))];g=a.HarmonicGeometry.fixed()
  p0=a.propose_morphogenesis(g,*panels[:3],c0)
  loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False
  texts=[('The material is cold and dry.','red'),('The material is warm and wet.','blue')]
  pairs=[TokenizedDialogPair('p368-'+str(i),core.encode_text(x),core.encode_text(y),quality_reward_hint=2.) for i,(x,y) in enumerate(texts)]
  start=int(core.chemistry.tick);r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules='spiking,hippocampus');ticks=int(core.chemistry.tick)-start
  pin1=pin();c1=a.capture_native_chemistry(core.chemistry,mapping,owner_id=owner_id);p1=a.propose_morphogenesis(g,*panels[:3],c1);assert pin()==pin1
  control=g
  for e in p1.evidence:
   if e.status=='selected':
    pool=[f for f in a.FREQS if f not in control.frequencies[e.module] and f!=e.new_frequency];control=control.replace(e.module,e.plane,int(rng.choice(pool)))
  # Exact source-role law is tested, not manufactured by shifting bins.
  rb=role_table.bins.reshape(-1,2,8,5);n=len(role)//2
  def rp(i,j,prefix):return a.RolePairEvidence(owner_id,(clock,)*(j-i),h.PairBatch(tuple(prefix+':'+x for x,_,_ in role[i:j]),rb[i:j,0],rb[i:j,1],np.ones((j-i,8),bool)))
  law=a.qualify_role_transport(rp(0,n,'fit'),rp(n,len(role),'held')) if n>=2 else None
  result=dict(seed=seed,runtime=RUNTIMES['hmt2'],assets=ASSETS,physical_ticks=ticks,scored_updates=r.get('spiking_token_updates'),unique_source_ids=len(flat),unique_address_rows=len({b.tobytes() for b in table.bins}),source_read_only=True,actual_chemistry_before=asdict(c0),actual_chemistry_after=asdict(c1),before_selected=list(p0.selected),after_selected=list(p1.selected),after_evidence=[asdict(e) for e in p1.evidence],fixed=[assess(g,b)for b in panels],candidate=[assess(p1.candidate,b)for b in panels],random_control=[assess(control,b)for b in panels],role_pairs=role,role_law=asdict(law) if law else None,panel_token_ids=ids.tolist(),panel_names=['fit','held','protected','blind'])
  q.out.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()
