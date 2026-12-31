import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from .journal import WaveJournal
from ..purple_vsa2_native_trial_journal_p257.evaluation import test_rows
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD
from ..hmce.vsa2_projector.role_orientation import ASSETS
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256

def run(core,torch,seed,path,runtime):
 loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False
 def pin():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
 def wave(i):
  pairs=[TokenizedDialogPair('p278-old-'+str(j),core.encode_text(p),core.encode_text(t),quality_reward_hint=2.) for j,(p,t) in enumerate(OLD)]
  start=int(core.chemistry.tick);r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i,training_modules='spiking,hippocampus');return dict(ticks=int(core.chemistry.tick)-start,updates=r.get('spiking_token_updates'),eventless=r.get('spiking_eventless_tokens'))
 identity=dict(seed=seed,runtime=list(runtime),corpus=sha256(json.dumps(OLD).encode()).hexdigest(),code=sha256(Path(__file__).read_bytes()).hexdigest(),journal_code=sha256(Path(__file__).with_name('journal.py').read_bytes()).hexdigest());j=WaveJournal(path,identity);assert j.load(torch) is None
 w1=wave(1);p1=pin();j.save(1,dict(state=core.export_runtime_state(),state_pin=p1,torch=torch.random.get_rng_state(),numpy=np.random.get_state(),random=random.getstate(),progress=w1),torch)
 def branch():
  w=wave(2);p=pin();g=dict(old=test_rows(core,OLD,torch),held=test_rows(core,OLD_HELD,torch));return dict(wave=w,pin=p,groups=g,evaluation_ticks=sum(x['teacher']['physical_ticks']+x['free_physical_ticks'] for rows in g.values() for x in rows),rng=sha256(torch.random.get_rng_state().numpy().tobytes()+np.random.get_state()[1].tobytes()+repr(random.getstate()).encode()).hexdigest())
 a=branch();n,payload=j.load(torch);assert n==1 and payload['state_pin']==p1 and payload['progress']==w1;core.load_runtime_state(payload['state'],remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(payload['torch']);np.random.set_state(payload['numpy']);random.setstate(payload['random']);assert pin()==p1;del payload
 b=branch();assert a==b
 return dict(seed=seed,identity=identity,wave1=w1,state1=p1,uninterrupted=a,resumed=b,exact=True,physical_ticks=w1['ticks']+a['wave']['ticks']+b['wave']['ticks']+a['evaluation_ticks']+b['evaluation_ticks'])
def main():
 import torch
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--journal',type=Path,required=True);a=p.parse_args();runtime=runtime_package_sha256(a.assets);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
 for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
 seed=12011;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,seed,a.journal,runtime);a.out.write_text(json.dumps(dict(scope='P278_wave_resume',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()
