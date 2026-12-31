import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD,test_rows
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair
SEEDS=(11831,11839,11863,11867,11887,11897)
def run(core,seed,torch,checkpoint):
    loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False
    waves=[];evals=[];ticks=0;evalticks=0
    for i in range(1,17):
        pairs=[TokenizedDialogPair('p155-old-'+str(j),core.encode_text(p),core.encode_text(t),quality_reward_hint=2.) for j,(p,t) in enumerate(OLD)]
        t=int(core.chemistry.tick);r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i,training_modules='spiking,hippocampus');n=int(core.chemistry.tick)-t;ticks+=n;waves.append(dict(wave=i,ticks=n,updates=r.get('spiking_token_updates'),eventless=r.get('spiking_eventless_tokens')));assert len(loop.token_ids)==50257
        if i in (2,4,8,16):
            groups=dict(old=test_rows(core,OLD,torch),held=test_rows(core,OLD_HELD,torch));evalticks+=sum(q['teacher']['physical_ticks']+q['free_physical_ticks'] for rows in groups.values() for q in rows);evals.append(dict(wave=i,scores={k:sum(r['free_correct'] for r in v) for k,v in groups.items()},groups=groups));print(seed,i,evals[-1]['scores'],flush=True)
    s=evals[-1]['scores'];qualified=s['old']==4 and s['held']==2;pin=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    if qualified:
        assert not checkpoint.exists();tmp=checkpoint.with_suffix('.tmp');torch.save(dict(state=core.export_runtime_state(),pin=pin,torch=torch.random.get_rng_state(),numpy=np.random.get_state(),random=random.getstate(),seed=seed),tmp);tmp.replace(checkpoint)
        print(seed,'QUALIFIED checkpoint stored locally',pin,flush=True)
    return dict(seed=seed,training_ticks=ticks,evaluation_ticks=evalticks,waves=waves,evaluations=evals,qualified=qualified,pin=pin)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--local-checkpoint',type=Path,required=True);p.add_argument('--candidate-root',type=Path,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    import ziwago
    assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('9b7c355e6dd7eecf17926c0991f0cb772e1e8e9815698c9daed3cf1aea39d280',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed,torch,a.local_checkpoint);a.out.write_text(json.dumps(dict(scope='P264_fallback_corrected_fresh_acquisition_screen',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
