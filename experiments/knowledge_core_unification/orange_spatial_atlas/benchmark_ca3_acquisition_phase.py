"""A69 actual current stock acquisition control vs existing detached Blue
same-budget physical phase projection and shared-half sham. Same HAPT
FIT observation lessons, fixed training budget and seed schedule as A61/A68.
No score masking/forced EOS or runtime source edits. Free generation.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from .benchmark_active_ca3_atlas import RUNTIME,GENERIC,DEST,specific
from .benchmark_hapt_atlas import load,descriptor,pairs,PHRASES,HAPT_SHA
from ..orange_morphogenesis.benchmark_hmt_native_morphology import verify,VOCAB_SHA,MERGES_SHA
from ..orange_morphogenesis.materialize_native_candidate import runtime_digest
from ..blue_wave17_phase_isolation.projection import scoped
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.app.data import TokenizedDialogPair
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe
def run(seed,assets,events,users,mode):
    assert runtime_digest(Path.cwd())==RUNTIME
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);rng=np.random.default_rng(seed)
    # Consume exactly the earlier source split/query sampling RNG so training
    # lesson schedule repeats A61/A68 for paired owner seed.
    records=[(u,a,*descriptor(events[u,a]))for u in users for a in PHRASES];user=np.array([r[0]for r in records])
    p=rng.permutation(users);fit,cal,held=[np.flatnonzero(np.isin(user,z))for z in (p[:12],p[12:19],p[19:])]
    h=np.array([rng.choice(held[user[held]==u])for u in p[19:27]]);f,c=[pairs(z,user,rng)for z in (fit,cal)]
    core=Flat(assets,workers=1,cpu_threads=1,seed=seed,integration_config=IntegrationConfig(language_full_window=True),cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    receipt=[]
    try:
        lessons=[(GENERIC,'motion')]+[(specific(a),DEST[a])for a in PHRASES]
        with scoped(mode,seed+291,receipt):
            core.spiking_language_loop.ensure_tokens(list(range(50257)));vocab=tuple(core.spiking_language_loop.token_ids);assert vocab==tuple(range(50257))
            core.configure_online_learning(enabled=False);start=int(core.chemistry.tick)
            trainlog=[]
            for wave in range(3):
                order=list(rng.permutation(len(lessons)))+list(rng.permutation(len(lessons)))
                train=[TokenizedDialogPair('HAPT FIT observed transition label',core.encode_text(lessons[i][0]),core.encode_text(lessons[i][1]))for i in order]
                r=core.train_wave_with_neuromodulator_reward(train,wave_idx=wave+1,training_modules=('spiking','hippocampus','dendritic','onset'))
                trainlog.append(dict(wave=wave+1,ticks=int(core.chemistry.tick)-start,updates=r.get('spiking_token_updates'),eventless=r.get('spiking_eventless_tokens'),hippocampal=r.get('hippocampal_episodes_trained')))
                print(seed,mode,trainlog[-1],flush=True)
            training_ticks=int(core.chemistry.tick)-start
            core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
            core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
            owner=capture_native_checkpoint(core)
            cases=[GenerationCase('generic','stock_acquisition',GENERIC,('motion',))]+[GenerationCase(str(a),'stock_acquisition',specific(a),(DEST[a],))for a in PHRASES]
            acquired=run_native_generation_probe(core,cases,max_tokens=4,max_physical_ticks=4000,max_seconds=420.,release_adaptation=False)
            assert capture_native_checkpoint(core)==owner
            qualified=[r['case_id']for r in acquired['rows']if r['completed_correct']and r['native_surface_verified']]
            print('acquired',seed,mode,qualified,[(r['case_id'],r['observed_output'],r['finish_reason'])for r in acquired['rows']],flush=True)
            return dict(seed=seed,mode=mode,training_ticks=training_ticks,trainlog=trainlog,acquisition=acquired,qualified=qualified,rollback=True,
                        observed_projection=len(receipt),onset_projection=sum(r['phase'] for r in receipt),full_vocab=len(vocab))
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assets=a.assets.resolve();verify(assets/'data/gpt2/vocab.json',VOCAB_SHA);verify(assets/'data/gpt2/merges.txt',MERGES_SHA);torch.set_num_threads(1)
    events,users=load(assets/'hapt/uci341.zip');panels=[]
    for seed in (11901,11902,11903):
        for mode in ('shared_half','phase_split'):
            r=run(seed,assets,events,users,mode);panels.append(r)
            obj=dict(scope='existing detached Blue phase projection on stock HMT14 physical acquisition, matched shared-half, actual full vocabulary free generation',runtime=list(RUNTIME),archive=HAPT_SHA,panels=panels,complete=len(panels)==6)
            t=a.out.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n');t.replace(a.out)
