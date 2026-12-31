"""Wave17C prospective isolated physiological and CA3 credit profile controls.

First fixed full-window vs exposed same seed on the same shape and modules;
separate opt-in native bank modules and larger shape. Do not select profiles
from held responses. Retain all no-gos.
"""
import argparse,json,random,time,resource
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ziwago.organism.integrated import IntegrationConfig
from ..blue_wave17_hypergraph.native_candidate import Flat, ASSETS, GAIN, ARMS, design, scoped, req, compile_sham, interact, data_sha256, GenerationCase, run_native_generation_probe, TokenizedDialogPair
PROFILES={
 'fullwindow':(IntegrationConfig(language_full_window=True),(2,128),('spiking','hippocampus')),
 'fullwindow_bank':(IntegrationConfig(language_full_window=True),(2,128),('spiking','hippocampus','dendritic','onset')),
 'fullwindow_wide':(IntegrationConfig(language_full_window=True),(4,256),('spiking','hippocampus')),
}
def run(seed,assets,out,arms=ARMS,waves=3,*,profile="fullwindow"):
    req(seed in (11213,11239,11251,11261,11273,11279) and profile in PROFILES and type(waves) is int and 1<=waves<=3,'predeclared bounded run')
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    for f,h in ASSETS.items():req(sha256((assets/'data/gpt2'/f).read_bytes()).hexdigest()==h,'BPE hash')
    rows,codes,provenance=design(seed);started=time.monotonic()
    cfg,shape,modules=PROFILES[profile];core=Flat(assets,workers=1,cpu_threads=1,seed=seed,integration_config=cfg,cortical_shape=shape,speech_representation='coincidence',collect_telemetry=False)
    result=dict(seed=seed,arms={},source=provenance,cases=rows,gain=GAIN,shape=shape,profile=profile,training_modules=modules,full_vocab=50257,scope='native_expression_of_source_inferred_geometry_not_native_law_acquisition',candidate_only=True)
    def save():out.write_text(json.dumps(result,indent=2,allow_nan=False))
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)));req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete vocabulary')
        core.configure_online_learning(enabled=False);snap=core.export_runtime_state();pin=data_sha256(snap);tstate=torch.random.get_rng_state().clone();py=random.getstate();npr=np.random.get_state()
        def restore():
            core.load_runtime_state(snap,remove_missing_attributes=True);torch.set_rng_state(tstate);random.setstate(py);np.random.set_state(npr)
            req(data_sha256(core.export_runtime_state())==pin,'exact initial owner rollback')
        # BPE control: answers never occur in any source prompt, no token mask.
        for r in rows:
            q=core.encode_text(r['prompt']);answer=core.encode_text(r['answer']);req(len(answer)==1 and answer[0] not in q,'hidden one-token teacher')
        req(len({tuple(core.encode_text(r['prompt'])) for r in rows})==18,'unique native source IDs')
        traces=[]
        with scoped(core,codes,'stock',None,traces,preflight=True):
            for r in rows:
                core.compute_clause_attractor_poles(r['prompt'])
        restore();req({r['prompt'] for r in traces}==set(codes),'actual preflight coverage')
        cue=np.asarray([r['raw'] for r in traces]);rotation,rank,dim=compile_sham(cue,seed+341)
        A=np.stack([interact(np.asarray(r['raw']),codes[r['prompt']][0],GAIN) for r in traces]);B=np.stack([interact(np.asarray(r['raw']),rotation@codes[r['prompt']][0],GAIN) for r in traces]);err=float(np.max(abs(A@A.T-B@B.T)));req(err<1e-9,'whole Gram mismatch')
        result.update(pristine=pin,gram=dict(rank=rank,dim=dim,delta=err,fp32_delta=float(np.max(abs(A.astype('<f4').astype(float)@A.astype('<f4').astype(float).T-B.astype('<f4').astype(float)@B.astype('<f4').astype(float).T)))),preflight=traces);save()
        cases=[GenerationCase(r['key'],r['split'],r['prompt'],(r['answer'],)) for r in rows]
        training=[r for r in rows if r['split']=='train']
        for mode in arms:
            restore();physical=[];weights=[];tick_before=int(core.chemistry.tick);records=[]
            with scoped(core,codes,mode,rotation,records):
                pre=run_native_generation_probe(core,cases,max_tokens=3,max_physical_ticks=5000,max_seconds=300.,release_adaptation=False)
                for wave in range(waves):
                    # balanced identical lexical schedule, two repetitions per wave.
                    rng=np.random.default_rng(seed+wave+500);schedule=[training[i] for i in rng.permutation(len(training))]+[training[i] for i in rng.permutation(len(training))]
                    pairs=[TokenizedDialogPair('blue17-observed-teacher',core.encode_text(r['prompt']),core.encode_text(r['answer'])) for r in schedule]
                    t=int(core.chemistry.tick);report=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave+1,training_modules=modules)
                    physical.append(int(core.chemistry.tick)-t)
                    weights.append({k:v for k,v in report.items() if isinstance(v,(int,float)) and ('delta_norm' in k or 'spiking_updates' in k or 'tokens_trained' in k or 'eos_targets' in k)})
                    result['arms'][mode]=dict(status='in_progress',physical=physical,weights=weights,pre=pre,transport_records=records);save()
                post=run_native_generation_probe(core,cases,max_tokens=3,max_physical_ticks=5000,max_seconds=300.,release_adaptation=False)
            result['arms'][mode]=dict(status='complete',physical=physical,weights=weights,pre=pre,post=post,transport_records=records,train_ticks=int(core.chemistry.tick)-tick_before,final_owner=data_sha256(core.export_runtime_state()));restore();save()
        result.update(rollback_exact=True,wall_seconds=time.monotonic()-started,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,status='complete');save()
    except BaseException as e:
        result.update(status='failed',error=type(e).__name__+': '+str(e),wall_seconds=time.monotonic()-started);save();raise
    finally:core.close()


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--waves',type=int,default=3);p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS);p.add_argument('--profile',choices=PROFILES,required=True);a=p.parse_args();run(a.seed,a.assets,a.out,tuple(a.arms),a.waves,profile=a.profile)
