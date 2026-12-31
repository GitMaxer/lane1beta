"""Wave18H5: separate read-only phase geometry from learned physiology.

Reconstruct the exact source-bound stock-phase training on exposed 11273.
All post-training arms share the same trained W, chemistry, CA3, Mesh and
full owner pin. Common direction comes exclusively from archived FIT/CAL.
No training or model refresh during intervention. Distinguish change of
first physical event availability (native) from output shift after decoder.
"""
import argparse,json,random,time,math
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ..blue_wave17_hypergraph.native_candidate import (Flat,ASSETS,scoped as source_scope,req,
    compile_sham,data_sha256,GenerationCase,run_native_generation_probe,TokenizedDialogPair)
from ..blue_wave17_native_policy.native_profiles import PROFILES
from ..blue_wave18_ca3_source_gate.balanced_design import balanced
from .projection import typed_mask
from .source_centered import audit,scoped as centered
from .centered_native import dose_scope
from .partial_centered import scoped as partial,attenuation

def run(seed,assets,caldir,out):
    req(seed==11273,'exposed stock owner causal audit only')
    proof=json.loads((caldir/'proof.json').read_text());tr=caldir/'calibration.trace.jsonl'
    req(proof['seed']==seed and proof['qualified'] and proof['trace_sha']==sha256(tr.read_bytes()).hexdigest(),'qualified physical FIT/CAL')
    u,m=audit(tr,seed);req(m==proof['metrics'],'exact calibration')
    mask=typed_mask(seed+291);v=np.random.default_rng(seed+907).normal(size=len(mask))*mask;v/=np.linalg.norm(v)
    lam=attenuation(m['fit']['energy_retained']);scale=math.sqrt(m['fit']['energy_retained'])
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    for f,h in ASSETS.items():req(sha256((assets/'data/gpt2'/f).read_bytes()).hexdigest()==h,'exact BPE')
    rows,codes,p=balanced(seed);cfg,shape,modules=PROFILES['fullwindow_bank'];core=Flat(assets,workers=1,cpu_threads=1,seed=seed,integration_config=cfg,cortical_shape=shape,speech_representation='coincidence',collect_telemetry=False)
    result=dict(seed=seed,source=p,cases=rows,arms={},candidate_only=True,scope='frozen_read_only_after_stock_phase',attenuation=lam,fit_scale=scale)
    started=time.monotonic()
    def save():out.write_text(json.dumps(result,indent=2,allow_nan=False))
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)));req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete vocab');core.configure_online_learning(enabled=False);snap=core.export_runtime_state();pin=data_sha256(snap);req(pin==proof['pristine'],'same pristine owner')
        ts=torch.random.get_rng_state().clone();ps=random.getstate();ns=np.random.get_state()
        for r in rows:
            t=core.encode_text(r['answer']);q=core.encode_text(r['prompt']);req(len(t)==1 and t[0]not in q,'hidden teacher')
        cases=[GenerationCase(r['key'],r['split'],r['prompt'],(r['answer'],))for r in rows]
        traces=[]
        with source_scope(core,codes,'stock',None,traces,preflight=True):
            for r in rows:core.compute_clause_attractor_poles(r['prompt'])
        core.load_runtime_state(snap,remove_missing_attributes=True);torch.set_rng_state(ts);random.setstate(ps);np.random.set_state(ns);req(data_sha256(core.export_runtime_state())==pin,'exact preflight rollback')
        cue=np.asarray([r['raw']for r in traces]);rotation,rank,dim=compile_sham(cue,seed+341)
        phase=[];records=[];weights=[]
        with centered(seed+291,u,'stock',phase):
            with source_scope(core,codes,'bound',rotation,records):
                pre=run_native_generation_probe(core,cases,max_tokens=3,max_physical_ticks=5000,max_seconds=300.,release_adaptation=False)
                tick=int(core.chemistry.tick);training=[r for r in rows if r['split']=='train']
                for wave in range(3):
                    rng=np.random.default_rng(seed+wave+500)
                    schedule=[training[i]for i in rng.permutation(len(training))]+[training[i]for i in rng.permutation(len(training))]
                    pairs=[TokenizedDialogPair('blue17-observed-teacher',core.encode_text(r['prompt']),core.encode_text(r['answer']))for r in schedule]
                    report=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave+1,training_modules=modules)
                    weights.append({k:v for k,v in report.items()if isinstance(v,(int,float))and ('delta_norm'in k or 'spiking_updates'in k or 'tokens_trained'in k or 'eos_targets'in k)})
                    result.update(status='training',pristine=pin,pre=pre,train_ticks=int(core.chemistry.tick)-tick,weights=weights);save()
        # Pin the complete native owner, including W, physical memory and clocks.
        trained=data_sha256(core.export_runtime_state());result.update(trained_pin=trained,preflight=traces,training_transport=records,training_phase=phase);save()
        for mode in ('stock','centered','random','dose','partial'):
            rec=[];transport=[]
            cm=(dose_scope(seed+291,scale,rec)if mode=='dose'else partial(seed+291,u,lam,'partial',rec)if mode=='partial'else centered(seed+291,v if mode=='random'else u,'stock'if mode=='stock'else 'centered',rec))
            with cm:
                with source_scope(core,codes,'bound',rotation,transport):
                    post=run_native_generation_probe(core,cases,max_tokens=3,max_physical_ticks=5000,max_seconds=300.,release_adaptation=False)
            req(data_sha256(core.export_runtime_state())==trained,'exact trained owner rollback after read intervention')
            result['arms'][mode]=dict(post=post,phase=rec,transport=transport);result['status']='evaluation';save()
        result.update(status='complete',total_actual_ticks=result['train_ticks']+pre['physical_ticks']+sum(a['post']['physical_ticks']for a in result['arms'].values()),wall_seconds=time.monotonic()-started);save()
    except BaseException as e:result.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--caldir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.seed,a.assets,a.caldir,a.out)
