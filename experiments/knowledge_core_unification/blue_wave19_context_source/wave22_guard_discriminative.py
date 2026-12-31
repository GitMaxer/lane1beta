"""Prospective paired residual-credit acceptance guard, fixed before held read.
All 150 lessons per candidate; extra exploration compute accounted separately.
Only unseen-form CAL and old retention surfaces choose candidate; no held-context
or token-target leak into runtime generation. STOP remains stock.
"""
import argparse,contextlib,gc,json,random,time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from ..blue_wave17_hypergraph.native_candidate import Flat,ASSETS,scoped as source_scope,req,data_sha256,GenerationCase,run_native_generation_probe,TokenizedDialogPair
from ..blue_wave17_native_policy.native_profiles import PROFILES
from ..blue_wave17_phase_isolation.projection import scoped as phase_scope
from .native_signed_reserve import prepare
from .wave22_discriminative_credit import scoped as residual_scope
from .wave21_native import WORDS
from hashlib import sha256

SEEDS=(11379,11383)
MODES=('stock','discriminative','angle_sham')
def evaluate_gate(stock,candidate):
    def keyed(a):return {r['case_id']:r for r in a['rows']}
    b=keyed(stock);c=keyed(candidate);req(set(b)==set(c)and len(b)==19,'19 common calibration surfaces')
    cal=[k for k in b if b[k]['family_id']=='cal_form'];old=[k for k in b if b[k]['family_id']=='old_form']
    req(len(cal)==4 and len(old)==15,'disjoint calibration forms')
    old_losses=[k for k in old if b[k]['completed_correct']and not c[k]['completed_correct']]
    eos_losses=[k for k in b if b[k]['learned_eos']and not c[k]['learned_eos']]
    cal_losses=[k for k in cal if b[k]['completed_correct']and not c[k]['completed_correct']]
    bc=sum(b[k]['completed_correct']for k in cal);cc=sum(c[k]['completed_correct']for k in cal)
    old_gain=sum(c[k]['completed_correct']for k in old)-sum(b[k]['completed_correct']for k in old)
    ok=cc>=3 and (cc>bc or (cc>=bc and old_gain>=2)) and not(old_losses or eos_losses or cal_losses)
    return dict(selected='residual'if ok else 'stock',cal_stock=bc,cal_candidate=cc,old_gain=old_gain,old_losses=old_losses,eos_losses=eos_losses,cal_losses=cal_losses,cal_keys=cal,old_keys=old)

def organism(seed,assets):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    cfg,shape,modules=PROFILES['fullwindow_bank']
    core=Flat(assets,workers=1,cpu_threads=1,seed=seed,integration_config=cfg,cortical_shape=shape,speech_representation='coincidence',collect_telemetry=False)
    core.spiking_language_loop.ensure_tokens(list(range(50257)));req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete vocab')
    core.configure_online_learning(enabled=False)
    return core,modules

def run(seed,assets,out):
    req(seed in SEEDS,'predeclared fresh seed');torch.set_num_threads(1)
    for f,h in ASSETS.items():req(sha256((assets/'data/gpt2'/f).read_bytes()).hexdigest()==h,'exact BPE')
    rows,codes,prov=prepare(seed,assets);training=[r for r in rows if r['split']in ('old_train','cal_train')]
    cases=lambda splits:[GenerationCase(r['key'],r['split'],r['prompt'],(r['answer'],))for r in rows if r['split']in splits]
    cal=cases(('old_form','cal_form'));held=cases(('held_context',));req(len(cal)==19 and len(held)==16,'predeclared source surfaces')
    d=dict(seed=seed,source=prov,arms={},status='training',candidate_only=True,policy='CAL forms >=3/4, strict CAL gain or CAL noninferiority and >=2 old gain, no correct-cal/old/EOS losses; W dose within 5%',committed=False,held_evaluation_started=False)
    started=time.monotonic()
    def save():
        tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False));tmp.replace(out)
    def read(core,cc):
        with source_scope(core,codes['exact'],'bound',None,[]) : return run_native_generation_probe(core,cc,max_tokens=3,max_physical_ticks=15000,max_seconds=600.,release_adaptation=False)
    files={}
    try:
        for mode in MODES:
            core,modules=organism(seed,assets);a=dict(pristine=data_sha256(core.export_runtime_state()),weights=[],train_ticks=0)
            d['arms'][mode]=a;save()
            phase=[]
            try:
                ctx=residual_scope(mode,seed,out.with_name(out.stem+'-'+mode+'-credit.jsonl'),fraction=.75)if mode!='stock'else contextlib.nullcontext()
                with ctx,phase_scope('phase_split',seed+291,phase),source_scope(core,codes['exact'],'bound',None,[]):
                    tick=int(core.chemistry.tick)
                    for wave in range(3):
                        rng=np.random.default_rng(seed+wave+500);counts=Counter(r['answer']for r in training);req(sorted(counts.values())==[2,2,5,5,5],'complete exposure')
                        items=[r for r in training for _ in range(10//counts[r['answer']])];schedule=[items[i]for i in rng.permutation(len(items))]
                        req(len(schedule)==50 and set(Counter(r['answer']for r in schedule).values())=={10},'matched lesson counts')
                        pairs=[TokenizedDialogPair('blue22-cal-guard',core.encode_text(r['prompt']),core.encode_text(r['answer']))for r in schedule]
                        report=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave+1,training_modules=modules)
                        a['weights'].append({k:v for k,v in report.items()if isinstance(v,(int,float))and ('delta_norm'in k or 'spiking_updates'in k or 'tokens_trained'in k or 'eos_targets'in k)})
                        a['train_ticks']=int(core.chemistry.tick)-tick;save();print(mode,wave+1,a['train_ticks'],flush=True)
                snap=core.export_runtime_state();a['trained_pin']=data_sha256(snap)
                with phase_scope('phase_split',seed+291,phase):a['cal']=read(core,cal)
                req(data_sha256(core.export_runtime_state())==a['trained_pin'],'frozen after CAL')
                file=out.with_name(out.stem+'-'+mode+'.private.pt');torch.save(snap,file);files[mode]=file;del snap
                save();print(mode,'CAL',a['cal']['completed_correct'],flush=True)
            finally:core.close();del core;gc.collect()
        d['decision']=evaluate_gate(d['arms']['stock']['cal'],d['arms']['discriminative']['cal']);req(len({d['arms'][m]['pristine']for m in MODES})==1,'same actual initial owner')
        dose={m:sum(r['spiking_readout_applied_delta_norm_sum']for r in d['arms'][m]['weights'])for m in MODES}
        d['decision']['actual_W_dose']=dose;d['decision']['dose_match']=abs(dose['discriminative']/dose['stock']-1)<=.05
        if not d['decision']['dose_match']:d['decision']['selected']='stock'
        if d['decision']['selected']=='residual':d['decision']['selected']='discriminative'
        d['committed']=True;d['status']='decision_locked';save()
        print('locked',d['decision'],flush=True)
        for mode in dict.fromkeys((d['decision']['selected'],*MODES)):
            a=d['arms'][mode];core,_=organism(seed,assets)
            try:
                snap=torch.load(files[mode],map_location='cpu',weights_only=False);core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False);del snap;gc.collect()
                req(data_sha256(core.export_runtime_state())==a['trained_pin'],'exact trained owner restored')
                d['held_evaluation_started']=True;save()
                with phase_scope('phase_split',seed+291,[]):a['held']=read(core,held)
                req(data_sha256(core.export_runtime_state())==a['trained_pin'],'frozen after HELD')
                save();print(mode,'held',a['held']['completed_correct'],flush=True)
            finally:core.close();del core;gc.collect()
        d['status']='complete';d['total_actual_ticks']=sum(a['train_ticks']+a['cal']['physical_ticks']+a['held']['physical_ticks']for a in d['arms'].values());d['wall_seconds']=time.monotonic()-started;save()
    except BaseException as e:d.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
    finally:
        for f in files.values():f.unlink(missing_ok=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.seed,a.assets,a.out)
