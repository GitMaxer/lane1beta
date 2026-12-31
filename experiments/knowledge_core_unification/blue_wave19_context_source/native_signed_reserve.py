"""Wave20B prospective frozen native sensitivity to signed reserve content.

15 old typed tuples, four observed reserve calibration cells in context 0,
8 new tuple-context combinations in contexts 1/2. Target parity is a fixture
relation on independent observed pair values, not an autonomous discovery.
All carriers trained from exact expanded M only; compare frozen read arms.
Old content must remain unchanged, calibrated sign transfer is not proof of
novel pair discovery or hyperdimensional superiority over typed search.
"""
import argparse,json,math,random,time
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ..blue_wave17_hypergraph.native_candidate import (Flat,ASSETS,scoped as source_scope,req,data_sha256,GenerationCase,run_native_generation_probe,TokenizedDialogPair)
from ..blue_wave17_native_policy.native_profiles import PROFILES
from ..blue_wave17_phase_isolation.projection import scoped as phase_scope
from .native_context import construct
from .native_reserve_growth import SourceIndex,source_indices,growth_indices
from .signed_reserve import FIT,HELD

SEEDS=(11303,11311)

def prepare(seed,assets):
    rows,codes,_,prov,source=construct(seed,assets)
    initial,idx,C=source_indices(seed,source,FIT)
    grown,exact,proj,rotation,gram=growth_indices(seed,source,initial,idx,C)
    req(len(grown.grown)==1 and grown.grown[0].name=='identity_marker','single signed reserve direction')
    axis=np.asarray(grown.grown[0].embedding)[:,0]
    sw={};co={}
    for key,z in exact.items():
        if key in FIT:sw[key]=co[key]=z;continue
        sign=float(axis@z);sw[key]=z-2*axis*sign;co[key]=z-axis*sign+axis*abs(sign)
    # Native teaching is distinct from lexical source induction. Labels in
    # the reserve task depend on observed equality of the two typed values;
    # calibrate the arbitrary sign orientation only on context 0.
    words=tuple(np.random.default_rng(seed+451).permutation(('gold','silver')))
    for r in rows:
        k=tuple(r['visible']);form=int(r['key'].rsplit('-',1)[1]);x,y,c=k
        if k in HELD:r['answer']=words[int(x!=y)];r['split']='cal_train' if c==0 and form==0 else 'cal_form' if c==0 else 'held_context'
        else:r['split']='old_train' if form==0 else 'old_form'
    req(len({tuple(codes.enc(r['prompt']))for r in rows})==54,'distinct native BPE cases')
    for r in rows:
        known=codes.visible(r['prompt']);answer=codes.enc(r['answer']);req(known[0]==tuple(r['visible']) and len(answer)==1 and answer[0]not in codes.enc(r['prompt']),'exact observable cue, hidden answer')
    mk=lambda index,mode:SourceIndex(source,codes.compiler,codes.enc,codes.dec,codes.basis,index=index,authority=grown,mode=mode)
    arm_codes={k:mk(v,k)for k,v in {'exact':exact,'projected':proj,'novelty_constant':co,'sign_swapped':sw}.items()}
    for k in FIT:
        req(all(np.array_equal(arm[k],exact[k])for arm in (proj,co,sw)),'old carriers byte exact')
    req(all(abs(np.linalg.norm(sw[k]-proj[k])-np.linalg.norm(exact[k]-proj[k]))<1e-9 and abs(np.linalg.norm(co[k]-proj[k])-np.linalg.norm(exact[k]-proj[k]))<1e-9 for k in HELD),'source intervention angle matched')
    return rows,arm_codes,dict(prov,frame=grown.digest(),initial=initial.digest(),calibration_context=0,reserve_fixture_codebook=words,source_gram=gram)

def run(seed,assets,out,*,balanced=False):
    req(seed in SEEDS,'predeclared native sensitivity seeds');torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    for f,h in ASSETS.items():req(sha256((assets/'data/gpt2'/f).read_bytes()).hexdigest()==h,'exact BPE')
    rows,arm_codes,prov=prepare(seed,assets);cfg,shape,modules=PROFILES['fullwindow_bank'];core=Flat(assets,workers=1,cpu_threads=1,seed=seed,integration_config=cfg,cortical_shape=shape,speech_representation='coincidence',collect_telemetry=False)
    result=dict(seed=seed,cases=rows,source=prov,arms={},candidate_only=True,scope='native_frozen_signed_reserve_sensitivity_not_autonomous_semantic_acquisition',class_exposure_balanced=balanced);started=time.monotonic()
    def save():
        tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,allow_nan=False));tmp.replace(out)
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)));req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete vocab');core.configure_online_learning(enabled=False);result['pristine']=data_sha256(core.export_runtime_state())
        cases=[GenerationCase(r['key'],r['split'],r['prompt'],(r['answer'],))for r in rows];training=[r for r in rows if r['split']in ('old_train','cal_train')];req(len(training)==19,'19 distinct calibration/old cases')
        phase=[];records=[];weights=[]
        with phase_scope('phase_split',seed+291,phase):
            with source_scope(core,arm_codes['exact'],'bound',None,records):
                pre=run_native_generation_probe(core,cases,max_tokens=3,max_physical_ticks=15000,max_seconds=600.,release_adaptation=False)
                records.clear();tick=int(core.chemistry.tick)
                for wave in range(3):
                    # No duplicate lexical rows in denominator. Two repeats of
                    # each case per wave, equal across frozen evaluation arms.
                    rng=np.random.default_rng(seed+wave+500)
                    if balanced:
                        # Each old class has five distinct cues; each sign
                        # class has two. Match 10 teacher/EOS exposures per
                        # class without pretending repeats are new sources.
                        from collections import Counter
                        counts=Counter(r['answer']for r in training)
                        req(sorted(counts.values())==[2,2,5,5,5],'complete balanced class inventory')
                        items=[r for r in training for _ in range(10//counts[r['answer']])]
                        schedule=[items[i]for i in rng.permutation(len(items))]
                        req(set(Counter(r['answer']for r in schedule).values())=={10},'matched teacher class exposure')
                    else:schedule=[training[i]for i in rng.permutation(len(training))]+[training[i]for i in rng.permutation(len(training))]
                    result.setdefault('teacher_exposures',[]).append({word:sum(r['answer']==word for r in schedule)for word in sorted({r['answer']for r in training})})
                    pairs=[TokenizedDialogPair('blue20-signed-reserve-calibration',core.encode_text(r['prompt']),core.encode_text(r['answer']))for r in schedule]
                    report=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave+1,training_modules=modules)
                    weights.append({k:v for k,v in report.items()if isinstance(v,(int,float))and ('delta_norm'in k or 'spiking_updates'in k or 'tokens_trained'in k or 'eos_targets'in k)})
                    result.update(status='training',pre=pre,train_ticks=int(core.chemistry.tick)-tick,weights=weights,train_records=records);save();print('wave',wave+1,'ticks',result['train_ticks'],flush=True)
            trained=data_sha256(core.export_runtime_state());result['trained_pin']=trained;save()
            for mode,cc in arm_codes.items():
                rec=[]
                with source_scope(core,cc,'bound',None,rec):post=run_native_generation_probe(core,cases,max_tokens=3,max_physical_ticks=15000,max_seconds=600.,release_adaptation=False)
                req(data_sha256(core.export_runtime_state())==trained,'exact frozen native owner')
                result['arms'][mode]=dict(post=post,transport=rec);result.update(status='evaluation',phase_records=phase);save();print(mode,post.get('summary',{}),flush=True)
        result.update(status='complete',total_actual_ticks=result['train_ticks']+pre['physical_ticks']+sum(a['post']['physical_ticks']for a in result['arms'].values()),wall_seconds=time.monotonic()-started);save()
    except BaseException as e:result.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--preflight',action='store_true');p.add_argument('--balanced',action='store_true');a=p.parse_args()
    if a.preflight:
        rows,codes,prov=prepare(a.seed,a.assets);a.out.write_text(json.dumps(dict(seed=a.seed,rows=rows,source=prov,arms=list(codes),native_ticks=0),indent=2))
    else:run(a.seed,a.assets,a.out,balanced=a.balanced)
