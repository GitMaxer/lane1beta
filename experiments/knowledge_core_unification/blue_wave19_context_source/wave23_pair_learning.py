"""Native same-owner path-carrier learning, after independently qualified
single-skill CAL and frozen order experiment. Train only three directed
cyclic source-state pairs; reverse pairs withheld. All arms use identical
actual AB physical history and common motor/L5/SON, identical native lesson
schedule and vocabulary. Persistent decoder query: matched-angle weighted
sum vs antisymmetric wedge vs symmetric sham (optionally common). No
external target, length, or phase in free response. Candidate only."""
import json,time,random,contextlib
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from ..blue_wave17_hypergraph.native_candidate import req,data_sha256,GenerationCase,run_native_generation_probe,TokenizedDialogPair,scoped as source_scope,hasharray
from .wave23_ordered_skills import text,CAL_FORM
from .wave23_ordered_path import scoped as path_scope
from ..blue_wave17_phase_isolation.projection import scoped as phase_scope

def measure(core,code,train,combined,bank,cal,seed,out,*,deadline=None):
    out=Path(out)
    use_phase=bool(getattr(core.spiking_language_loop,'requires_prediction_credit',False) and core.spiking_language_loop.d_features==516)
    phase=lambda:phase_scope('phase_split',seed+291,[])if use_phase else contextlib.nullcontext()
    result=dict(seed=seed,status='preflight',arms={},scope='spiking_only_same_owner_post_ca3_path_carrier_wedge_vs_weighted_and_symmetric',candidate_only=True,phase_projection=use_phase)
    def save():
        t=out.with_suffix('.tmp');t.write_text(json.dumps(result,indent=2,allow_nan=False));t.replace(out)
    # Independently qualify CAL-selected physical rows even if a paraphrase
    # retrieves a different TRAIN row. Exact repeated TRAIN source-state
    # support + actual same-owner CAL success, never a joint answer outcome.
    parent=out.with_name(out.stem.replace('_pair_learning','')+'.json')
    if parent.exists():
        prior=json.loads(parent.read_text());pin=data_sha256(core.export_runtime_state())
        req(prior.get('frozen_pin')==pin,'same parent organism for CAL row qualification')
        hist={}
        for w in prior.get('bank_audit',[]):
            if w.get('repeats',0)<3 or 'sha'not in w:continue
            k=tuple(w['key']);j=int(np.argmax(code.source.posterior(k)))
            hist.setdefault((w['index'],w['sha']),set()).add(j)
        good={r['case_id'] for r in cal['rows']if r['completed_correct']}
        expanded=dict(bank)
        for r in train:
            if r['key']not in good:continue
            k=r['visible'];j=int(np.argmax(code.source.posterior(k)));p=text(k,CAL_FORM)
            with core.evaluation_context():
                with source_scope(core,code,'bound',None,[]):
                    poles=[x.detach().cpu().clone()for x in core.compute_clause_attractor_poles(p)];idx=list(core.last_selected_ca3_pole_indices);rs=list(core.last_selected_ca3_pole_resonances)
            if len(poles)!=1 or len(idx)!=1 or idx[0]<0:continue
            h=hasharray(poles[0].numpy())
            if hist.get((idx[0],h))=={j}:expanded[k]=(poles[0],idx[0],h,float(rs[0])if rs else 1.)
        req(data_sha256(core.export_runtime_state())==pin,'same parent owner after source-only CAL row capture')
        result['strict_bank']=len(bank);result['cal_selected_bank']=len(expanded);bank=expanded
    # Qualified source-state transfer to an existing native skill (not a
    # newly acquired physical address). A strict exact-key bank may cover
    # few pairs; select only an already CAL-verified row in the same source
    # state, with deterministic source-carrier similarity and tie refusal.
    # This is common to every path arm and never depends on joint outcomes.
    certified=dict(bank);states={k:int(np.argmax(code.source.posterior(k)))for k in certified}
    donors={j:[(k,v)for k,v in certified.items()if states[k]==j]for j in range(3)}
    route=[]
    for r in train:
        k=r['visible'];j=int(np.argmax(code.source.posterior(k)))
        if k in bank:continue
        z=code[text(k,CAL_FORM)][0];opts=[]
        for dk,v in donors[j]:
            y=v[0].detach().cpu().numpy().reshape(64).astype(float);opts.append((float(z@y/np.linalg.norm(y)),v[1],dk,v))
        opts.sort(key=lambda t:(-t[0],t[1],t[2]))
        if not opts or (len(opts)>1 and abs(opts[0][0]-opts[1][0])<1e-8 and opts[0][1]!=opts[1][1]):
            route.append(dict(key=k,state=j,status='refused'));continue
        _,_,dk,v=opts[0];bank[k]=v;route.append(dict(key=k,state=j,donor=dk,physical_index=v[1],status='existing_source_state_skill'))
    result['certified_donor_counts']={j:len(v)for j,v in donors.items()};result['source_compatible_bank']=len(bank);result['donor_route']=route
    # A joint result never admits or rejects participation. Only independent
    # CAL-certified single-skill rows and the predetermined source split.
    good=lambda r:all(k in bank for k in r['keys']) and bank[r['keys'][0]][1]!=bank[r['keys'][1]][1]
    pool=[r for r in combined if good(r)]
    offset=1 if seed%3==2 else 2
    result['omitted_pair_offset']=3-offset
    cyclic=lambda r:r['states'][1]==(r['states'][0]+offset)%3
    chosen=[r for r in pool if cyclic(r) and r['keys'][0][2]!=2]
    by_class={a:sorted([r for r in chosen if r['states'][0]==a],key=lambda r:r['key'])for a in range(3)}
    n_equal=min(map(len,by_class.values()))
    chosen=[r for a in range(3)for r in by_class[a][:n_equal]]
    novel=[r for r in pool if not cyclic(r)];general=[r for r in pool if cyclic(r) and r['keys'][0][2]==2]
    result.update(training=[r['key']for r in chosen],held_reverse=[r['key']for r in novel],held_new_context=[r['key']for r in general])
    result['qualified']=len(chosen)>=3 and len({tuple(r['states'])for r in chosen})==3 and len(novel)>=3 and len({tuple(r['states'])for r in novel})==3
    if not result['qualified']:result['status']='source_cal_gate_refused';save();return result
    if deadline and time.time()+360>deadline:result['status']='deadline_not_started';save();return result
    snap=core.export_runtime_state();pin=data_sha256(snap);torch_rng=torch.random.get_rng_state().clone();py_rng=random.getstate();np_rng=np.random.get_state()
    ca3=hasharray(core.dendritic_plateau_readout.w_ca3_attractors.detach().cpu().numpy())
    result.update(before_pin=pin,ca3_pin=ca3,status='running');save()
    def restore():
        core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(torch_rng);random.setstate(py_rng);np.random.set_state(np_rng)
        req(data_sha256(core.export_runtime_state())==pin,'same initial native owner exact rollback')
    try:
        cases=[GenerationCase(r['key'],'train_pair'if r in chosen else 'held_reverse'if r in novel else 'held_context',r['prompt'],(r['expected'],))for r in chosen+novel+general]
        old_correct={r['case_id']for r in cal['rows']if r['completed_correct']}
        # Preserve *every* prior correct CAL skill; failed CAL surfaces do
        # not have a prior skill to retain. Add one fixed unsuccessful per
        # source state as a control, never select by post-training outcomes.
        extra=[]
        for j in range(3):
            avail=sorted((r for r in train if r['key']not in old_correct and int(np.argmax(code.source.posterior(r['visible'])))==j),key=lambda r:r['key'])
            if avail:extra.append(avail[0]['key'])
        test_ids=old_correct|set(extra)
        singles=[GenerationCase(r['key'],'retention_single',text(r['visible'],CAL_FORM),(r['answer'],))for r in train if r['key']in test_ids]
        req(old_correct<=set(c.case_id for c in singles),'every already correct single skill retention tested')
        for mode in ('weighted','wedge','symmetric_sham','walsh_wedge1'):
            if deadline and time.time()+180>deadline:result['status']='deadline_partial';save();break
            restore();tick=int(core.chemistry.tick)
            arm=dict(status='training',weights=[],train_ticks=0);result['arms'][mode]=arm
            # Same exact source-first schedule, no adaptive selection.
            transport=[]
            with phase(),path_scope(core,code,bank,mode,transport):
                for wave in range(2):
                    rng=np.random.default_rng(seed+900+wave)
                    schedule=[chosen[i]for _ in range(4)for i in rng.permutation(len(chosen))]
                    pairs=[TokenizedDialogPair('blue23-observed-pair-path',core.encode_text(r['prompt']),core.encode_text(r['expected']))for r in schedule]
                    rep=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave+4,training_modules=('spiking',))
                    arm['weights'].append({k:v for k,v in rep.items() if isinstance(v,(int,float))and ('delta_norm'in k or 'spiking_updates'in k)})
                    arm['train_ticks']=int(core.chemistry.tick)-tick;save()
            req(all(x['qualified']for x in transport) and bool(transport),'all training pairs used qualified physical input')
            req(hasharray(core.dendritic_plateau_readout.w_ca3_attractors.detach().cpu().numpy())==ca3,'no CA3 write under joint spiking-only training')
            learned=data_sha256(core.export_runtime_state());arm['learned_pin']=learned;arm['train_transport']=transport;save()
            for eval_mode in (mode,):
                tr=[]
                with phase(),path_scope(core,code,bank,eval_mode,tr):
                    post=run_native_generation_probe(core,cases,max_tokens=4,max_physical_ticks=15000,max_seconds=420.,release_adaptation=False)
                req(data_sha256(core.export_runtime_state())==learned,'frozen learned owner joint eval')
                arm.setdefault('joint',{})[eval_mode]=dict(post=post,transport=tr);save()
            with phase(),source_scope(core,code,'bound',None,[]):
                post=run_native_generation_probe(core,singles,max_tokens=3,max_physical_ticks=15000,max_seconds=420.,release_adaptation=False)
            req(data_sha256(core.export_runtime_state())==learned,'same learned owner retention eval')
            old={r['case_id'] for r in cal['rows']if r['completed_correct']};new={r['case_id'] for r in post['rows']if r['completed_correct']}
            arm.update(status='complete',retention=post,retained=len(old&new),old_correct=len(old),lost=sorted(old-new),new_correct=len(new));save()
        if len(result['arms'])>=3 and all(r['status']=='complete'for r in result['arms'].values()):result['status']='complete'
        elif result['status']=='running':result['status']='partial_controls'
    except BaseException as e:result.update(status='failed',error=type(e).__name__+': '+str(e))
    finally:
        restore();result['restored_exact']=True;save()
    return result
