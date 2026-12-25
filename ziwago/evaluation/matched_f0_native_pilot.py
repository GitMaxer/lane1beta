"""Independent equal-budget F0 EOS-off/on trial; no release or mass training."""
from dataclasses import asdict,replace
import math,time,random
import numpy as np
import torch
from ziwago.organism.native_replay_capture import NativeReplayCase,capture_native_replay_split
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe
from ziwago.cortex.trace_frozen_replay import FrozenReplayConfig,fit_frozen_replay,replay_capture_sha256
from ziwago.organism.native_slot_bundle import export_native_bundle,stage_native_bundle,make_native_ablation
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.eos_objective import classify_eos_prefix


def matched_cases_sha256(train,dev):
    return data_sha256({'train':[asdict(c) for c in train],'dev':[asdict(c) for c in dev]})


def _rng():
    return random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None


def _reset(s):
    random.setstate(s[0]);np.random.set_state(s[1]);torch.set_rng_state(s[2])
    if s[3] is not None:torch.cuda.set_rng_state_all(s[3])


def cases_from_compiled(core,corpus,*,expected_records_sha256,train_keys,dev_keys):
    from ziwago.cognition.language.trace_corpus import CompiledCorpus,_record_stream_digest
    if (not isinstance(corpus,CompiledCorpus) or corpus.manifest['tokenizer_sha256']!=core.tokenizer_sha256
        or corpus.manifest['records_sha256']!=expected_records_sha256
        or _record_stream_digest(asdict(r) for r in corpus.records)!=expected_records_sha256):
        raise ValueError('Exact compiled source mismatch')
    corpus.verify_disjoint();source=export_native_bundle(core)['export_sha256']
    def select(keys,split):
        if not isinstance(keys,(tuple,list)) or not keys or len(set(keys))!=len(keys):
            raise ValueError('Unique explicit case keys required')
        table={r.key:r for r in corpus.shard(split)}
        if set(keys)-set(table):raise ValueError('Case outside permitted train/dev split')
        rows=[]
        for k in keys:
            r=table[k]
            if tuple(core.encode_text(r.raw.prompt))!=r.raw.prompt_ids or tuple(core.encode_text(r.response))!=r.teacher.answer_ids:
                raise ValueError('Native tokenizer parity mismatch')
            alts=tuple(r.response if tuple(a)==r.teacher.answer_ids else core.decode_tokens(list(a)) for a in r.teacher.acceptable_ids)
            if any(tuple(core.encode_text(s))!=tuple(a) for s,a in zip(alts,r.teacher.acceptable_ids)):
                raise ValueError('Accepted alternative cannot roundtrip native BPE')
            rows.append(NativeReplayCase(r.key,r.component_id,r.raw.prompt,r.response,alts))
        return tuple(rows)
    with core.evaluation_context():train=select(train_keys,'train');dev=select(dev_keys,'dev')
    if export_native_bundle(core)['export_sha256']!=source:raise RuntimeError('Compiled adapter changed native state')
    if {r.family_id for r in train}&{r.family_id for r in dev}:raise ValueError('Compiled family leakage')
    return train,dev,matched_cases_sha256(train,dev)


def _teacher_dev(core,cases,*,max_ticks,max_seconds,rng):
    if max_ticks<1 or max_seconds<=0:raise TimeoutError('No remaining native teacher budget')
    started=time.monotonic(); ticks=0;rows=[];eos=core.eos_token_id
    for c in cases:
        if time.monotonic()-started>=max_seconds:raise TimeoutError('No partial native teacher report')
        _reset(rng);before=int(core.chemistry.tick)
        with core.evaluation_context():
            answer=tuple(core.encode_text(c.response));alts=tuple(tuple(core.encode_text(a)) for a in c.acceptable_responses)
        _reset(rng)
        score=core.teacher_forced_likelihood(c.prompt,c.response,native_trace_diagnostics=True)
        content=score.get('token_rank_trace',());term=score.get('termination',{})
        physical=score.get('measured_physical_ticks')
        if (score.get('available') is not True or term.get('available') is not True or tuple(t['gold_token_id'] for t in content)!=answer
            or term.get('target_token')!=eos or type(physical) is not int or physical<1 or int(core.chemistry.tick)!=before):
            raise ValueError('Native teacher evidence or rollback mismatch')
        labels=[classify_eos_prefix(answer,alts,i) for i in range(len(answer)+1)];steps=[]
        for i,(r,cl) in enumerate(zip([*content,term],labels)):
            event=r.get('mesh_event_available',r.get('decision_available'));raw=r.get('raw_eos');correct=r.get('correct_top1',r.get('correct'))
            if type(event) is not bool or not isinstance(raw,dict) or raw.get('available') is not event:
                raise ValueError('Missing actual EOS observation')
            nll=r.get('target_nll')
            if event and (type(correct) is not bool or type(nll) not in (float,int) or not math.isfinite(nll)):raise ValueError('Invalid native eventful score')
            steps.append({'position':i,'class':cl,'target':(answer+(eos,))[i],'eventful':event,'correct':correct,'nll':nll,'raw_eos':raw})
        ticks+=physical
        if ticks>max_ticks or time.monotonic()-started>=max_seconds:raise TimeoutError('No partial native teacher report')
        rows.append({'case_id':c.case_id,'steps':steps})
    steps=[x for c in rows for x in c['steps']]
    def cohort(cl):
        a=[t for t in steps if t['class']==cl];f=[t for t in a if t['eventful']]
        return {'total':len(a),'eventful':len(f),'correct':sum(bool(t['correct']) for t in f),
                'eos_top1':sum(t['raw_eos']['winner_token_id']==eos for t in f),
                'mean_nll':sum(t['nll'] for t in f)/len(f) if f else None}
    return {'rows':rows,'continue':cohort(1),'stop':cohort(2),'ambiguous':cohort(0),'physical_ticks':ticks,'seconds':time.monotonic()-started}


def run_matched_f0_native_pilot(core,train_cases,dev_cases,*,expected_cases_sha256,anchor_path,anchor_receipt,
    config=FrozenReplayConfig(max_train_positions=256,max_dev_positions=128),continue_weight=.1,stop_weight=.05,
    max_capture_ticks=65536,max_capture_seconds=300.,max_eval_ticks=100000,max_eval_seconds=600.,max_tokens=32,
    device='cpu',disposable=False,emit=None):
    """Same actual frozen capture, staged no-op/off/on; no reserve or live install."""
    if disposable is not True:raise ValueError('Explicit disposable source required')
    config.validate();emit=emit or (lambda _:None)
    if (config.eos_continue_weight or config.eos_stop_weight
        or any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in (continue_weight,stop_weight))
        or not continue_weight):raise ValueError('Invalid matched EOS comparison')
    if (any(type(x) is not int or x<1 for x in (max_capture_ticks,max_eval_ticks,max_tokens)) or max_tokens>128
        or any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in (max_capture_seconds,max_eval_seconds))):
        raise ValueError('Invalid capture/rollout budget')
    train,dev=tuple(train_cases),tuple(dev_cases)
    if not train or not dev or any(type(c) is not NativeReplayCase or not c.acceptable_responses for c in train+dev):
        raise ValueError('Native cases with complete acceptable responses required')
    if matched_cases_sha256(train,dev)!=expected_cases_sha256:raise ValueError('Matched case inventory digest mismatch')
    if config.max_train_positions//config.epochs<1:raise ValueError('No complete capture allowance')
    source=export_native_bundle(core);rng=_rng();started=time.monotonic()
    def exact():
        if export_native_bundle(core)['export_sha256']!=source['export_sha256']:raise RuntimeError('Paused source/rollback mismatch')
    try:
        with core.evaluation_context():
            if any(len(core.encode_text(a))+1>max_tokens for c in dev for a in c.acceptable_responses):
                raise ValueError('Dev answer+EOS exceeds rollout cap')
        exact();_reset(rng)
        tr,dv,cap=capture_native_replay_split(core,train,dev,anchor_path=anchor_path,anchor_receipt=anchor_receipt,
            max_train_positions=config.max_train_positions//config.epochs,max_dev_positions=config.max_dev_positions,
            max_physical_ticks=max_capture_ticks,max_seconds=max_capture_seconds,disposable=True,verify_destination_support=True)
        exact();digest=replay_capture_sha256(source['original'],tr,dv)
        if digest!=cap['capture_sha256']:raise RuntimeError('Matched capture identity mismatch')
        emit({'stage':'capture_ready','capture_sha256':digest,'physical_ticks':cap['physical_ticks_including_prefill']})
        receipts={};candidates={};metrics={}
        configs={'f0_off':replace(config,eos_diagnostics=True),'f0_on':replace(config,eos_diagnostics=True,eos_continue_weight=continue_weight,eos_stop_weight=stop_weight)}
        for name,cfg in configs.items():
            exact();_reset(rng)
            original,candidate,receipt=fit_frozen_replay(core,tr,dv,anchor_path=anchor_path,anchor_receipt=anchor_receipt,
                      expected_capture_sha256=digest,config=cfg,device=device)
            if original['export_sha256']!=source['export_sha256']:raise RuntimeError('Independent F0 source mismatch')
            exact();receipts[name]=receipt;candidates[name]=candidate;emit({'stage':'fit_complete','arm':name,**receipt})
        if any(receipts['f0_off'][k]!=receipts['f0_on'][k] for k in ('attempted_positions','eventful_positions','updates')):
            raise RuntimeError('Unequal fitted data/update budget')
        gen=tuple(GenerationCase(c.case_id,c.family_id,c.prompt,c.acceptable_responses) for c in dev)
        gen_sha=data_sha256([asdict(c) for c in gen]);ticks=0;eval_started=time.monotonic()
        noop=make_native_ablation(core,source,candidates['f0_off'],[])
        for name,bundle in (('no_op',noop),*candidates.items()):
            exact();_reset(rng)
            with stage_native_bundle(core,source,bundle,disposable=True):
                tf=_teacher_dev(core,dev,max_ticks=max_eval_ticks-ticks,max_seconds=max_eval_seconds-(time.monotonic()-eval_started),rng=rng)
                ticks+=tf['physical_ticks'];_reset(rng)
                free=run_native_generation_probe(core,gen,max_tokens=max_tokens,max_physical_ticks=max_eval_ticks-ticks,
                                             max_seconds=max_eval_seconds-(time.monotonic()-eval_started))
                if free['cases_sha256']!=gen_sha:raise RuntimeError('Generation case identity mismatch')
                ticks+=free['physical_ticks'];_reset(rng)
            exact();metrics[name]={'teacher':tf,'free':free,'rollback_verified':True};emit({'stage':'native_arm_complete','arm':name,**metrics[name]})
        return {'status':'NOT_ACCEPTED','capture':cap,'fit':receipts,'native':metrics,'source_sha256':source['export_sha256'],
                'cases_sha256':expected_cases_sha256,'generation_cases_sha256':gen_sha,'eval_physical_ticks':ticks,
                'total_seconds':time.monotonic()-started,'x':None,'retention_tested':False,'reserve_evaluated':False,'release_permitted':False},candidates
    finally:
        _reset(rng);exact()
