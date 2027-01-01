"""Frontier 03.1: paired read-only geometry from actual native free generation.

Fresh and native A-presented owners, stock vs existing consistent query mode.
No external decoder or answer-driven intervention. Physical eventless reads
are absent, not zero; raw vectors stay private and are never exported.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager,ExitStack
from dataclasses import asdict
from functools import wraps
import hashlib,json,random
from pathlib import Path

import numpy as np
import torch

from tools.probes.frontier_geometry_contract import (distance,token_relation,route_dtw,
    summarize_distances,ordering,opposing_margin_bound)
from tools.probes.native_full_vocab_retention import (Case,digest,check_vocab,source_identity,
    verify_source_identity,observe_rank,verify_recovered_rollout,score_raw_generation,
    GenerationCase,free,LOCAL_ASSET_SHA,data_sha256)
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat,ExternalEvaluationBackupCache
from ziwago.app.data import TokenizedDialogPair

SEED=1885
STAGES=('sdr_bag_reference','raw_prompt','prepared_query','decoder_query','presented_mesh_input','l5','decoder_read')
MODES=('native','consistent')
RECOVERY=1
MAX_TOKENS=2
# Predeclared cases: labels are only used by read-only diagnostics after generation.
PROMPTS=(
('lex.black','The xylophone is painted black. Report its color.','black'),
('lex.white','The xylophone is painted white. Report its color.','white'),
('lex.black.para','A black xylophone stands here. Which color is it?','black'),
('lex.white.para','A white xylophone stands here. Which color is it?','white'),
('role.base','The lantern is black and the basket is white. Which color is the lantern?','black'),
('role.swap','The lantern is white and the basket is black. Which color is the lantern?','white'),
('role.question','The lantern is black and the basket is white. Which color is the basket?','white'),
('role.para','The basket is white and the lantern is black. Which color is the lantern?','black'),
('name.base','Yesterday John gave Paul a book. Who gave the book?','John'),
('name.swap','Yesterday Paul gave John a book. Who gave the book?','Paul'),
('name.passive','Yesterday a book was given to Paul by John. Who gave the book?','John'),
('name.recipient','Yesterday John gave Paul a book. Who received the book?','Paul'),
('near.base','John wears black and Jon wears white. Which color does John wear?','black'),
('near.question','John wears black and Jon wears white. Which color does Jon wear?','white'),
('neg.yes','John gave Paul a book. Did John give Paul a book?','yes'),
('neg.no','John did not give Paul a book. Did John give Paul a book?','no'),
)
PAIRS=(
('lex_color','different','lex.black','lex.white'),
('lex_black_para','same','lex.black','lex.black.para'),
('lex_white_para','same','lex.white','lex.white.para'),
('role_assignment','different','role.base','role.swap'),
('role_question','different','role.base','role.question'),
('role_paraphrase','same','role.base','role.para'),
('name_assignment','different','name.base','name.swap'),
('name_recipient','different','name.base','name.recipient'),
('name_paraphrase','same','name.base','name.passive'),
('near_identity','different','near.base','near.question'),
('negation','different','neg.yes','neg.no'),
)
TRIPLETS=(('lex.black','lex_black_para','lex_color'),('role.base','role_paraphrase','role_assignment'),
          ('role.question','role_paraphrase','role_question'),('name.base','name_paraphrase','name_assignment'),
          ('name.recipient','name_paraphrase','name_recipient'))


def emit(stage,**fields):print('FRONTIER031 '+json.dumps({'stage':stage,**fields},sort_keys=True,allow_nan=False),flush=True)


def require(ok,message):
    if not ok:raise RuntimeError('FAIL CLOSED: '+message)


@contextmanager
def hook(obj,name,fn):
    had=name in vars(obj);old=vars(obj).get(name);setattr(obj,name,fn)
    try:yield
    finally:
        if had:setattr(obj,name,old)
        else:delattr(obj,name)


def vector(t):
    require(isinstance(t,torch.Tensor) and t.numel()>0 and t.numel()<=65536 and bool(torch.isfinite(t).all()),
            'invalid actual geometry vector')
    return tuple(t.detach().cpu().double().flatten().tolist())


def case(core,key,prompt,answer,split='probe'):
    ids=core.encode_text(answer)
    require(len(ids)==1,'fixed answer must be a singleton BPE: '+key)
    return Case(key,'geometry',split,'semantic',prompt,ids[0],answer,key,-1,-1)


def capture(core,c,ids,cache,mode):
    """Use the real free route, first actual decoder call, original receipt verifier."""
    origin=digest(core);start=int(core.chemistry.tick);states={};meta={};prep_calls=0;first_calls=0
    projector_pin=data_sha256(core.spiking_language_loop.w_projector)
    original_prep=core._prepare_language_query
    original_distribution=core._language_token_distribution

    @wraps(original_prep)
    def prep(prompt,q_raw,*args,**kw):
        nonlocal prep_calls
        prep_calls+=1
        require(prep_calls==1 and prompt==c.prompt and kw.get('query_preparation_mode','native')==mode,
                'unexpected real query preparation route')
        states['raw_prompt']=vector(q_raw)
        result=original_prep(prompt,q_raw,*args,**kw)
        q,poles,out=result
        states['prepared_query']=vector(q)
        meta['poles']=len(poles)
        meta['ca3_pole_indices']=list(getattr(core,'last_selected_ca3_pole_indices',()))
        meta['ca3_resonance']=float(core.last_ca3_top1_resonance)
        return result

    @wraps(original_distribution)
    def distribution(*args,**kw):
        nonlocal first_calls
        q=args[0] if args else kw['q_vec'];prefix=list(args[1] if len(args)>1 else kw['prefix'])
        pos=args[2] if len(args)>2 else kw['pos']
        result=original_distribution(*args,**kw)
        if pos==0:
            first_calls+=1
            require(first_calls==1 and not prefix and prep_calls==1,'not first native free decision')
            tokens,logits,out,l5=result
            require(tokens==list(ids),'reduced or reordered Mesh vocabulary')
            states['decoder_query']=vector(q)
            states['presented_mesh_input']=vector(out.presented_input)
            states['l5']=vector(l5)
            loop=core.spiking_language_loop;event=bool(loop.last_spike_nonzero)
            require(data_sha256(loop.w_projector)==projector_pin,'observed decoder projector changed during evaluation')
            read=loop.decoder_input(loop.last_features)
            if event:
                require(torch.allclose((read.to(loop.w_projector)@loop.w_projector),logits,atol=2e-6,rtol=2e-6),
                        'actual decoder parity mismatch')
                require(float(read.norm())>0,'eventful decoder read has zero direction')
                states['decoder_read']=vector(read)
            else:states['decoder_read']=None
            route=[];sums=[];event_ticks=[];zone_ids=[]
            for f in out.zone_event_frames:
                r=vector(f.zone_weights);total=sum(r)
                require(all(x>=0 for x in r),'invalid negative route weights')
                sums.append(total)
                route.append(tuple(x/total for x in r) if total>0 else None)
                zone_ids.append(list(f.active_zone_ids))
                mask=loop._final_zonal_source_mask(f)
                event_ticks.append(bool(mask.any()) if isinstance(mask,torch.Tensor) else None)
            meta.update(eventful=event,route=None if any(r is None for r in route) else tuple(route),
                        route_sums=sums,active_zone_ids=zone_ids,zonal_event_ticks=event_ticks,
                        frame_ticks=[int(f.tick_id) for f in out.zone_event_frames])
        return result

    reference=GenerationCase(c.key,c.pair,c.prompt,(c.color,))
    with core.evaluation_context(external_backup_cache=cache):
        with ExitStack() as stack:
            stack.enter_context(hook(core,'_prepare_language_query',prep))
            stack.enter_context(hook(core,'_language_token_distribution',distribution))
            ranks,receipts=stack.enter_context(observe_rank(core,c,ids,RECOVERY))
            gen=core.pure_neural_generate_response(c.prompt,max_tokens=MAX_TOKENS,use_ngrams=False,
                beam_width=1,branch_factor=1,mesh_recovery_extra_windows=RECOVERY,
                release_adaptation=True,query_preparation_mode=mode)
        end=int(core.chemistry.tick)
        verified=verify_recovered_rollout(core,reference,gen,receipts,start_tick=start,end_tick=end,
                                  max_tokens=MAX_TOKENS,recovery=RECOVERY,release=True)
        raw=score_raw_generation(reference,gen,eos_token_id=core.eos_token_id,physical_ticks=end-start,
                             max_tokens=MAX_TOKENS,expected_vocab_count=len(ids))
        require(prep_calls==first_calls==1 and len(ranks)==len(receipts) and ranks
                and ranks[0]['eventful'] is meta['eventful']
                and receipts[0]['frame_ticks']==meta['frame_ticks']
                and gen.get('query_preparation_mode')==mode,'capture and native generation receipts disagree')
        # Encoder reference evaluated only AFTER the free generation, inside
        # the same readonly transaction. This is a bag diagnostic, never a cue.
        tok=tuple(core.encode_text(c.prompt)); require(bool(tok),'empty real prompt encoding')
        sdr=torch.stack([core.vsa_encoder.encode_token_id(t).detach().cpu().double().flatten() for t in tok]).sum(0)
        states['sdr_bag_reference']=vector(sdr)
        actual=raw['decision_ids']
        record=dict(key=c.key,target=int(c.target),token_ids=tok,layers=states,meta=meta,
                    output=core.decode_tokens(actual),decision_ids=tuple(actual),first_rank=ranks[0],
                    exact_eos=actual==[c.target,core.eos_token_id] and raw['learned_eos'] and not raw['eventless_decisions'],
                    first_correct=bool(actual and actual[0]==c.target),physical_ticks=end-start,
                    eventless_decisions=raw['eventless_decisions'],first_physical_frames=receipts[0]['physical_frame_ticks'],
                    recovery=verified.get('recovery_extra_windows_used'))
    require(digest(core)==origin and int(core.chemistry.tick)==start,'native observation altered owner')
    require(set(states)==set(STAGES),'incomplete native stage capture')
    return record


def pair_rows(core, records, spec, triplets):
    rows=[];by={}
    for key,kind,left,right in spec:
        a,b=records[left],records[right]
        require((a['target']==b['target'])==(kind=='same'),'fixed semantic pair/target mismatch')
        layers={s:distance(a['layers'][s],b['layers'][s]) for s in STAGES}
        bound=None
        if kind=='different':
            W=core.spiking_language_loop.w_projector;idx=core.spiking_language_loop.token_to_col
            bound=opposing_margin_bound(a['layers']['decoder_read'],b['layers']['decoder_read'],
                         vector(W[:,idx[a['target']]]),vector(W[:,idx[b['target']]]))
        row=dict(pair=key,kind=kind,left=left,right=right,bpe=token_relation(a['token_ids'],b['token_ids']),
            layers={s:asdict(v) for s,v in layers.items()},route_dtw=route_dtw(a['meta']['route'],b['meta']['route']),
            same_ca3_pole_indices=(a['meta']['ca3_pole_indices']==b['meta']['ca3_pole_indices']
                if a['meta']['ca3_pole_indices'] and b['meta']['ca3_pole_indices'] else None),
            events=[a['meta']['eventful'],b['meta']['eventful']],opposing_margin_bound=bound)
        rows.append(row);by[key]=layers
    matched={name:{s:ordering(by[same][s],by[diff][s]) for s in STAGES} for name,same,diff in triplets}
    return rows,matched


def panel(core,cases,ids,mode,state,spec=PAIRS,triplets=TRIPLETS):
    origin=digest(core);records={};scope=state+'/'+mode
    with ExternalEvaluationBackupCache() as cache:
        for c in cases:
            record=capture(core,c,ids,cache,mode);records[c.key]=record
            emit('case',scope=scope,key=c.key,prompt=c.prompt,target=c.color,target_id=c.target,
                 bpe_length=len(record['token_ids']),output=record['output'],decision_ids=record['decision_ids'],
                 exact_eos=record['exact_eos'],first_correct=record['first_correct'],physical_ticks=record['physical_ticks'],
                 first_rank=record['first_rank'],eventless_decisions=record['eventless_decisions'],
                 first_physical_frames=record['first_physical_frames'],
                 **{k:v for k,v in record['meta'].items() if k!='route'},
                 stage_norms={s:None if v is None else float(np.linalg.norm(v)) for s,v in record['layers'].items()})
        # Two predeclared repeat controls, same owner/mode, including exact raw decisions.
        for c in (cases[0],cases[min(4,len(cases)-1)]):
            again=capture(core,c,ids,cache,mode);before=records[c.key]
            require(again==before,'same-owner/mode raw geometry repeat differed: '+c.key)
            emit('repeat',scope=scope,key=c.key,exact=True)
    require(digest(core)==origin,'panel changed actual native owner')
    rows,matched=pair_rows(core,records,spec,triplets)
    for row in rows:emit('pair',scope=scope,**row)
    emit('panel',scope=scope,counts=dict(cases=len(cases),first_correct=sum(r['first_correct'] for r in records.values()),
                   exact_eos=sum(r['exact_eos'] for r in records.values()),eventful_first=sum(r['meta']['eventful'] for r in records.values())),
         layer_summary=summarize_distances(rows,STAGES),matched_ordering=matched,exact_restore=True,full_vocab=len(ids))
    return records


def train_cases(core):
    cases=[]
    for i,objects in enumerate((('xylophone','kaleidoscope'),('telescope','accordion'))):
        split='train' if i==0 else 'heldout'
        for j,obj in enumerate(objects):
            for color in ('black','white'):
                prompt=f'The {obj} is painted {color}. Report its color.' if j==0 else f'A {color} {obj} sits here. Name its color.'
                c=case(core,f'A-{split}-{j}-{color}',prompt,color,split)
                cases.append(Case(c.key,'A',split,'lexical',c.prompt,c.target,c.color,c.key,-1,-1))
    return cases


def pair(core,c):
    require(c.split=='train','nontrain lesson forbidden')
    return TokenizedDialogPair('frontier023/'+c.key,core.encode_text(c.prompt),[c.target])


def train_wave(core,rows,index):
    original=core.life.cfg.language_full_window;core.life.cfg.language_full_window=True
    try:return core.train_wave_with_neuromodulator_reward(rows,wave_idx=index,training_modules=('spiking','dendritic','hippocampus'))
    finally:core.life.cfg.language_full_window=original


def acquisition(core,cases,ids,tag):
    origin=digest(core);rows=[]
    with ExternalEvaluationBackupCache() as cache:
        for c in cases:
            r=free(core,c,ids,cache,recovery=1,release=True,max_tokens=3);rows.append(r)
            emit('acquisition_case',state=tag,key=c.key,exact=r['exact_eos'],output=core.decode_tokens(r['decision_ids']),
                 eventless=r['eventless_decisions'],physical_ticks=r['physical_ticks'])
    require(digest(core)==origin,'A evaluation altered owner')
    return rows


def run(assets):
    for filename,expected in LOCAL_ASSET_SHA.items():
        p=assets/'data'/'gpt2'/filename
        require(p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==expected,'wrong public BPE asset')
    identity=source_identity();require(identity['source_checkout_sha'] is not None and identity['source_checkout_tracked_dirty'] is False,'source checkout not clean')
    emit('start',source=identity,seed=SEED,shape=[4,256],speech_representation='coincidence',vocab=50257,
         modes=MODES,states=['fresh','post_A_presentations'],probe_cases=len(PROMPTS),pair_count=len(PAIRS),
         max_tokens=MAX_TOKENS,recovery=RECOVERY)
    core=Flat(root=assets,workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),
              speech_representation='coincidence',collect_telemetry=False)
    try:
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);check_vocab(core,ids)
        # Encoding fixed labels is not a teaching operation. All panel states
        # are pinned only after the finite address/identity preflight.
        cases=[case(core,*v) for v in PROMPTS];A=train_cases(core)
        require(len({tuple(core.encode_text(c.prompt)) for c in cases})==len(cases),'duplicate fixed prompt IDs')
        initial=acquisition(core,A,ids,'fresh')
        def mode_panel(tag):
            orig=digest(core)
            stock=panel(core,cases,ids,'native',tag)
            ordered=panel(core,cases,ids,'consistent',tag)
            require(digest(core)==orig,'mode intervention did not restore identical owner')
            for c in cases:
                a,b=stock[c.key],ordered[c.key]
                require(a['layers']['raw_prompt']==b['layers']['raw_prompt'] and a['token_ids']==b['token_ids'],
                        'query mode changed raw input encoding before intervention')
                emit('mode_delta',state=tag,key=c.key,poles=[a['meta']['poles'],b['meta']['poles']],
                     old_event=a['meta']['eventful'],new_event=b['meta']['eventful'],old_output=a['output'],new_output=b['output'],
                     layers={s:asdict(distance(a['layers'][s],b['layers'][s])) for s in STAGES},same_origin=True)
            return stock,ordered
        fresh=mode_panel('fresh')
        A_train=[c for c in A if c.split=='train']
        for wi in range(1,4):
            schedule=[]
            for repetition in range(3):
                for j in range(2):
                    two=A_train[2*j:2*j+2];reverse=((wi-1)*3+repetition+j)%2==1
                    schedule.extend(two[::-1] if reverse else two)
            require(len(schedule)==12,'fixed A schedule mismatch')
            tick=int(core.chemistry.tick);r=train_wave(core,[pair(core,c) for c in schedule],wi)
            emit('A_train',wave=wi,pairs=12,ticks=int(core.chemistry.tick)-tick,
                 mesh_updates=r['spiking_token_updates'],dendritic_updates=r['readout_token_updates'])
        trained=acquisition(core,A,ids,'post_A_presentations')
        correct=sum(r['exact_eos'] for r in trained)
        held=[c.key for c,r,i in zip(A,trained,initial) if c.split=='heldout' and r['exact_eos'] and not i['exact_eos']]
        emit('A_gate',exact=correct,total=len(A),new_heldout=held,qualified=correct==8 and bool(held))
        post=mode_panel('post_A_presentations')
        for mode,old,new in zip(MODES,fresh,post):
            for c in cases:
                a,b=old[c.key],new[c.key]
                emit('state_delta',mode=mode,key=c.key,old_event=a['meta']['eventful'],new_event=b['meta']['eventful'],
                     layers={s:asdict(distance(a['layers'][s],b['layers'][s])) for s in STAGES})
        check_vocab(core,ids);verify_source_identity(identity,source_identity())
        emit('summary',status='actual_native_geometry_complete',panels=4,case_runs=64,repeats=8,
             native_A_presentations=36,A_gate_qualified=correct==8 and bool(held),seed_count=1,
             source_main='7a30b5f6a17fd754ae465d53cf2972f32e7eccf7',no_install=True,raw_vectors_published=False)
    finally:core.close()


def fixture():
    from nightlab_native_fixtures import owner,WORDS,VOCAB
    core=owner(761)
    try:
        core.spiking_language_loop.learning_enabled=True;core.learning_enabled=True;core.life.learning_enabled=True
        ids=list(range(VOCAB));c=case(core,'seam','alpha gives beta query agent','alpha','train')
        train_wave(core,[pair(core,c)]*2,1)
        cases=[c,case(core,'seam.swap','beta gives alpha query agent','beta')]
        for mode in MODES:
            panel(core,cases,ids,mode,'fixture',spec=(('seam_swap','different','seam','seam.swap'),),triplets=())
        emit('fixture_result',status='native_observation_qualified',vocab=VOCAB,exact_restore=True,scope='not_full_BPE_or_retention')
    finally:core.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--assets',type=Path);mode.add_argument('--fixture',action='store_true');args=p.parse_args()
    torch.set_num_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    fixture() if args.fixture else run(args.assets)
