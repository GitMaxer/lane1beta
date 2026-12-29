"""Frontier 03.2: frozen native same-owner interventions, no runtime install.

Uses the independently verified 03.1 free-route capture/receipt verifier.
The intervention receives only prompt, actual selected poles, and the stock
query. Labels are confined to post-generation observation and native A lessons.
"""
from __future__ import annotations
import argparse,hashlib,json,random,re
from contextlib import contextmanager,ExitStack
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from tools.probes.frontier_geometry_native import (
    Flat,ExternalEvaluationBackupCache,capture,case,hook,vector,require,
    train_cases,pair,train_wave,pair_rows,PROMPTS,PAIRS,TRIPLETS,STAGES)
from tools.probes.frontier_geometry_contract import distance,summarize_distances
from tools.probes.frontier_role_index_contract import (
    ARMS,GAIN,terminal_question,trace,decoder_blend,prepare_blends)
from tools.probes.native_full_vocab_retention import (
    LOCAL_ASSET_SHA,digest,check_vocab,source_identity,verify_source_identity,free)

PRIMARY_SEED=1885
VALIDATION_SEED=1886
SCOPE_ARMS=ARMS
TARGET_PAIRS=('role_question','near_identity')
HELDOUT_TARGETS=('held_role_question','held_near_identity')
MIN_RELATIVE_SEPARATION=.05
BASE_MAIN='7a30b5f6a17fd754ae465d53cf2972f32e7eccf7'
VALIDATION_PROMPTS=tuple(x for x in PROMPTS if x[0] in ('role.base','role.swap','role.question','role.para','near.base','near.question'))+(
('held.role.base','The violin is black and the teapot is white. Which color is the violin?','black'),
('held.role.swap','The violin is white and the teapot is black. Which color is the violin?','white'),
('held.role.question','The violin is black and the teapot is white. Which color is the teapot?','white'),
('held.role.para','The teapot is white and the violin is black. Which color is the violin?','black'),
('held.near.base','Mark wears black and Marc wears white. Which color does Mark wear?','black'),
('held.near.question','Mark wears black and Marc wears white. Which color does Marc wear?','white'),
)
VALIDATION_PAIRS=tuple(x for x in PAIRS if x[0] in ('role_assignment','role_question','role_paraphrase','near_identity'))+(
('held_role_assignment','different','held.role.base','held.role.swap'),
('held_role_question','different','held.role.base','held.role.question'),
('held_role_paraphrase','same','held.role.base','held.role.para'),
('held_near_identity','different','held.near.base','held.near.question'),
)
VALIDATION_TRIPLETS=(('role.base','role_paraphrase','role_assignment'),('role.question','role_paraphrase','role_question'),
 ('held.role.base','held_role_paraphrase','held_role_assignment'),('held.role.question','held_role_paraphrase','held_role_question'))


def emit(stage,**fields):print('FRONTIER032 '+json.dumps({'stage':stage,**fields},sort_keys=True,allow_nan=False),flush=True)


def tensor_like(v,like):return torch.tensor(v,dtype=like.dtype,device=like.device)


@contextmanager
def intervention(core,prompt,arm):
    """One exact native selection and aggregation, with explicitly scoped hook.

    No target argument, no external decoder, no learned weight changes. Early
    arm changes selected vectors *after* CA3 retrieval, not CA3 matching.
    Stored raw vectors are internal comparators used only before logging.
    """
    require(arm in ARMS,'unknown intervention arm')
    select=core.compute_clause_attractor_poles;pool=core._decoder_query
    receipt={};question=None

    def select_hook(text,*args,**kw):
        nonlocal question
        require(not receipt and text==prompt,'unexpected native selection call')
        poles=select(text,*args,**kw);before=tuple(vector(p) for p in poles)
        tick=int(core.chemistry.tick)
        suffix=terminal_question(prompt);qids=()
        if len(poles)>1 and suffix is not None and arm in ('query','joint','early_query'):
            qids=tuple(core.encode_text(suffix));require(bool(qids),'unencodable terminal cue')
            question=trace(tuple(vector(core.get_vec64(t)) for t in qids))
        adjusted=prepare_blends(before,question,arm)
        out=[tensor_like(x.vector,p) if x.applied else p for x,p in zip(adjusted,poles)]
        require(int(core.chemistry.tick)==tick,'question trace advanced native clock')
        receipt.update(native_poles=before,presented_poles=tuple(vector(p) for p in out),
                        pole_indices=tuple(getattr(core,'last_selected_ca3_pole_indices',())),
                        question_count=len(qids),question_available=suffix is not None,
                        early=[{k:v for k,v in asdict(x).items() if k!='vector'} for x in adjusted])
        return out

    def pool_hook(q,poles):
        require('native_poles' in receipt and 'chosen' not in receipt,'unexpected native aggregation call')
        tick=int(core.chemistry.tick);base=pool(q,poles);base_v=vector(base)
        seen=tuple(vector(p) for p in poles)
        # Stock single-pole query preparation can have a native contrast
        # transformation. Preserve it exactly; multipole route must agree.
        require(len(seen)==len(receipt['native_poles']),'native pole count changed')
        if len(seen)>1:require(seen==receipt['presented_poles'],'multipole provenance changed')
        result=decoder_blend(base_v,seen,question,arm)
        chosen=tensor_like(result.vector,base) if result.applied else base
        require(int(core.chemistry.tick)==tick,'aggregation advanced native clock')
        receipt.update(base=base_v,chosen=vector(chosen),late={k:v for k,v in asdict(result).items() if k!='vector'})
        return chosen

    with ExitStack() as stack:
        stack.enter_context(hook(core,'compute_clause_attractor_poles',select_hook))
        stack.enter_context(hook(core,'_decoder_query',pool_hook))
        yield receipt
    require('chosen' in receipt and 'native_poles' in receipt,'native causal seams not observed')


def public_receipt(r):
    return dict(poles=len(r['native_poles']),native_pole_indices=r['pole_indices'],
                question_count=r['question_count'],question_available=r['question_available'],
                early=r['early'],late=r['late'],
                early_applied=any(x['applied'] for x in r['early']),late_applied=r['late']['applied'],
                early_pole_deltas=[asdict(distance(a,b)) for a,b in zip(r['native_poles'],r['presented_poles'])],
                late_query_delta=asdict(distance(r['base'],r['chosen'])))


def probe(core,c,ids,cache,arm):
    with intervention(core,c.prompt,arm) as ir:
        record=capture(core,c,ids,cache,'native')
    require(record['layers']['decoder_query']==ir['chosen'],'actual first decoder did not receive intervention query')
    require(tuple(record['meta']['ca3_pole_indices'])==ir['pole_indices'] and record['meta']['poles']==len(ir['native_poles']),
            'native selection telemetry disagrees with hook')
    return record,ir


def a_control(core,c,ids,cache,arm):
    origin=digest(core)
    with intervention(core,c.prompt,arm) as ir:
        raw=free(core,c,ids,cache,recovery=1,release=True,max_tokens=3)
    require(digest(core)==origin,'A retention free call altered owner')
    r=dict(key=c.key,exact=raw['exact_eos'],first_correct=raw['first_correct'],output=core.decode_tokens(raw['decision_ids']),
           decision_ids=raw['decision_ids'],eventless=raw['eventless_decisions'],physical_ticks=raw['physical_ticks'],
           first_rank=raw['full_rank'][0],intervention=public_receipt(ir))
    return r,ir


def acquire(core,cases,ids,phase,arm,stock=None):
    origin=digest(core);rows={}
    with ExternalEvaluationBackupCache() as cache:
        for c in cases:
            r,ir=a_control(core,c,ids,cache,arm);rows[c.key]=(r,ir)
            if stock is not None:
                sr,si=stock[c.key]
                require(si['native_poles']==ir['native_poles'] and si['pole_indices']==ir['pole_indices'],'A comparison changed actual selection')
                # No-op arms on a given row must produce the exact raw decision,
                # physical time, rank and prepared aggregate. No simulated A pass.
                if not r['intervention']['early_applied'] and not r['intervention']['late_applied']:
                    require(ir['chosen']==si['chosen'] and all(r[k]==sr[k] for k in ('decision_ids','exact','physical_ticks','eventless','first_rank')),
                        'inactive A intervention was not exact')
            emit('A_case',phase=phase,arm=arm,**r)
    require(digest(core)==origin,'acquisition panel changed owner')
    emit('A_panel',phase=phase,arm=arm,exact=sum(r['exact'] for r,_ in rows.values()),total=len(rows),
         eventless=sum(r['eventless'] for r,_ in rows.values()),exact_restore=True)
    return rows


def geometry_panel(core,cases,ids,arm,stock,spec,triplets,label):
    origin=digest(core);records={};receipts={};scope=label+'/'+arm
    with ExternalEvaluationBackupCache() as cache:
        for c in cases:
            r,ir=probe(core,c,ids,cache,arm);records[c.key]=r;receipts[c.key]=ir
            same_origin_delta=None
            if stock is not None:
                sr,si=stock[0][c.key],stock[1][c.key]
                require(si['native_poles']==ir['native_poles'] and si['pole_indices']==ir['pole_indices'],
                        'arm altered the actual native CA3 selection')
                require(sr['layers']['raw_prompt']==r['layers']['raw_prompt'] and sr['token_ids']==r['token_ids'],
                        'arm changed sensory prompt before selection')
                if arm!='early_query':require(sr['layers']['prepared_query']==r['layers']['prepared_query'],
                                              'late-only arm changed native prepared input')
                if not any(x['applied'] for x in ir['early']) and not ir['late']['applied']:
                    require(r==sr,'inactive intervention differs from native actual free route')
                same_origin_delta={s:asdict(distance(sr['layers'][s],r['layers'][s])) for s in STAGES}
            emit('case',scope=scope,key=c.key,prompt=c.prompt,target=c.color,target_id=c.target,
                 output=r['output'],decision_ids=r['decision_ids'],first_rank=r['first_rank'],
                 eventful=r['meta']['eventful'],eventless_decisions=r['eventless_decisions'],physical_ticks=r['physical_ticks'],
                 first_physical_frames=r['first_physical_frames'],frame_ticks=r['meta']['frame_ticks'],
                 exact_eos=r['exact_eos'],first_correct=r['first_correct'],intervention=public_receipt(ir),
                 stage_norms={s:None if v is None else float(np.linalg.norm(v)) for s,v in r['layers'].items()},
                 stock_delta=same_origin_delta,selection_same_as_stock=None if stock is None else True)
        sentinels=[cases[0],cases[min(4,len(cases)-1)]]
        for c in sentinels:
            r,ir=probe(core,c,ids,cache,arm)
            require(r==records[c.key] and ir==receipts[c.key],'same-owner intervention repeat mismatch')
            emit('repeat',scope=scope,key=c.key,exact=True)
    require(digest(core)==origin,'arm changed actual owner')
    pairs,matched=pair_rows(core,records,spec,triplets)
    for r in pairs:emit('pair',scope=scope,**r)
    counts=dict(cases=len(records),first_correct=sum(x['first_correct'] for x in records.values()),
        exact_eos=sum(x['exact_eos'] for x in records.values()),eventful_first=sum(x['meta']['eventful'] for x in records.values()),
        active_early=sum(any(y['applied'] for y in ir['early']) for ir in receipts.values()),
        active_late=sum(ir['late']['applied'] for ir in receipts.values()))
    summary=dict(counts=counts,layers=summarize_distances(pairs,STAGES),matched_ordering=matched,
                 exact_restore=True,full_vocab=len(ids))
    emit('panel',scope=scope,**summary)
    return records,receipts,pairs,summary


def assess(stock,candidate,A,arm,target_keys,gate):
    sr,_,sp,ss=stock;cr,_,cp,cs=candidate
    s={p['pair']:p for p in sp};c={p['pair']:p for p in cp};contrast={}
    for k in target_keys:
        before=s[k];after=c[k];d=after['layers']['decoder_read'];b=after['opposing_margin_bound']
        contrast[k]=dict(stock_exact_collision=before['layers']['decoder_read']['exact'] is True,
            eventful=d['available'],read_distance=d['relative_l2'],distinct=d['available'] and d['exact'] is False,
            practical=d['relative_l2'] is not None and d['relative_l2']>=MIN_RELATIVE_SEPARATION,
            opposing_positive=b['available'] and b['minimum']>0,
            exact_both=cr[after['left']]['exact_eos'] and cr[after['right']]['exact_eos'])
    stock_order=sum(v['decoder_read']['ordered'] is True for v in ss['matched_ordering'].values())
    new_order=sum(v['decoder_read']['ordered'] is True for v in cs['matched_ordering'].values())
    controls=dict(A_qualified=gate,A_exact=sum(r['exact'] for r,_ in A.values()),A_total=len(A),
        complete_events=cs['counts']['eventful_first']==len(cr),no_correct_regression=all(not sr[k]['exact_eos'] or cr[k]['exact_eos'] for k in sr),
        strict_order_before=stock_order,strict_order_after=new_order,strict_order_total=len(cs['matched_ordering']),
        exact_before=ss['counts']['exact_eos'],exact_after=cs['counts']['exact_eos'])
    passed=bool(arm!='stock' and gate and controls['A_exact']==controls['A_total']==8 and controls['complete_events']
        and controls['no_correct_regression'] and new_order>stock_order and all(v['practical'] and v['opposing_positive'] and v['exact_both'] for v in contrast.values()))
    emit('candidate_gate',arm=arm,controls=controls,contrasts=contrast,local_gate=passed,install_authorized=False)
    return passed


def run(assets,label):
    for filename,expected in LOCAL_ASSET_SHA.items():
        p=assets/'data'/'gpt2'/filename
        require(p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==expected,'wrong public BPE asset')
    identity=source_identity();require(identity['source_checkout_sha'] is not None and identity['source_checkout_tracked_dirty'] is False,'source checkout not clean')
    primary=label=='primary';seed=PRIMARY_SEED if primary else VALIDATION_SEED
    prompts,spec,triplets=(PROMPTS,PAIRS,TRIPLETS) if primary else (VALIDATION_PROMPTS,VALIDATION_PAIRS,VALIDATION_TRIPLETS)
    focus=TARGET_PAIRS if primary else TARGET_PAIRS+HELDOUT_TARGETS
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    emit('start',label=label,seed=seed,shape=[4,256],speech_representation='coincidence',vocab=50257,
        arms=ARMS,gain=GAIN,cases=len(prompts),pair_count=len(spec),matched_count=len(triplets),
        min_relative_separation=MIN_RELATIVE_SEPARATION,pinned_main=BASE_MAIN,source=identity)
    core=Flat(root=assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),
        speech_representation='coincidence',collect_telemetry=False)
    try:
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);check_vocab(core,ids)
        cases=[case(core,*v) for v in prompts];A=train_cases(core)
        require(len({tuple(core.encode_text(c.prompt)) for c in cases})==len(cases),'duplicate fixed prompt IDs')
        before=acquire(core,A,ids,'fresh','stock')
        A_train=[c for c in A if c.split=='train']
        for wi in range(1,4):
            schedule=[]
            for repetition in range(3):
                for j in range(2):
                    two=A_train[2*j:2*j+2];reverse=((wi-1)*3+repetition+j)%2==1
                    schedule.extend(two[::-1] if reverse else two)
            require(len(schedule)==12,'fixed schedule mismatch')
            tick=int(core.chemistry.tick);r=train_wave(core,[pair(core,c) for c in schedule],wi)
            emit('A_train',wave=wi,pairs=12,ticks=int(core.chemistry.tick)-tick,
                 mesh_updates=r['spiking_token_updates'],dendritic_updates=r['readout_token_updates'])
        owner=digest(core)
        stockA=acquire(core,A,ids,'post_A','stock');correct=sum(r['exact'] for r,_ in stockA.values())
        new_held=[c.key for c in A if c.split=='heldout' and stockA[c.key][0]['exact'] and not before[c.key][0]['exact']]
        gate=correct==8 and bool(new_held)
        emit('A_gate',total=8,exact=correct,new_heldout=new_held,qualified=gate)
        stock=geometry_panel(core,cases,ids,'stock',None,spec,triplets,label)
        if primary:
            p={x['pair']:x for x in stock[2]};reproduced=all(p[k]['layers']['decoder_read']['exact'] is True for k in TARGET_PAIRS)
        else:reproduced=None
        emit('baseline_reproduction',label=label,exact_prior_pair_collisions=reproduced,
             stock_collision_pairs=[r['pair'] for r in stock[2] if r['kind']=='different' and r['layers']['decoder_read']['exact'] is True])
        local={}
        for arm in ARMS[1:]:
            ret=acquire(core,A,ids,'post_A',arm,stockA)
            candidate=geometry_panel(core,cases,ids,arm,(stock[0],stock[1]),spec,triplets,label)
            require(digest(core)==owner,'candidate did not restore same post-A owner')
            local[arm]=assess(stock,candidate,ret,arm,focus,gate)
        check_vocab(core,ids);verify_source_identity(identity,source_identity())
        emit('summary',label=label,seed=seed,status='actual_native_role_index_complete',arms=len(ARMS),
             cases=len(cases)*len(ARMS),pairs=len(spec)*len(ARMS),repeats=2*len(ARMS),A_controls=8*(1+len(ARMS)),
             A_gate=gate,local_gates=local,prior_collisions_reproduced=reproduced,
             exact_restore=True,source_main=BASE_MAIN,no_install=True,raw_vectors_published=False)
    finally:core.close()


def fixture():
    # Genuine tiny native owner: distinct stand-in IDs, not real BPE.
    # The fixture does not falsify selection to force two poles. If native
    # learning yields only one, the full experiment is what tests active arms.
    from nightlab_native_fixtures import owner,WORDS,VOCAB
    core=owner(761)
    try:
        words={k:v for k,v in WORDS.items() if v not in (5,6,7)}|{'and':5,'.':6,'?':7}
        core.encode_text=lambda text:[words[w] for w in re.findall(r'\w+|[.?!;]',text.lower())]
        core._id_to_token_raw.update({5:' and',6:'.',7:'?'})
        core.spiking_language_loop.learning_enabled=True;core.learning_enabled=True;core.life.learning_enabled=True
        a=case(core,'seam.a','alpha gives beta','alpha','train');b=case(core,'seam.b','gamma shows delta','gamma','train')
        for i in range(1,4):train_wave(core,[pair(core,a),pair(core,b)]*3,i)
        c=case(core,'seam.multi','alpha gives beta and gamma shows delta. query alpha?','alpha')
        ids=list(range(VOCAB));origin=digest(core)
        with ExternalEvaluationBackupCache() as cache:
            first,si=probe(core,c,ids,cache,'stock');details={}
            for arm in ARMS:
                r,ir=probe(core,c,ids,cache,arm)
                require(si['native_poles']==ir['native_poles'] and si['pole_indices']==ir['pole_indices'],'fixture selection mismatch')
                if not any(x['applied'] for x in ir['early']) and not ir['late']['applied']:require(r==first,'fixture no-op mismatch')
                details[arm]=dict(eventful=r['meta']['eventful'],**public_receipt(ir))
        require(digest(core)==origin,'fixture owner restore mismatch')
        emit('fixture_result',status='native_seam_qualified',vocab=VOCAB,exact_restore=True,
             arms=details,scope='stand_in_codec_not_full_BPE_or_semantics')
    finally:core.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--assets',type=Path);mode.add_argument('--fixture',action='store_true');p.add_argument('--label',choices=('primary','validation'),default='primary');args=p.parse_args()
    torch.set_num_threads(1)
    fixture() if args.fixture else run(args.assets,args.label)
