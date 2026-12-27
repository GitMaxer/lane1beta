#!/usr/bin/env python3
"""Production-path free greedy + sequential local SLL fit on small fixtures.

Disjoint prompt families, synthetic symbol sequences, full registered tiny
vocabulary and native EOS. Real Coincidence SLL 516D physical events, not
G3, a tokenizer/corpus benchmark, or language understanding. No user weights.
"""
from __future__ import annotations
import argparse
import copy
from dataclasses import replace
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from test_v19_spiking_language import tiny_core
from test_trace_first_trainer import _sdr
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from tools.probes.deep_research.native_continual import (
    SequenceCase,assert_disjoint_sequence_families,capture_training_sequence,
    compute_projector_proposal,score_closed_loop,retention_compare,continual_component_gate,
)
from tools.probes.deep_research.native_continual import projector_binding
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research.compact_projector import advance_compact_projector,solve_compact_support,expand_compact_solution

MODES=('new_only','cumulative','protected')
STAGES=('old','new','continued')
ANSWERS=((17,18,31),(18,17,31),(17,17,31),(18,18,31),(19,17,31),(20,18,31))


def make_core(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    c=tiny_core()
    c.moe_cortex=SparselyGatedCorticalMoE(2,128,64,seed=seed)
    c.spiking_language_loop=CoincidenceLanguageLoop(c.moe_cortex,seed=seed+1)
    c.spiking_language_loop.ensure_tokens(list(range(32)))
    c.vsa_encoder.encode_token_id=_sdr
    words=[f'cue{i}' for i in range(6)]+[f'noise{i}' for i in range(11)]
    words+=['dax','wug','glim','fep']+[f'other{i}' for i in range(10)]+['<|endoftext|>']
    assert len(words)==32
    c._id_to_token_raw={i:('' if i==0 else ' ')+w for i,w in enumerate(words)}
    index={word:i for i,word in enumerate(words)}
    c.encode_text=lambda text:[index.get(w.strip().lower(),30) for w in text.split()]
    # Prompt token IDs have no direct target embedding or injected answer.
    # This fixture isolates the already-existing SLL readout retention from
    # episodic replay and the separate TDR/version mechanisms.
    c.tdr_enabled=False;c.episodic_token_evidence_enabled=False;c.ba44_syntax_enabled=False
    cfg=copy.deepcopy(c.life.cfg)
    cfg.language_full_window=True;cfg.ticks_per_token=3
    c.enable_integrated_organism(cfg)
    for col in c.moe_cortex.columns:
        col.pyr.cfg.stochastic=False
        col.pyr.theta.fill_(-80.);col.pyr.theta_base.fill_(-80.)
    c._neuromod_reference=dict(c._raw_neuromod_gains())
    return c


def cases_for(seed,train_families=3,holdout_families=2):
    if not 1<=train_families<=5 or not 1<=holdout_families<=5 or train_families+holdout_families>11:
        raise ValueError('invalid synthetic fixture family count')
    result={}
    for i,stage in enumerate(STAGES):
        train=[];holdout=[]
        for category in (2*i,2*i+1):
            for f in range(train_families+holdout_families):
                is_train=f<train_families
                family=f'{seed}:{stage}:{category}:{f}'
                item=SequenceCase(f'{family}:sample',family,f'cue{category} cue{category} noise{f}',
                                  stage+'_train' if is_train else stage+'_holdout',ANSWERS[category])
                (train if is_train else holdout).append(item)
        result[stage]={'train':tuple(train),'holdout':tuple(holdout)}
    assert_disjoint_sequence_families(*(result[s][k] for s in STAGES for k in ('train','holdout')))
    return result


@torch.no_grad()
def run(seeds=(42,43,44,45,46),train_families=3,holdout_families=2):
    results=[]
    for seed in seeds:
        start=time.monotonic();core=make_core(seed);loop=core.spiking_language_loop
        cases=cases_for(seed,train_families,holdout_families)
        captures={};proposals={};reports={}
        def install(w):
            if w.shape!=loop.w_projector.shape or not bool(torch.isfinite(w).all()):raise ValueError('invalid fixture W')
            loop.w_projector.copy_(w)
        def capture_stage(stage):
            captures[stage]=tuple(capture_training_sequence(core,c) for c in cases[stage]['train'])
        def evaluate(stages):
            return {stage:score_closed_loop(core,cases[stage]['holdout'],max_tokens=4) for stage in stages}
        def propose(mode,stage,previous):
            new=captures[stage]
            earlier=tuple(c for s in STAGES[:STAGES.index(stage)] for c in captures[s])
            fit=new if mode!='cumulative' else earlier+new
            try:
                result=compute_projector_proposal(loop,fit,previous=previous if mode=='protected' else None,
                    protected=earlier if mode=='protected' else ())
            except RuntimeError as err:
                if mode!='protected':raise
                # Do not silently relax verified old constraints.
                return previous.detach().clone(),{'status':'constraint_abstain','reason':str(err),
                                                 'retention':None,'support':None}
            return result['candidate'],{'status':'proposed_fixture','retention':result['retention'],
                                      'support':result['support']}
        def compact_summary(state):
            return {k:v for k,v in state.items() if k not in ('candidate','state')}
        capture_stage('old')
        old=compute_projector_proposal(loop,captures['old'])
        compact=advance_compact_projector(loop,captures['old'])
        if not torch.equal(compact['candidate'],old['candidate']):
            raise RuntimeError('compact initial projector differs from native statistics')
        old_w=compact['candidate'];install(old_w)
        old_report=evaluate(('old',))
        reports['old']={'projector_sha256':projector_binding(loop),'groups':old_report,
                        'support':old['support'],'compact':compact_summary(compact)}
        # Exact same new observations across all three arms, captured on A.
        capture_stage('new')
        next_compact=advance_compact_projector(loop,captures['new'],prior=compact['state'],
                                               expected_prior_sha256=compact['state_sha256'])
        for mode in MODES:
            install(old_w)
            w,info=propose(mode,'new',old_w)
            if mode=='cumulative':
                if not torch.equal(w,next_compact['candidate']):
                    raise RuntimeError('compacted B projector differs from clean native rebuild')
                w=next_compact['candidate'];info.update(compact=compact_summary(next_compact),clean_rebuild_bit_exact=True)
            proposals[mode]=w.clone();install(w)
            groups=evaluate(('old','new'))
            old_retention=retention_compare(old_report['old'],groups['old'])
            reports[mode]={'new':{'projector_sha256':projector_binding(loop),'groups':groups,
                 'proposal':info,'old_retention':old_retention,
                 'component_gate':continual_component_gate([old_retention],groups['new'])}}
        # Pre-register the cumulative B branch as the common capture owner for C.
        install(proposals['cumulative']);capture_stage('continued')
        final_compact=advance_compact_projector(loop,captures['continued'],prior=next_compact['state'],
                                                expected_prior_sha256=next_compact['state_sha256'])
        for mode in MODES:
            prev=proposals[mode];install(prev)
            w,info=propose(mode,'continued',prev)
            if mode=='cumulative':
                if not torch.equal(w,final_compact['candidate']):
                    raise RuntimeError('compacted C projector differs from clean native rebuild')
                w=final_compact['candidate'];info.update(compact=compact_summary(final_compact),clean_rebuild_bit_exact=True)
            install(w)
            groups=evaluate(STAGES)
            old_retention=retention_compare(old_report['old'],groups['old'])
            new_retention=retention_compare(reports[mode]['new']['groups']['new'],groups['new'])
            reports[mode]['continued']={'projector_sha256':projector_binding(loop),'groups':groups,
                 'proposal':info,'old_retention_from_A':old_retention,'new_retention_from_B':new_retention,
                 'component_gate':continual_component_gate([old_retention,new_retention],groups['continued'])}
        # Separate correction experiment: explicitly replace one old observed
        # teaching sequence. Capture a genuine new teacher-forward trajectory;
        # never reconstruct its changed continuation from old features.
        install(final_compact['candidate'])
        folded=solve_compact_support(loop,final_compact['state'],expected_sha256=final_compact['state_sha256'])
        expanded=expand_compact_solution(loop,folded)
        folded_report={'max_weight_error':float((expanded-final_compact['candidate']).abs().max()),
                       'close_at_native_precision':bool(torch.allclose(expanded,final_compact['candidate'],rtol=1e-6,atol=1e-7)),
                       'bit_exact':bool(torch.equal(expanded,final_compact['candidate'])),
                       'full_rhs_allocated':False,'release_permitted':False}
        old_receipt=captures['old'][0];old_case=cases['old']['train'][0]
        replacement_case=replace(old_case,case_id=old_case.case_id+':revision',
                                 target_ids=(19,old_case.target_ids[1],31))
        replacement=capture_training_sequence(core,replacement_case)
        prior_sha=data_sha256(final_compact['state'])
        correction={'status':'unattempted','release_permitted':False}
        try:
            revised=advance_compact_projector(loop,[replacement],prior=final_compact['state'],
                                               expected_prior_sha256=prior_sha,retract=[old_receipt])
            clean=compute_projector_proposal(loop,captures['old'][1:]+captures['new']+captures['continued']+(replacement,))
            maxdiff=float((revised['candidate']-clean['candidate']).abs().max())
            agrees=bool(torch.allclose(revised['candidate'],clean['candidate'],rtol=1e-4,atol=1e-5))
            correction={'status':'clean_rebuild_close' if agrees else 'numerical_mismatch',
                        'max_weight_error':maxdiff,'bit_exact':bool(torch.equal(revised['candidate'],clean['candidate'])),
                        'receipt_count':revised['receipt_count'],'active_receipt_count':revised['active_receipt_count'],
                        'release_permitted':False}
        except (ValueError,RuntimeError) as err:
            correction={'status':'retraction_abstained','reason':str(err),'release_permitted':False}
        assert data_sha256(final_compact['state'])==prior_sha
        results.append({'seed':seed,'reports':reports,'correction':correction,'folded_solver':folded_report,
            'training_observations':{s:{'cases':len(captures[s]),'eventful':sum(len(c.features) for c in captures[s]),
                 'eventless':sum(c.eventless_positions for c in captures[s]),
                 'physical_ticks':sum(c.physical_ticks for c in captures[s]),
                 'feature_bytes':sum(c.features.numel()*c.features.element_size() for c in captures[s])} for s in STAGES},
            'native_fixture':'CoincidenceLanguageLoop 2x128; full 32 registered vocabulary',
            'elapsed_seconds':round(time.monotonic()-start,3)})
    return {'schema':'ziwago.research.native_continual.v1','seeds':list(seeds),'results':results,
            'release_permitted':False,'claim':'strict native production closed-loop on synthetic tiny fixture, not G3 language'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,43,44,45,46])
    parser.add_argument('--train-families',type=int,default=3)
    parser.add_argument('--holdout-families',type=int,default=2)
    args=parser.parse_args();torch.set_num_threads(1)
    result=run(tuple(args.seeds),args.train_families,args.holdout_families)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(f"seeds={len(result['results'])} release_permitted=false")
    return 0
if __name__=='__main__':raise SystemExit(main())
