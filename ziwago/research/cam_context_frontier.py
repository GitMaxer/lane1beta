"""Exact-anchor native contextual separation and same-pretarget query swaps."""
from __future__ import annotations

from dataclasses import asdict
import math
import time
import torch

from .cam_context_transport import ContextTransport,context_transport_trial,compare_query_rows,compare_rows,compare_vectors
from .cam_fork_eval import admit_forks,score_fork_pairs
from .cam_quiet import QuietPolicy,settle_quiet,protected_witness
from .cam_policy import CAMPolicy,_evaluation_trial
from .cam_stepwise import _identity
from .cam_eos_opportunities import summarize_eos_opportunities
from ziwago.evaluation.native_generation_probe import run_native_generation_probe
from ziwago.cognition.language.eos_objective import native_eos_row
from ziwago.organism.trace_anchor import preflight_trace_anchor
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256


def _half_cues():return CAMPolicy(readout_gain=.5,episodic_gain=.5,tdr_gain=.5,ca3_gain=.5)


def _pairs_of_traces(declarations,trace,cases):
    if len(trace['queries'])!=len(cases):raise ValueError('Native query capture does not match independent free cases')
    by={c.case_id:i for i,c in enumerate(cases)};rows={i:[] for i in range(len(cases))}
    for r in trace['rows']:
        if r['query_index'] not in rows:raise ValueError('Missing actual free query owner')
        rows[r['query_index']].append(r)
    results=[]
    for d in declarations:
        i,j=by[d['stop_case_id']],by[d['go_case_id']]
        if not rows[i] or not rows[j] or rows[i][0]['position']!=0 or rows[j][0]['position']!=0:raise ValueError('Missing actual onset source trace')
        a,b=rows[i][0],rows[j][0]
        fork0=[r for r in rows[i] if r['position']==d['position'] and r['prefix']==d['prefix']]
        fork1=[r for r in rows[j] if r['position']==d['position'] and r['prefix']==d['prefix']]
        results.append(dict(pair_id=d['pair_id'],family_id=d['family_id'],query=compare_query_rows(trace['queries'][i],trace['queries'][j]),
                    onset=compare_rows(a,b),onset_eventful=[a['eventful'],b['eventful']],
                    actual_fork=compare_rows(fork0[0],fork1[0]) if len(fork0)==len(fork1)==1 else None))
    return results


def _prepare(core,prompt):
    core.moe_cortex.release_fast_spike_adaptation()
    qraw=core.compute_stimulus_vec64(core.encode_text(prompt));bindings=core.role_filler_binder.extract_slot_bindings(prompt)
    q,poles,_=core._prepare_language_query(prompt,qraw,use_ngrams=False,fast=True,role_filler_bindings=bindings)
    return core._decoder_query(q,poles).detach().clone()


def _native_distribution(core,q,prefix,pos):
    before=int(core.chemistry.tick)
    tokens,logits,out,_=core._language_token_distribution(q,list(prefix),pos,capture_channel_norms=True)
    after=int(core.chemistry.tick);ticks=[f.tick_id for f in out.zone_event_frames]
    if (after<=before or ticks!=list(range(before+1,after+1)) or tokens!=list(core.spiking_language_loop.token_ids)
            or logits.shape!=(len(tokens),) or not bool(torch.isfinite(logits).all())):raise ValueError('Invalid native conditional distribution evidence')
    event=core.spiking_language_loop.last_spike_nonzero
    return dict(physical_ticks=after-before,physical_tick_ids=ticks,eventful=event,raw_eos=native_eos_row(tokens,logits,core.eos_token_id,eventful=event),
                raw_logits_sha256=data_sha256(logits),query_sha256=data_sha256(q))


def _query_swaps(core,pairs,declarations,transport,*,prepared_sha,remaining,charge):
    """Reference-prefix localization, not a free metric. Only the query input
    changes inside each pair of exact pretarget state forks. Both donor queries
    are produced by actual native prompt preparation on the same initial state.
    """
    results=[]
    for pair,d in zip(pairs,declarations,strict=True):
        queries={};qtrace={}
        for side,case in [('stop',pair.stop),('go',pair.go)]:
            remaining()
            with core.evaluation_context(strict_content=True),context_transport_trial(core,transport) as trace:
                before=int(core.chemistry.tick);q=_prepare(core,case.prompt);charge(int(core.chemistry.tick)-before)
                if len(trace['queries'])!=1:raise RuntimeError('Missing actual query preparation donor')
                queries[side]=q;qtrace[side]=trace['queries'][0]
            if _identity(core)!=prepared_sha:raise RuntimeError('Prompt donor capture did not restore exact settled anchor')
        verdict=dict(pair_id=d['pair_id'],family_id=d['family_id'],position=d['position'],prefix=d['prefix'],
                     query_geometry=compare_query_rows(qtrace['stop'],qtrace['go']),base_states={})
        for side,case in [('stop',pair.stop),('go',pair.go)]:
            other='go' if side=='stop' else 'stop';remaining()
            with core.evaluation_context(strict_content=True):
                with context_transport_trial(core,transport) as trace:
                    before=int(core.chemistry.tick);own=_prepare(core,case.prompt);charge(int(core.chemistry.tick)-before)
                    if data_sha256(own)!=data_sha256(queries[side]):raise RuntimeError('Repeated actual prompt preparation did not reproduce donor query')
                    advances=[]
                    for i in range(d['position']):
                        remaining();r=_native_distribution(core,own,d['prefix'][:i],i);charge(r['physical_ticks']);advances.append(r)
                pretarget=_identity(core);nested=None;obs={};captured={}
                for arm,q in [('own',queries[side]),('cross',queries[other])]:
                    remaining()
                    with core.evaluation_context(strict_content=True),context_transport_trial(core,transport) as trace:
                        identity=_identity(core)
                        if nested is None:nested=identity
                        elif identity!=nested:raise RuntimeError('Counterfactual did not start at identical pretarget runtime')
                        r=_native_distribution(core,q,d['prefix'],d['position']);charge(r['physical_ticks'])
                        if len(trace['rows'])!=1:raise RuntimeError('Missing actual target context ledger')
                        captured[arm]=trace['rows'][0];obs[arm]=r
                    if _identity(core)!=pretarget:raise RuntimeError('Same-state query swap rollback failed')
                native,cross=obs['own'],obs['cross'];identical=native['query_sha256']==cross['query_sha256']
                if identical and (native['raw_logits_sha256']!=cross['raw_logits_sha256'] or native['eventful']!=cross['eventful']):
                    raise RuntimeError('Identical query/state repeated control diverged')
                both=native['eventful'] and cross['eventful']
                verdict['base_states'][side]=dict(pretarget_sha256=nested,all_prefix_steps_eventful=all(r['eventful'] for r in advances),
                    prefix_advances=advances,own=native,cross=cross,context_geometry=compare_rows(captured['own'],captured['cross']),
                    same_query=identical,both_eventful=both,eos_margin_cross_minus_own=cross['raw_eos']['eos_margin']-native['raw_eos']['eos_margin'] if both else None,
                    exact_same_pretarget_state=True,restored=True)
            if _identity(core)!=prepared_sha:raise RuntimeError('Outer reference-prefix localization failed exact restore')
        a,b=[verdict['base_states'][k]['own'] for k in ('stop','go')]
        verdict['both_own_eventful']=a['eventful'] and b['eventful'];verdict['own_opposite_signs']=(a['raw_eos']['eos_margin']>0 and b['raw_eos']['eos_margin']<0) if verdict['both_own_eventful'] else None
        verdict['reference_prefix_advanced_without_motor_commit']=True;results.append(verdict)
    return results


def run_context_frontier(core,pairs,*,anchor_path,anchor_receipt,disposable=False,max_tokens=5,max_physical_ticks=16384,max_seconds=300.,
                         modes=('native','residual05','residual1','raw','cue_half','residual1_cue_half','late1','angle1'),swap_modes=('native','residual1')):
    if (disposable is not True or type(max_tokens) is not int or not 1<=max_tokens<=128 or type(max_physical_ticks) is not int or max_physical_ticks<1
            or type(max_seconds) not in (int,float) or not math.isfinite(max_seconds) or max_seconds<=0):raise ValueError('Require bounded exact disposable context frontier')
    modes=tuple(modes);swap_modes=tuple(swap_modes)
    configs={'native':(ContextTransport(),CAMPolicy()),'residual05':(ContextTransport('residual',.5),CAMPolicy()),
             'residual1':(ContextTransport('residual',1.),CAMPolicy()),'raw':(ContextTransport('raw'),CAMPolicy()),
             'cue_half':(ContextTransport(),_half_cues()),'residual1_cue_half':(ContextTransport('residual',1.),_half_cues()),'late1':(ContextTransport('mesh_residual',1.),CAMPolicy()),'angle1':(ContextTransport('angle_control',1.),CAMPolicy())}
    if (not modes or modes[0]!='native' or len(set(modes))!=len(modes) or any(m not in configs for m in modes)
            or len(set(swap_modes))!=len(swap_modes) or any(m not in ('native','residual1','residual05','raw') or m not in modes for m in swap_modes)):
        raise ValueError('Invalid preregistered context policy inventory')
    pairs=tuple(pairs);proof=preflight_trace_anchor(core,anchor_path,anchor_receipt)
    if proof.get('status')!='EXACT_ANCHOR_VERIFIED':raise ValueError('Unverified private context receiver')
    a=proof['anchor'];pinned=a['runtime_sha256'];source=a['runtime_source_sha256'];start=time.monotonic();used=0;free_arms={};swaps={}
    def assert_anchor():
        if _identity(core)!=pinned or int(core.chemistry.tick)!=a['physical_tick'] or runtime_source_sha256()!=source:raise RuntimeError('Context frontier did not restore exact source/receiver')
    def remaining():
        p=max_physical_ticks-used;t=max_seconds-(time.monotonic()-start)
        if p<=0 or t<=0:raise TimeoutError('No partial context frontier report')
        return {'max_physical_ticks':p,'max_seconds':t}
    def charge(n):
        nonlocal used
        if type(n) is not int or n<0:raise ValueError('Invalid physical cost')
        used+=n;remaining()
    assert_anchor()
    try:
        with core.evaluation_context(strict_content=True):declarations=admit_forks(core,pairs)
        assert_anchor();cases=[c for p in pairs for c in (p.stop,p.go)]
        if any(len(d['go_answer_ids'])+1>max_tokens for d in declarations):raise ValueError('Need budget for full legal answers including EOS')
        with core.evaluation_context(strict_content=True):
            settled=settle_quiet(core,QuietPolicy(8,.10));charge(settled['physical_ticks']);prepared=_identity(core);witness=protected_witness(core)
            for name in modes:
                transport,cues=configs[name]
                with context_transport_trial(core,transport) as trace,_evaluation_trial(core,cues,_nested=True) as native_receipt:
                    free=run_native_generation_probe(core,cases,max_tokens=max_tokens,release_adaptation=True,detailed_delivery=True,**remaining())
                charge(free['physical_ticks'])
                if _identity(core)!=prepared:raise RuntimeError('Free context arm did not restore exact settled state')
                geometry=_pairs_of_traces(declarations,trace,cases);free['eos_summary']=summarize_eos_opportunities(free['rows'])
                free_arms[name]=dict(transport=asdict(transport),cue_policy=asdict(cues),cue_receipt=dict(native_receipt),free=free,
                                     paired_free=score_fork_pairs(declarations,free['rows']),geometry=geometry)
            for name in swap_modes:
                swaps[name]=_query_swaps(core,pairs,declarations,configs[name][0],prepared_sha=prepared,remaining=remaining,charge=charge)
            if protected_witness(core)!=witness:raise RuntimeError('Context frontier changed protected learned owner')
        assert_anchor()
    finally:assert_anchor()
    return dict(status='NATIVE_PAIRED_CONTEXT_DIAGNOSTIC_NOT_ACCEPTED',anchor_sha256=pinned,source_sha256=source,anchor_restored=True,
                declarations=declarations,settled=settled,free_arms=free_arms,same_state_query_swaps=swaps,
                physical_ticks=used,seconds=time.monotonic()-start,release_permitted=False,G3_tested=False,retention_verified=False)
