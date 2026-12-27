"""Disposable CPU exact prefix-tree acquisition; not a native inference cache.

Uses actual public teacher-forced entry point as independent oracle. No
runtime edits, training, target-fed inference, or cross-anchor reuse.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import random
import resource
import time
from unittest.mock import patch

import numpy as np
import torch

from ziwago.organism.trainer_handoff import data_sha256

PROMPT = 'What sensory signals?'
REFERENCES = ('neurons', 'neurons integrate', 'sensory signals')


def digest(core):
    return data_sha256(core.export_runtime_state())


def bounded_trie(core, references):
    ids = list(core.spiking_language_loop.token_ids)
    eos = core.eos_token_id
    if not 1 <= len(references) <= 8 or eos not in ids or len(ids) != len(set(ids)):
        raise ValueError('bounded unique registered-vocabulary inventory required')
    paths = [tuple(core.encode_text(r)) for r in references]
    if len(set(paths)) != len(paths):
        raise ValueError('duplicate complete token path')
    tree = {}
    for path in paths:
        if not 1 <= len(path) <= min(8, core.dendritic_plateau_readout.max_pos - 1) or any(t not in ids or t == eos for t in path):
            raise ValueError('nonempty registered content-only path required')
        for i, t in enumerate(path+(eos,)):
            tree.setdefault(path[:i], set()).add(t)
    if len(tree) > 32:
        raise ValueError('bounded tree positions exceeded')
    return paths, tree


def row_bytes(core, q, prefix, pos, pre, before, result):
    tokens, logits, out, _ = result
    after = int(core.chemistry.tick)
    frames = out.zone_event_frames
    ticks = [int(f.tick_id) for f in frames]
    if ticks != list(range(before+1, after+1)):
        raise AssertionError('ordinary no-recovery frame inventory differs from actual clock')
    # Actual source, sensory and Mesh evidence, not regenerated frames.
    raw_frames = [(f.tick_id, f.active_zone_ids, f.mesh_final_source,
                   f.mesh_activity, f.zone_afferents, f.spikes_by_zone) for f in frames]
    ledger = core.last_token_evidence_trace[-1]
    return dict(prefix=list(prefix), position=pos, start=before, end=after,
                ticks=ticks, onset=bool(out.language_onset), query_sha=data_sha256(q),
                ordered_ids=list(tokens), logits_sha=data_sha256(logits),
                feature_sha=data_sha256(core.spiking_language_loop.last_features),
                frames_sha=data_sha256(raw_frames), eventful=bool(ledger['mesh_event_available']),
                raw_logits=logits.detach().cpu().tolist(),
                raw_feature=core.spiking_language_loop.last_features.detach().cpu().tolist(),
                pre_state=pre, post_state=digest(core))


@contextmanager
def observed(core):
    """Owner-checked class observer, no result replacement or cross-owner use."""
    cls=type(core); original=cls._language_token_distribution; rows=[]
    def wrapped(self, q, prefix, pos, *a, **kw):
        if self is not core:
            raise RuntimeError('observer owner mismatch')
        before=int(core.chemistry.tick); pre=digest(core)
        result=original(self,q,prefix,pos,*a,**kw)
        rows.append(row_bytes(core,q,prefix,pos,pre,before,result))
        return result
    with patch.object(cls,'_language_token_distribution',wrapped):
        yield rows


def independently(core,prompt,references,*,use_tdr=True):
    paths,tree=bounded_trie(core,references); anchor=digest(core)
    rows={}; physical=0; repeated=0; start=time.perf_counter()
    for path,ref in zip(paths,references):
        with observed(core) as actual:
            report=core.teacher_forced_likelihood(prompt,ref,use_tdr=use_tdr,native_trace_diagnostics=True)
        if not report['available'] or not report['termination']['available'] or len(actual)!=len(path)+1:
            raise AssertionError('incomplete independent native observation')
        flags=[bool(r['mesh_event_available']) for r in report['token_rank_trace']]+[bool(report['termination']['decision_available'])]
        for i,row in enumerate(actual):
            key=path[:i]
            if row['prefix']!=list(key) or row['eventful']!=flags[i]:
                raise AssertionError('native teacher receipt differs')
            if key in rows:
                if rows[key]!=row:raise AssertionError('repeated prefix state/distribution differs')
                repeated+=1
            else:rows[key]=row
        physical+=int(report['measured_physical_ticks'])
        if digest(core)!=anchor:raise AssertionError('independent rollback failed')
    if set(rows)!=set(tree):raise AssertionError('incomplete independent coverage')
    return dict(rows=rows,tree=tree,anchor=anchor,repeated=repeated,physical=physical,seconds=time.perf_counter()-start)


def shared(core,prompt,references,oracle,*,use_tdr=True,reverse=False,inject_failure=False,charged_ticks=None):
    """Actual TF distribution per unique prefix; local complete branch before-images.

    This is deliberately not a reusable cache API. Each run validates against
    independent same-owner raw observations, and gets a new exact anchor.
    """
    _,tree=bounded_trie(core,references)
    anchor=digest(core)
    if anchor!=oracle['anchor'] or tree!=oracle['tree']:
        raise ValueError('anchor or tree mismatch')
    actual={}; splits=[]; physical=0; start=time.perf_counter()
    try:
        with core.evaluation_context():
            before=int(core.chemistry.tick)
            raw=core.compute_stimulus_vec64(core.encode_text(prompt))
            v,poles,_=core._prepare_language_query(prompt,raw,use_ngrams=False,fast=True)
            q=core._decoder_query(v,poles); query_sha=data_sha256(q)
            physical+=int(core.chemistry.tick)-before
            def visit(path):
                nonlocal physical
                before=int(core.chemistry.tick); pre=digest(core)
                result=core._language_token_distribution(q,list(path),len(path),use_tdr=use_tdr,
                                                          ablation=None,capture_channel_norms=True)
                physical+=int(core.chemistry.tick)-before
                row=row_bytes(core,q,path,len(path),pre,before,result)
                if data_sha256(q)!=query_sha or row!=oracle['rows'][path]:
                    raise ValueError('independent raw state or receipt differs')
                actual[path]=row
                children=sorted((t for t in tree[path] if t!=core.eos_token_id),reverse=reverse)
                snapshot=core.export_runtime_state() if len(children)>1 else None
                snapshot_sha=data_sha256(snapshot) if snapshot is not None else None
                if snapshot is not None and snapshot_sha!=row['post_state']:
                    raise AssertionError('branch post-state differs')
                for i,t in enumerate(children):
                    if i:
                        if data_sha256(snapshot)!=snapshot_sha:raise AssertionError('branch snapshot mutation')
                        core.load_runtime_state(snapshot,remove_missing_attributes=True)
                        restored=digest(core)
                        if restored!=snapshot_sha:raise AssertionError('branch restore mismatch')
                        splits.append(dict(prefix=list(path),snapshot=snapshot_sha,restored=restored))
                        if inject_failure:raise RuntimeError('injected sibling-boundary failure')
                    visit(path+(t,))
            visit(())
    finally:
        if charged_ticks is not None:charged_ticks.append(physical)
        if digest(core)!=anchor:raise AssertionError('outer exact rollback failed')
    if set(actual)!=set(tree):raise AssertionError('incomplete shared coverage')
    return dict(rows=actual,physical=physical,splits=splits,anchor=anchor,restored=digest(core),seconds=time.perf_counter()-start)


def fixture(seed,silent=False):
    # Same controlled native 3x128 physical fixture as R13; stand-in tokenizer.
    from test_v19_spiking_language import tiny_core,SparselyGatedCorticalMoE,OrganismPhysiology,SONReflectiveColumn
    from ziwago.organism.integrated import IntegrationConfig
    from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    c=tiny_core();c.moe_cortex=SparselyGatedCorticalMoE(3,128,64,seed=seed,collect_telemetry=True)
    for i,col in enumerate(c.moe_cortex.columns):
        col.pyr.cfg.stochastic=False;col.pyr.cfg.c_m=.1
        col.w_ff.w_slow.zero_();col.w_ff.w_fast.zero_();col.w_ff.mask.fill_(True)
        col.w_ff.enable_block_sparse=False;col.w_ff.w_slow[i*32:(i+2)*32].fill_(2.)
        if silent:col.pyr.theta.fill_(250.);col.pyr.theta_base.fill_(250.)
    c.chemistry=OrganismPhysiology(3)
    c.son_column=SONReflectiveColumn(n_son_neurons=32,n_observed_columns=3,d_vec=64,seed=seed)
    c.spiking_language_loop=CoincidenceLanguageLoop(c.moe_cortex,seed=seed+1)
    c.spiking_language_loop.ensure_tokens(list(range(32)));c.spiking_language_loop.learning_enabled=False
    c.enable_integrated_organism(IntegrationConfig(ticks_per_token=3,language_full_window=True))
    c._neuromod_reference=c._raw_neuromod_gains()
    for t in range(32):c.dendritic_plateau_readout._ensure_token_col(t)
    return c


def serial_rows(rows):return [rows[k] for k in sorted(rows)]


def study(seed,silent,*,controls=False):
    c=fixture(seed,silent);anchor=digest(c)
    oracle=independently(c,PROMPT,REFERENCES)
    shared_row=shared(c,PROMPT,REFERENCES,oracle)
    negative={}; charges=[]
    if controls:
        reversed_row=shared(c,PROMPT,REFERENCES,oracle,reverse=True)
        negative['reverse_order_exact']=reversed_row['rows']==shared_row['rows']
        negative['reverse_order_actual_ticks']=reversed_row['physical']
        for name,prompt,tdr,inject in [('different_prompt','What basal dendrites?',True,False),
                                       ('different_tdr',PROMPT,False,False),
                                       ('sibling_failure',PROMPT,True,True)]:
            try:shared(c,prompt,REFERENCES,oracle,use_tdr=tdr,inject_failure=inject,charged_ticks=charges)
            except (ValueError,RuntimeError) as e:negative[name]=str(e)
            else:raise AssertionError(f'negative control silently admitted: {name}')
            if digest(c)!=anchor:raise AssertionError('negative-control rollback failed')
        # Same clock/query but altered source: must reject BEFORE evaluating.
        source=c.export_runtime_state()
        try:
            c.spiking_language_loop.w_projector[0,0].add_(.125)
            if digest(c)==anchor:raise AssertionError('source mutation did not change owner digest')
            try:shared(c,PROMPT,REFERENCES,oracle)
            except ValueError as e:negative['changed_source']=str(e)
            else:raise AssertionError('changed source admitted')
        finally:c.load_runtime_state(source,remove_missing_attributes=True)
        negative['failed_control_ticks']=charges
        negative['changed_source_ticks']=0
        if digest(c)!=anchor:raise AssertionError('changed-source rollback failed')
    # Compare first actual native free distribution only. Never reuse TF row
    # in free inference or claim equivalence beyond independently measured fields.
    with c.evaluation_context():
        start=int(c.chemistry.tick)
        with observed(c) as free:
            result=c.pure_neural_generate_response(PROMPT,max_tokens=3,use_ngrams=False,
                beam_width=1,branch_factor=1,release_adaptation=False)
        free_ticks=int(c.chemistry.tick)-start
    if digest(c)!=anchor:raise AssertionError('native free rollback failed')
    first=oracle['rows'][()]; ff=free[0]
    return dict(seed=seed,silent=silent,anchor=anchor,restored=digest(c),
                independent_ticks=oracle['physical'],shared_ticks=shared_row['physical'],
                repeated=oracle['repeated'],unique=len(shared_row['rows']),
                independent_seconds=oracle['seconds'],shared_seconds=shared_row['seconds'],
                rows=serial_rows(shared_row['rows']),splits=shared_row['splits'],negative=negative,
                free_ticks=free_ticks,free_finish=result['generation_finish_reason'],
                free_decisions=result['selected_decoder_decision_token_ids'],
                free_first=ff,tf_free_first_equal={k:first[k]==ff[k] for k in first},
                free_reuse_permitted=False,
                control_ticks=sum(charges)+negative.get('reverse_order_actual_ticks',0))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--quick',action='store_true');a=p.parse_args()
    if a.out.exists():p.error('refuse existing report')
    torch.set_num_threads(1);start=time.perf_counter()
    arms=[study(19,False,controls=True)]
    if not a.quick:arms.extend((study(73,False),study(19,True)))
    report=dict(status='PREFIX_REUSE_DIAGNOSTIC_NOT_ACCEPTED',arms=arms,
                independent_ticks=sum(x['independent_ticks'] for x in arms),
                shared_ticks=sum(x['shared_ticks'] for x in arms),
                free_ticks=sum(x['free_ticks'] for x in arms),
                control_ticks=sum(x['control_ticks'] for x in arms),
                total_executed_ticks=sum(x['independent_ticks']+x['shared_ticks']+x['free_ticks']+x['control_ticks'] for x in arms),seconds=time.perf_counter()-start,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                live_cache_installed=False,release_permitted=False)
    with a.out.open('x') as f:json.dump(report,f,allow_nan=False)
    print(report['status'],report['independent_ticks'],report['shared_ticks'],report['peak_rss_mib'])


if __name__=='__main__':main()
