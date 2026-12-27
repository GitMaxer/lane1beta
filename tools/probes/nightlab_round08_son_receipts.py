"""SON native observation and provenance on disposable 6x128 CPU owner.
Same physical state, exact rollback, no training or inference override outside
explicitly marked synthetic controls. No production checkpoint or G3 claim.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager, ExitStack
from dataclasses import asdict
from functools import wraps
import json
import inspect
from pathlib import Path
import random
from unittest.mock import patch

import numpy as np
import torch

from test_v19_spiking_language import (
    tiny_core, SparselyGatedCorticalMoE, OrganismPhysiology, SONReflectiveColumn,
)
from ziwago.organism.integrated import IntegrationConfig
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.organism.trainer_handoff import data_sha256


def fixture(seed=19):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    core=tiny_core(); n=6
    core.moe_cortex=SparselyGatedCorticalMoE(n,128,64,seed=seed,collect_telemetry=True)
    for col in core.moe_cortex.columns:
        col.pyr.cfg.stochastic=False;col.pyr.cfg.c_m=.1
        col.w_ff.w_slow.zero_();col.w_ff.w_fast.zero_()
        col.w_ff.mask.fill_(True);col.w_ff.enable_block_sparse=False;col.w_ff.w_slow.fill_(2.)
    core.chemistry=OrganismPhysiology(n)
    core.son_column=SONReflectiveColumn(n_son_neurons=32,n_observed_columns=n,d_vec=64,seed=seed)
    core.spiking_language_loop=CoincidenceLanguageLoop(core.moe_cortex,seed=seed+1)
    core.spiking_language_loop.ensure_tokens(list(range(32)))
    core.spiking_language_loop.learning_enabled=False
    core.enable_integrated_organism(IntegrationConfig(ticks_per_token=3,language_full_window=True))
    core._neuromod_reference=core._raw_neuromod_gains()
    for i in range(32):core.dendritic_plateau_readout._ensure_token_col(i)
    return core


def verdict_json(verdict):
    result=asdict(verdict)
    result['trn_column_gain_modulation']=result['trn_column_gain_modulation'].cpu().tolist()
    return result


def direct(core):
    """Ordinary actual integrated owner + explicit local SON learning control."""
    son=core.son_column
    old=core.export_runtime_state();before=data_sha256(old)
    rows=[]
    try:
        son.reset_for_new_stimulus(torch.eye(64)[0],initial_epistemic_drive=1.)
        output=core.life.present(core,torch.ones(64)*.1,plastic_override=False,
                                 hippocampal_learning_override=False,route_lock_ids=[0,2])
        args=dict(col_firing_rates=core._son_firing_rates_from_output(output),
              col_somatic_errors=core._son_prediction_errors_from_output(output),
              col_apical_errors=torch.zeros(6),col_gating_weights=output.gating_weights)
        for i in range(1,5):
            v=son.observe_and_reflect_step(**args,candidate_token_vec64=torch.eye(64)[i],
                is_sentence_boundary_punct=i==4,tokens_generated_so_far=i,
                syntax_transition_support=1.,domain_conflict_energy=0.,learn=i%2==0)
            rows.append({'verdict':verdict_json(v),'state_sha':data_sha256(core.export_runtime_state()),
                         'w_son_sha':data_sha256(son.w_son_readout),'v_son_sha':data_sha256(son.v_son)})
    finally:
        core.load_runtime_state(old,remove_missing_attributes=True)
    restored=data_sha256(core.export_runtime_state());assert restored==before
    return {'anchor_sha':before,'restored_sha':restored,'physical_ticks':len(output.zone_event_frames),
            'observations':rows,'actual_local_learning_changed_weight':rows[0]['w_son_sha']!=rows[-1]['w_son_sha']}


def apical_cache(core):
    return [{'zone':i,'value':float(c.dendrite.last_apical_fep_error),
             'available':bool(c.dendrite.last_apical_fep_error_available)}
            for i,c in enumerate(core.moe_cortex.columns)]


def free(core, *, mask_stale=False):
    """Observe actual free generation; optional isolated *counterfactual* SON
    read with unavailable channels zeroed is not a proposed production rule.
    """
    anchor=data_sha256(core.export_runtime_state()); hist=[]; receipts=[]; dists=[]
    tick=type(core.life).tick; observe=type(core.son_column).observe_and_reflect_step
    native_dist=type(core)._language_token_distribution
    @wraps(tick)
    def obs_tick(life,owner,*args,**kwargs):
        out=tick(life,owner,*args,**kwargs)
        hist.append({'tick':int(owner.chemistry.tick),'active':list(out.active_expert_ids),
                     'cache':apical_cache(owner)})
        return out
    @wraps(native_dist)
    def distribution(owner,q,prefix,pos,*args,**kwargs):
        tokens,logits,out,l5=native_dist(owner,q,prefix,pos,*args,**kwargs)
        frames=out.zone_event_frames
        dists.append({'position':pos,'prefix':list(prefix),'ticks':[f.tick_id for f in frames],
                      'active_final':list(frames[-1].active_zone_ids),
                      'physical_sha':data_sha256([(f.tick_id,f.active_zone_ids,f.mesh_final_source,f.mesh_activity,f.zone_afferents,f.spikes_by_zone) for f in frames]),
                      'logit_sha':data_sha256(logits),'feature_sha':data_sha256(owner.spiking_language_loop.last_features)})
        return tokens,logits,out,l5
    @wraps(observe)
    def obs_son(son,*args,**kwargs):
        bound=inspect.signature(observe).bind(son,*args,**kwargs);bound.apply_defaults()
        inputs={k:v for k,v in bound.arguments.items() if k!='self'}
        assert inputs['learn'] is False
        raw=inputs['col_apical_errors'].detach().clone();active=set(dists[-1]['active_final'])
        cache=apical_cache(core)
        avail=[i in active and row['available'] for i,row in enumerate(cache)]
        applied=raw.clone()
        if mask_stale:
            # Standalone diagnostic only; not a native contract or missing-data
            # estimator. Keep historical cache owned and unmodified.
            applied[torch.tensor([not x for x in avail])]=0.
        v=observe(son,**{**inputs,'col_apical_errors':applied})
        receipts.append({'raw_apical':raw.tolist(),'applied_apical':applied.tolist(),
                         'available_current':avail,'cache':cache,'v_son':son.v_son.detach().cpu().clone(),
                         'r_son':son.r_son.detach().cpu().clone(),'verdict':verdict_json(v)})
        return v
    # Install observers before evaluation_context creates instance-local
    # learn=False guards. The original signature survives functools.wraps.
    with patch.object(type(core.life),'tick',obs_tick),patch.object(type(core),'_language_token_distribution',distribution),patch.object(type(core.son_column),'observe_and_reflect_step',obs_son):
        with core.evaluation_context():
            result=core.pure_neural_generate_response('What sensory signals?',max_tokens=1,release_adaptation=False)
            post=data_sha256(core.export_runtime_state());after_cache=apical_cache(core)
            physical_ticks=int(core.chemistry.tick)-hist[0]['tick']+1
    restored=data_sha256(core.export_runtime_state());assert restored==anchor
    return {'anchor_sha':anchor,'restored_sha':restored,'state_sha':post,'hist':hist,
            'distributions':dists,'receipt':receipts,'physical_ticks':physical_ticks,'cache_after':after_cache,
            'surface_ids':result['selected_surface_token_ids'],'decision_ids':result['selected_decoder_decision_token_ids'],
            'finish_reason':result['generation_finish_reason']}


def detached(result):
    return {**result,'receipt':[{**{k:v for k,v in x.items() if not torch.is_tensor(v)},
                                'v_son_sha':data_sha256(x['v_son']),'r_son_sha':data_sha256(x['r_son'])}
                               for x in result['receipt']]}


def methods(core,path):
    """Source baseline on same owner, only reset/observe-related functions.
    Call requires independently checked source diff. Method bodies are exactly
    those from pinned checkout; no alternate model or hidden state filter.
    """
    import ziwago.cortex.son_reflection as mod
    names=('_finite_vector','_finite_scalar','reset_for_new_stimulus','observe_and_reflect_step')
    found={};tree=ast.parse(Path(path).read_text())
    for node in ast.walk(tree):
        if isinstance(node,ast.FunctionDef) and node.name in names:found[node.name]=node
    assert set(found)==set(names)
    local={};exec(compile(ast.Module(body=[found[k] for k in names],type_ignores=[]),str(path),'exec'),vars(mod),local)
    scope=ExitStack()
    for name in names:scope.enter_context(patch.object(type(core.son_column),name,local[name]))
    return scope


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--baseline-son',type=Path);args=parser.parse_args()
    torch.set_num_threads(1);core=fixture()
    ordinary={'direct':direct(core),'free':detached(free(core))}
    if args.baseline_son:
        with methods(core,args.baseline_son):base={'direct':direct(core),'free':detached(free(core))}
        assert ordinary==base,'same-owner ordinary raw state/receipt differs'
    # Genuine prior plastic ticks naturally produce cache receipts, including
    # zone2; no manual stale-value injection. New free request is unaltered.
    out=core.life.present(core,torch.ones(64)*.1,plastic_override=True,
                         hippocampal_learning_override=False,route_lock_ids=[0,2])
    training={'ticks':[f.tick_id for f in out.zone_event_frames],'active':[list(f.active_zone_ids) for f in out.zone_event_frames],
              'cache':apical_cache(core)}
    native=free(core);controlled=free(core,mask_stale=True)
    assert native['distributions']==controlled['distributions']
    assert native['cache_after']==controlled['cache_after'] and native['anchor_sha']==controlled['anchor_sha']
    a,b=native['receipt'][0],controlled['receipt'][0]
    assert a['raw_apical']==b['raw_apical'] and a['raw_apical'][2]>0 and not a['available_current'][2]
    assert all(2 not in tick['active'] for tick in native['hist'])
    comparison={'v_son_l2':float((a['v_son']-b['v_son']).norm()),'r_son_l2':float((a['r_son']-b['r_son']).norm()),
                'same_physical_and_logits':True,'same_cache_after':True,
                'semantics':'standalone zero-placeholder counterfactual, NOT verified correction for unobserved evidence'}
    print(json.dumps({'ordinary':ordinary,'same_owner_base_candidate_raw_equal':args.baseline_son is not None,
                      'prior_training':training,'stale_native':detached(native),'counterfactual':detached(controlled),'comparison':comparison},
                     sort_keys=True,allow_nan=False))

if __name__=='__main__':main()
