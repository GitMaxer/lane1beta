#!/usr/bin/env python3
"""Actual native event fixture: fit-only shared-source gain calibration.

The tiny synthetic binary task is not language comprehension. Train the
existing last projector on disjoint train family physical features, freeze
it, restore one pretarget state for all intervention arms, select lambda
on calibration families only, and evaluate untouched held-out families.
No target is passed to the organism when scoring an arm.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
from types import SimpleNamespace
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from test_v19_spiking_language import tiny_core
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.cognition.language.local_projector import LocalProjector
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.shared_cues import shared_control_grid
from ziwago.research.shared_calibration import ArmOutcome,SharedCase,fit_policy,evaluate_policy

VOCAB=(17,18)
CONTROLS=shared_control_grid()


def _projector_digest(loop):
    return data_sha256({'W':loop.w_projector,'ids':list(loop.token_ids),'architecture':loop.architecture_id})


def _fixture_case(core,seed,family,variant,train_families):
    """Fixed synthetic class label and one real native recalled episode."""
    g=torch.Generator().manual_seed(seed*10000+family*100+variant)
    family_g=torch.Generator().manual_seed(seed*10000+family*100)
    category=family%2
    label=VOCAB[category]
    # A latent class has a fixed random centroid unrelated to the native
    # output token embedding. The query contains class signal and family
    # nuisance, not an externally supplied target-token vector.
    class_g=torch.Generator().manual_seed(seed*10000+9900+category)
    centre=torch.nn.functional.normalize(torch.randn(64,generator=class_g),dim=0)
    q=torch.nn.functional.normalize(.65*centre+.35*torch.nn.functional.normalize(
        torch.randn(64,generator=family_g),dim=0)+.03*torch.randn(64,generator=g),dim=0)
    # Training memories support their observed class. Evaluation includes a
    # balanced misleading-memory condition, assigned independently of logits.
    memory=label if family<train_families or variant==0 else VOCAB[1-family%2]
    d=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=64,seed=seed)
    h=d.episodic
    ec=torch.randn(1,32,generator=g); dg=h.dg_code(ec,track_usage=False)
    ca3=(torch.rand(64,generator=g)>.5).float()
    h.ca3_store(ca3);h.ca3_store(ca3)
    d.store_episode(ec,dg,ca3[None],.1,.1,context=torch.zeros(32),
        language_payload={'key':f'{seed}:{family}:{variant}','query':q,'target_ids':[memory],
                          'query_ca3_prediction':ca3})
    recall=SimpleNamespace(**d.verify(ec,dg=dg,ca3=ca3[None]))
    core.life.hippo=d;core.life._last_hippo=recall
    return q,label,memory


def _observe_arm(core,q,control):
    """No label argument: capture score/physical observation first."""
    ids,logits,out,l5=core._language_token_distribution(q,[],0,research_shared_control=control)
    loop=core.spiking_language_loop
    receipt=core._last_mesh_context
    return {'ids':tuple(ids),'scores':logits.detach().double().clone(),
            'eventful':bool(loop.last_spike_nonzero),'events':float(out.spike_count_window.sum()),
            'feature_sha256':data_sha256(loop.last_features),
            'l5_sha256':data_sha256(l5),
            'pre_mesh_sha256':receipt['research_source_ancestry']['effective_pre_mesh_sha256'],
            'mass':receipt['research_source_ancestry']['shared_rank_mass'],
            'gain':receipt['research_shared_control']['tdr_gain'],
            'shared_owners':receipt['research_source_ancestry']['shared_owner_ids']}


def _outcome(name,observation,label):
    if not observation['eventful']: return ArmOutcome(name,'eventless',None,None)
    ids=observation['ids'];scores=observation['scores']
    if label not in ids or scores.shape!=(len(ids),): return ArmOutcome(name,'candidate_miss',None,None)
    if not bool(torch.isfinite(scores).all()): return ArmOutcome(name,'nonfinite',None,None)
    col=ids.index(label)
    # Worst tied rank, so constant scores cannot count as correct top-1.
    rank=int((scores>=scores[col]).sum())
    return ArmOutcome(name,'scored',float(-scores.log_softmax(0)[col]),rank)


def run(seeds=(42,43,44,45,46),train_families=6,fit_families=4,heldout_families=4,*,selection_rule="nll_only"):
    if train_families<2 or fit_families<3 or heldout_families<2 or train_families+fit_families+heldout_families>40:
        raise ValueError('bounded disjoint fixture families required')
    results=[]
    for seed in seeds:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        core=tiny_core()
        core.ba44_syntax_enabled=False
        core._neuromod_reference=dict(core._raw_neuromod_gains())
        for token in VOCAB:core.dendritic_plateau_readout._ensure_token_col(token)
        loop=core.spiking_language_loop;loop.ensure_tokens(list(VOCAB))
        acc=LocalProjector(loop.d_features,list(VOCAB),ridge=.001)
        observed_train=[]
        for family in range(train_families):
            for variant in (0,1):
                q,label,_=_fixture_case(core,seed,family,variant,train_families)
                with core.evaluation_context():
                    # Capture genuine physical output first, then use training label only.
                    core._language_token_distribution(q,[],0)
                    if acc.observe(loop,label):observed_train.append(f'{family}:{variant}')
        acc.commit(loop)
        binding=_projector_digest(loop)
        cases={'calibration':[],'heldout':[]}; detail=[]
        policy=fit=None
        for split,start,stop in (('calibration',train_families,train_families+fit_families),
                ('heldout',train_families+fit_families,train_families+fit_families+heldout_families)):
          if split=='heldout':
            policy,fit=fit_policy(cases['calibration'],selection_rule=selection_rule)
            selected_control=policy.control_for(binding)
          else: selected_control=None
          for family in range(start,stop):
            for variant in (0,1):
                q,label,mem=_fixture_case(core,seed,family,variant,train_families)
                with core.evaluation_context():
                    snap=core.export_runtime_state(reuse_tensors=True)
                    state_sha=data_sha256({'snapshot':snap,'query':q,'prefix':[],'position':0})
                    observed=[]
                    for arm,control in CONTROLS:
                        core.load_runtime_state(snap,remove_missing_attributes=True)
                        if not torch.equal(torch.get_rng_state(),snap['rng']['torch']):
                            raise RuntimeError('pretarget RNG mismatch')
                        if _projector_digest(loop)!=binding:raise RuntimeError('projector changed')
                        if selected_control is not None and control==selected_control:
                            control=selected_control
                        observation=_observe_arm(core,q,control)
                        observed.append((arm,observation))
                    if data_sha256({'snapshot':snap,'query':q,'prefix':[],'position':0})!=state_sha:
                        raise RuntimeError('paired snapshot changed during arms')
                    masses=[r['mass'] for _,r in observed]
                    if any(m!=masses[0] for m in masses):raise RuntimeError('shared support changed before intervention')
                    lower=masses[0]['lower']
                    row=SharedCase(f'{seed}:{family}:{variant}',f'{seed}:family:{family}',split,
                                   state_sha,binding,lower,tuple(_outcome(arm,r,label) for arm,r in observed))
                    cases[split].append(row)
                    detail.append({'case':asdict(row),'memory_correct':mem==label,
                                   'observations':[{k:v for k,v in item.items() if k not in ('ids','scores')}|{'arm':arm}
                                                   for arm,item in observed]})
        evaluation=evaluate_policy(policy,cases['heldout'])
        results.append({'seed':seed,'training_event_cases':len(observed_train),'train_families':train_families,
                        'projector_sha256':binding,'policy':asdict(policy),'fit':fit,'evaluation':evaluation,'detail':detail})
    return {'schema':'ziwago.research.shared_cue_native_fixture.v1','seeds':list(seeds),'selection_rule':selection_rule,'query_geometry':'independent_random_latent_class_centroids','results':results,
            'release_permitted':False,'claim':'synthetic native event fixture, not G3 language or free generation'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,43,44,45,46])
    parser.add_argument('--selection-rule',choices=('nll_only','rank_guarded'),default='nll_only')
    args=parser.parse_args();torch.set_num_threads(1)
    result=run(tuple(args.seeds),selection_rule=args.selection_rule)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(f"seeds={len(result['results'])} release_permitted=false")
    return 0
if __name__=='__main__':raise SystemExit(main())
