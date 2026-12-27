"""Current readiness closure witness; pinned old versus candidate CPU owner.

The native readout fixture uses a real computed dendritic plateau with
controlled basal weights and explicit non-default DCC thresholds. Results
do not represent default production language performance or physical Cortex.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch
import random

import numpy as np
import torch

from test_nightlab_09_dcc_closure import (_readout_fixture, ready_obs, silent_obs, sha)
from ziwago.cortex.dcc import DevelopmentalReadinessController as DCC
from ziwago.organism.trainer_handoff import data_sha256


def old_method(path):
    spec=importlib.util.spec_from_file_location('ziwago.cortex.round09_pinned_dcc',path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m.DevelopmentalReadinessController.tick


def receipt(d):
    return dict(raw_sha=sha(d),age=d.age.tolist(),closure_age=d.closure_age.tolist(),
                count=d.consecutive_ready.tolist(),readiness=d.readiness.tolist(),
                closed=d.closed.tolist(),reasons=list(d.closure_reason),
                effective_plasticity=d.effective_plasticity().tolist())


def retention(method):
    with patch.object(DCC,'tick',method):
        d=DCC(4,window_w=3,min_plastic_fraction=.25)
        for _ in range(8):d.tick(ready_obs(),1.,retention_ok=False)
        before=receipt(d)
        d.tick(silent_obs(),1.,retention_ok=True)
        silent=receipt(d)
        d.tick(ready_obs(),1.,retention_ok=True)
        after=receipt(d)
    return dict(before=before,silent_release=silent,ready_resume=after)


def readout(method):
    with patch.object(DCC,'tick',method):
        ro,a,b,da,db=_readout_fixture()
        for _ in range(5):ro._learn_readout_token(da,a,1,1.)
        d=ro._dcc
        before=receipt(d)
        d.reopen([0])
        reopen=receipt(d)
        ro._learn_readout_token(db,b,1,1.)
        dormant=receipt(d)
        old_w=ro.w_dend_out.clone()
        ro._learn_readout_token(da,a,2,1.)
        delta=(ro.w_dend_out-old_w).view(4,16,-1).square().sum((1,2)).sqrt()
        resume=receipt(d)
    return dict(query_a_rows=torch.count_nonzero(da.view(4,16),dim=1).tolist(),
                query_b_rows=torch.count_nonzero(db.view(4,16),dim=1).tolist(),
                query_a_norm=float(da.norm()),query_b_norm=float(db.norm()),
                before=before,reopen=reopen,dormant=dormant,ready_resume=resume,
                real_readout_weight_delta_l2_by_tile=delta.tolist())


def ordinary_schedule(method,n,seed):
    """Valid ordinary schedules: no delayed closure on a failed observation."""
    with patch.object(DCC,'tick',method):
        d=DCC(n,tau_mature=[700.+i*100. for i in range(n)],window_w=3,
              min_plastic_fraction=.25)
        g=torch.Generator().manual_seed(seed)
        rows=[]
        for i in range(80):
            ready=(i%8)<6
            obs=ready_obs(n) if ready else silent_obs(n)
            if ready:
                obs['exc']+=torch.rand(n,generator=g)*.2
                obs['inh']+=torch.rand(n,generator=g)*.2
            # Retention is absent on failure intervals; reopens are deliberate
            # and subsequent admissions always see a ready observation.
            if i%16==8:d.reopen([i//16%n],'ordinary-control')
            d.tick(obs,(i%3+1)*17.,retention_ok=ready and i%8!=0)
            rows.append(receipt(d))
        return rows


def randomized_one_steps(old,patched):
    """Independent paired branches from exact state: localize all differences."""
    g=torch.Generator().manual_seed(920)
    d=DCC(8,window_w=2,min_plastic_fraction=.25)
    rows=[]
    for i in range(200):
        if i%7==0:d.reopen([int(torch.randint(8,(1,),generator=g))],'random-control')
        mask=torch.rand(8,generator=g)>.35
        obs={k:v*mask.to(v) for k,v in ready_obs(8).items()}
        retention=bool(torch.rand((),generator=g)>.25)
        anchor=d.export_state_dict()
        baseline=DCC(8);baseline.load_state_dict(anchor)
        old(baseline,obs,1.,retention)
        patched(d,obs,1.,retention)
        a,b=baseline.export_state_dict(),d.export_state_dict()
        stale=baseline.closed & ~anchor['closed'] & ~mask
        introduced=d.closed & ~anchor['closed']
        if bool((introduced&~mask).any()):raise RuntimeError('Patched unready closure')
        protected=(key for key in a if key not in ('closed','closure_age','closure_reason'))
        if any(data_sha256(a[key])!=data_sha256(b[key]) for key in protected):
            raise RuntimeError('Unexpected nonclosure state divergence')
        exact=sha(baseline)==sha(d)
        if exact==bool(stale.any()):
            raise RuntimeError('Divergence does not correspond to historical stale closure')
        rows.append(dict(step=i+1,matched=exact,baseline_sha=sha(baseline),candidate_sha=sha(d),
                         stale_baseline_new_closures=stale.nonzero().flatten().tolist(),
                         candidate_new_closures=introduced.nonzero().flatten().tolist()))
    return rows


def integrated_fixture():
    from test_v19_spiking_language import tiny_core
    random.seed(19);np.random.seed(19);torch.manual_seed(19)
    c=tiny_core()
    c._neuromod_reference=c._raw_neuromod_gains()
    c.enable_integrated_organism()
    c.life.training_active=True
    return c


def integrated_run(c,method):
    from train_ziwago_v14_pure_synaptic_dialogue import TokenizedDialogPair
    with patch.object(DCC,'tick',method):
        ro=c.dendritic_plateau_readout
        absent_before=ro._dcc is None
        c.life.tick(c,torch.ones(64),route_lock_ids=[0,1])
        frame1=c.chemistry.tick
        absent_after=ro._dcc is None
        stats=c.train_wave_with_neuromodulator_reward(
            [TokenizedDialogPair('dcc-fixture',[1,3],[1,2,3],2.5)],
            training_modules=['dendritic'])
        frame2=c.chemistry.tick
        after=receipt(ro._dcc)
        c.life.tick(c,torch.ones(64),route_lock_ids=[0,1])
        return dict(absent_before=absent_before,absent_after_physical_tick=absent_after,
                    physical_before_training=frame1,physical_after_training=frame2,
                    explicit_updates=stats['readout_token_updates'],dcc_dt=ro.acl_dt,
                    dcc_after=after,dcc_after_next_physical_tick=receipt(ro._dcc),
                    readout_state_sha=data_sha256(ro.export_state_dict()),
                    raw_tree=c.export_runtime_state())


def integrated_pair(old,patched):
    from test_scco_integration import differences
    c=integrated_fixture()
    anchor=c.export_runtime_state();anchor_sha=data_sha256(anchor)
    a=integrated_run(c,old)
    c.load_runtime_state(anchor,remove_missing_attributes=True)
    restored=data_sha256(c.export_runtime_state())
    if restored!=anchor_sha:raise RuntimeError('Same-owner anchor rollback failed')
    b=integrated_run(c,patched)
    raw_a,raw_b=a.pop('raw_tree'),b.pop('raw_tree')
    raw_sha=[data_sha256(s) for s in (raw_a,raw_b)]
    if a!=b:raise RuntimeError('Actual integrated/readout ownership parity mismatch')
    paths=differences(raw_a,raw_b,limit=20)
    # Native readout training reallocates apical-cache memory owners even on
    # the same restored organism. Compare the complete serialized state apart
    # from that EXACT field. This is diagnostic only, never a rollback guard.
    stamp_sha=[]
    for tree in (raw_a,raw_b):
        stamp_sha.append(data_sha256(tree['core']['_apical_episode_cache'].pop('memory_stamp')))
    without_stamp=[data_sha256(s) for s in (raw_a,raw_b)]
    if without_stamp[0]!=without_stamp[1]:
        raise RuntimeError('Integrated state differs beyond known apical-cache identity stamp')
    a.update(same_owner=True,anchor_sha=anchor_sha,restored_anchor_sha=restored,
             raw_state_sha=raw_sha,apical_cache_stamp_sha=stamp_sha,
             raw_state_exact=raw_sha[0]==raw_sha[1],human_diff_paths=paths,
             state_sha_excluding_apical_memory_stamp=without_stamp,
             state_exact_excluding_only_apical_memory_stamp=True)
    return a


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-source',required=True)
    opt=parser.parse_args();old=old_method(opt.baseline_source);patched=DCC.tick
    r0,r1=retention(old),retention(patched)
    n0,n1=readout(old),readout(patched)
    if not any(r0['silent_release']['closed']) or any(r1['silent_release']['closed']):
        raise RuntimeError('Silent retention witness mismatch')
    if not n0['dormant']['closed'][3] or n1['dormant']['closed'][3]:
        raise RuntimeError('Native dormant-tile witness mismatch')
    if n0['real_readout_weight_delta_l2_by_tile'][3]!=0 or n1['real_readout_weight_delta_l2_by_tile'][3]<=0:
        raise RuntimeError('Native readout consequence mismatch')
    ordinary=[]
    for n in (4,7,16):
        for seed in (19,83):
            a=ordinary_schedule(old,n,seed);b=ordinary_schedule(patched,n,seed)
            if a!=b:raise RuntimeError('Ordinary DCC owner parity mismatch')
            ordinary.append(dict(zones=n,seed=seed,exact=True,hashes=[x['raw_sha'] for x in b]))
    mixed=randomized_one_steps(old,patched)
    a=integrated_pair(old,patched)
    print(json.dumps(dict(baseline_source_sha=hashlib.sha256(Path(opt.baseline_source).read_bytes()).hexdigest(),
                    device='cpu',torch=torch.__version__,retention={'old':r0,'patched':r1},
                    readout={'old':n0,'patched':n1},ordinary=ordinary,mixed_one_steps=mixed,
                    integrated_owner_control=a,limits=['legacy readout tile supervision only',
                                                'no G3/GPU/language-quality claim']),indent=2,allow_nan=False))

if __name__=='__main__':main()
