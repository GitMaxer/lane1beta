"""Bounded real tiny Flat Phase II integration probe (synthetic fixture only).

A small disposable CPU model is initialized from the existing test fixture,
trained on three synthetic pairs through its native learning path, then exact
anchored. Capture real target-paired evidence, train/heldout calibration and
independent four-arm free-rollouts. No production checkpoint or G3 claim.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import sys
import tempfile
import numpy as np
import torch

from ziwago.research.cam_calibration import fit_source_reliability
from ziwago.research.cam_factorial import factorial_policies,summarize_factorial
from ziwago.research.cam_native import run_native_cam_comparison
from ziwago.research.cam_policy import CAMPolicy
from ziwago.research.cam_stepwise import capture_cam_source_pairs
from ziwago.organism.native_replay_capture import NativeReplayCase
from ziwago.evaluation.native_generation_probe import GenerationCase
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.trainer_handoff import data_sha256


def _build(seed):
    root=Path(__file__).resolve().parents[2]; tests=str(root/'tests')
    if tests not in sys.path:sys.path.insert(0,tests)
    from test_v19_spiking_language import tiny_core
    from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
    from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(1)
    core=tiny_core();core.moe_cortex=SparselyGatedCorticalMoE(2,128,64,seed=seed)
    core.spiking_language_loop=CoincidenceLanguageLoop(core.moe_cortex,seed=seed+1)
    core.spiking_language_loop.ensure_tokens(sorted(core._id_to_token_raw))
    def sdr(token):
        x=torch.zeros(8,256)
        for k in range(8):x[k,[(int(token)*13+k*11+j*37)%256 for j in range(5)]]=1
        return x.reshape(2048)
    core.vsa_encoder.encode_token_id=sdr
    cfg=copy.deepcopy(core.life.cfg);cfg.language_full_window=True;cfg.ticks_per_token=2
    core.enable_integrated_organism(cfg)
    core._neuromod_reference=core._raw_neuromod_gains()
    return core


def run_phase2_fixture(seed=17):
    if type(seed) is not int or not 0<=seed<=2**32-1:raise ValueError('Bounded fixture seed required')
    from ziwago.app.data import TokenizedDialogPair
    c=_build(seed)
    initial=data_sha256(c.export_runtime_state())
    # Synthetic vocabulary and data, no copyrighted corpus, no real checkpoint.
    raw=[('What neurons','integrate sensory signals'),('What basal','dendrites'),('What apical','predictions')]
    pairs=[TokenizedDialogPair('cam_phase2_synthetic_fixture',c.encode_text(q),c.encode_text(a),2.5,split='train') for q,a in raw]
    trained=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=['spiking','dendritic','hippocampus'])
    if int(c.chemistry.tick)<=0:raise ValueError('Native microtrain did not advance physical state')
    # Calibration fit families and dev families are complete declarations;
    # separate untouched native teacher/free families below never enter fit.
    observations=[('train-a','neurons sensory','integrate'),('train-b','basal signals','dendrites'),
                  ('train-c','apical top-down','predictions'),('train-d','sensory signals','neurons'),
                  ('dev-a','dendrites basal','signals'),('dev-b','top-down predictions','apical'),
                  ('dev-c','bottom-up sensory','integrate')]
    cases=[NativeReplayCase(f,f,q,a,(a,)) for f,q,a in observations]
    teacher=[NativeReplayCase('teach-reserve','reserve-teacher','neurons bottom-up','sensory',('sensory',))]
    free=[GenerationCase('free-reserve1','reserve-free1','basal integrate',('dendrites',)),
          GenerationCase('free-reserve2','reserve-free2','apical inhibit',('predictions',))]
    with tempfile.TemporaryDirectory(prefix='cam_phase2_fixture_') as d:
        anchor_path=Path(d)/'fixture.pt';anchor=save_trace_anchor(c,anchor_path)
        captured=capture_cam_source_pairs(c,cases,anchor_path=anchor_path,anchor_receipt=anchor,disposable=True,
                                         max_positions=32,max_physical_ticks=1024,max_seconds=180.)
        model=fit_source_reliability(captured['source_reliability_pairs'],source_anchor_sha256=captured['source_anchor_sha256'],
              train_families=[x[0] for x in observations[:4]],dev_families=[x[0] for x in observations[4:]],
              reserve_families=[x.family_id for x in teacher+free])
        factorial=run_native_cam_comparison(c,teacher,free,anchor_path=anchor_path,anchor_receipt=anchor,
              policies=factorial_policies(2,CAMPolicy(group_by_observed_overlap=True)),disposable=True,
              max_positions=4,max_tokens=2,max_physical_ticks=1024,max_seconds=180.)
        summary=summarize_factorial(factorial)
        learned=run_native_cam_comparison(c,teacher,free,anchor_path=anchor_path,anchor_receipt=anchor,
              policies={},learned_calibration=model,disposable=True,max_positions=4,max_tokens=2,
              max_physical_ticks=512,max_seconds=180.)
        if data_sha256(c.export_runtime_state())!=anchor['anchor']['runtime_sha256']:raise RuntimeError('Fixture owner not restored')
    # The receipt retains actual native response and event counts. Never treat
    # the fixture vocabulary as a production language benchmark.
    return {'status':'TINY_SYNTHETIC_NATIVE_DIAGNOSTIC_NOT_ACCEPTED','seed':seed,'starting_state':initial,
            'anchor_sha256':anchor['anchor']['runtime_sha256'],'source_sha256':anchor['anchor']['runtime_source_sha256'],
            'microtrain_pairs':3,'microtrain_source':'synthetic fixture only',
            'capture':captured,'calibration':json.loads(model.to_json()),'factorial':summary,
            'factorial_raw':factorial,'calibrated_raw':learned,'release_permitted':False,'G3_tested':False}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,default=17);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(argv)
    if a.out.exists() or a.out.is_symlink():p.error('No existing report overwrite')
    result=run_phase2_fixture(a.seed)
    with a.out.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,allow_nan=False,indent=2)
    print(result['status'])


if __name__=='__main__':main()
