"""Reproduce the tiny native diagnostic comparison against a pinned old module.

Pass the original native_generation_probe.py obtained via git show. Uses the
same real CPU test organism per paired run, strict byte-level anchor checks,
and no external checkpoint or corpus.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import random
import sys

import numpy as np
import torch

from _pytest.monkeypatch import MonkeyPatch
from test_trace_first_trainer import tiny
from ziwago.evaluation import native_generation_probe as candidate
from ziwago.organism.trainer_handoff import data_sha256


def module(path):
    spec=importlib.util.spec_from_file_location('round07_pinned_legacy_probe',path)
    old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old
    spec.loader.exec_module(old)
    return old


def _old_projection(new,old):
    if isinstance(old,dict):
        return {key:_old_projection(new[key],v) for key,v in old.items() if key!='seconds'}
    if isinstance(old,list):
        if len(new)!=len(old):raise RuntimeError('Report row count differs')
        return [_old_projection(a,b) for a,b in zip(new,old)]
    return new


def _fixture(mp,mode,seed):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    c=tiny.__wrapped__(mp)
    cfg=copy.deepcopy(c.life.cfg);cfg.language_full_window=True;cfg.ticks_per_token=2 if mode=='silence' else 3
    c.enable_integrated_organism(cfg)
    for col in c.moe_cortex.columns:
        col.pyr.cfg.stochastic=False
        value=250. if mode=='silence' else -80.
        col.pyr.theta.fill_(value);col.pyr.theta_base.fill_(value)
    if mode=='position_limit':c.dendritic_plateau_readout.max_pos=1
    if mode=='eos':
        with c.evaluation_context():
            raw=c.pure_neural_generate_response('What neurons',max_tokens=1,use_ngrams=False,
                    beam_width=1,branch_factor=1,mesh_recovery_extra_windows=0,release_adaptation=False)
            if not raw['selected_decoder_decision_token_ids']:raise RuntimeError('No real eventful control')
            v=c.spiking_language_loop.decoder_input(c.spiking_language_loop.last_features).clone()
        with torch.no_grad():
            v=v/v.norm();w=c.spiking_language_loop.w_projector
            w.copy_(-v[:,None].expand_as(w))
            w[:,c.spiking_language_loop.token_to_col[c.eos_token_id]].copy_(v)
    return c


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-source',required=True)
    args=parser.parse_args();old=module(args.baseline_source)
    cases=[]
    for mode in ('silence','eventful','position_limit','eos'):
        for seed in (19,83):
            mp=MonkeyPatch()
            try:
                c=_fixture(mp,mode,seed)
                before=data_sha256(c.export_runtime_state())
                a=old.run_native_generation_probe(c,[old.GenerationCase('c','f','What neurons',('Answer',))],max_tokens=3)
                after_old=data_sha256(c.export_runtime_state())
                b=candidate.run_native_generation_probe(c,[candidate.GenerationCase('c','f','What neurons',('Answer',))],max_tokens=3)
                after_new=data_sha256(c.export_runtime_state())
                original=dict(a);original.pop('seconds')
                matches=original==_old_projection(b,a)
                if not matches or before!=after_old or before!=after_new:
                    raise RuntimeError('Pinned ordinary report/state parity failed')
                cases.append(dict(mode=mode,seed=seed,anchor_sha=before,legacy_after_sha=after_old,
                                  candidate_after_sha=after_new,legacy_report_fields_equal=matches,
                                  row=b['rows'][0]))
            finally:mp.undo()
    print(json.dumps(dict(baseline_source_sha256=__import__('hashlib').sha256(open(args.baseline_source,'rb').read()).hexdigest(),
                          device='cpu',torch=torch.__version__,matched_native_runs=cases,
                          limitations=['tiny controlled readout and thresholds','no actual G3 or language quality claim']),
                      indent=2,allow_nan=False))

if __name__=='__main__':main()
