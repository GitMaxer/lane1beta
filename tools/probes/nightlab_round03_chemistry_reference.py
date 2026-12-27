"""Paired actual Flat language/TDR controls for neutral-reference admission.

Run against each checkout separately with its repository and tests on
PYTHONPATH. No checkpoint, generation override or model-quality assertion.
"""
import argparse
import ast
import json
import math
import random
import subprocess
import typing
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from test_v19_spiking_language import tiny_core
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.state_diagnostics import compare_runtime_snapshots

BASELINE = "82f315322ad0b1037086d3242b4d710b5edf67c9"
MODES = (("nominal", (.5,.3,.5,.3)), ("deviant", (.42,.61,.7,.22)),
         ("zero", (0.,0.,0.,0.)), ("upper", (2.,2.,2.,2.)),
         ("calibrated", (.8,.4,.7,.6)), ("ablation", (.42,.61,.7,.22)))


def _initialized_core(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    c = tiny_core()
    c._neuromod_reference = dict(c._raw_neuromod_gains())
    c.tdr_candidate_budget = 8
    c.tdr_pool_a = c.tdr_pool_b = 4
    for token_id in range(1,17):
        c.dendritic_plateau_readout._ensure_token_col(token_id)
    c.spiking_language_loop.ensure_tokens(c.dendritic_plateau_readout.col_to_tok)
    return c


def _configured_core(seed, mode, axes):
    c = _initialized_core(seed)
    c.chemistry.s.ach, c.chemistry.s.ne, c.chemistry.s.da, c.chemistry.s.ht = axes
    if mode == "calibrated":
        c._neuromod_reference = dict(c._raw_neuromod_gains())
    if mode == "ablation":
        c.chemistry_actuation_enabled = False
    return c


def _arm(c):
    initial = data_sha256(c.export_runtime_state())
    gains = c.neuromodulatory_gains()
    q = torch.nn.functional.normalize(torch.arange(64,dtype=torch.float32),dim=0)
    proposals = c._language_tdr_context_scores(q, [], {})
    tdr_report = data_sha256(c._last_tdr_report)
    tdr_state = data_sha256(c.export_runtime_state())
    response = c.pure_neural_generate_response("neurons integrate sensory signals",max_tokens=4)
    # Latency is an external wall-clock measurement, not an organism
    # state; compare every other returned field without rounding.
    response = {k:v for k,v in response.items() if k != "latency_ms"}
    final = c.export_runtime_state()
    return dict(initial=initial,gains=gains,proposals=proposals,
                tdr_report=tdr_report,tdr_state=tdr_state,response=data_sha256(response),
                tick=c.chemistry.tick,final=data_sha256(final)), final


def run():
    # Cross-process comparison is useful for all pre-generation receipts but
    # the existing apical cache includes process-local identity stamps in
    # the full final snapshot. Do not equate differing final SHA with physics.
    rows = []
    for seed in (73,941):
        for mode, axes in MODES:
            c = _configured_core(seed,mode,axes)
            row,_ = _arm(c)
            rows.append(dict(seed=seed,mode=mode,**row))
    return rows


def _baseline_methods():
    # Load exactly the three changed live admission/consumer methods from
    # the pinned prior source. They use math/torch, annotations and self;
    # every other method, owner and data remains the same. This avoids a
    # process-local object-id stamp being mistaken for a physical difference.
    root = Path(__file__).resolve().parents[2]
    source = subprocess.check_output(
        ["git", "-C", str(root), "show", BASELINE + ":ziwago/organism/flat.py"], text=True)
    cls = next(node for node in ast.parse(source).body
               if isinstance(node,ast.ClassDef) and node.name=="ZiwagoPureSynapticDialogueOrganismV14")
    names = ("_raw_neuromod_gains", "neuromodulatory_gains", "_language_tdr_context_scores")
    ns = dict(vars(typing))
    ns.update(torch=torch,math=math)
    for node in cls.body:
        if isinstance(node,ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module(body=[node],type_ignores=[]),"exact-baseline-methods","exec"),ns)
    return {name:ns[name] for name in names}


def run_same_owner():
    methods = _baseline_methods()
    rows = []
    for seed in (73,941):
        for mode,axes in MODES:
            c = _configured_core(seed,mode,axes)
            anchor = c.export_runtime_state()
            anchor_sha = data_sha256(anchor)
            with ExitStack() as stack:
                for name,method in methods.items():
                    stack.enter_context(patch.object(type(c),name,method))
                old,old_state = _arm(c)
            c.load_runtime_state(anchor,remove_missing_attributes=True)
            restored_sha = data_sha256(c.export_runtime_state())
            new,new_state = _arm(c)
            comparison = compare_runtime_snapshots(old_state,new_state)
            result = dict(seed=seed,mode=mode,anchor=anchor_sha,restored=restored_sha,
                          old=old,new=new,full_final_equal=comparison["equal_under_handoff_digest"],
                          mismatches=comparison["differences"])
            assert anchor_sha == restored_sha, result
            assert old == new and comparison["equal_under_handoff_digest"], result
            rows.append(result)
    return rows


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--same-owner",action="store_true",help="same-owner exact rollback A/B against pinned baseline methods")
    args=parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(run_same_owner() if args.same_owner else run(),sort_keys=True,separators=(",",":")))
