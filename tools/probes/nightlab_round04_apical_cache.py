"""Actual language path controls; never project or weaken runtime SHA."""
import argparse
import ast
import json
import math
import random
import subprocess
import typing
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from test_nightlab_round04_apical_cache import fixture
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.state_diagnostics import compare_runtime_snapshots

BASELINE = "e4b13d360aeb69d0c83f054b182e822b115424d3"


def baseline_method():
    source = subprocess.check_output(
        ["git","-C", str(Path(__file__).resolve().parents[2]), "show",
         BASELINE+":ziwago/organism/flat.py"],text=True)
    cls = next(node for node in ast.parse(source).body
               if isinstance(node,ast.ClassDef)
               and node.name=="ZiwagoPureSynapticDialogueOrganismV14")
    method = next(node for node in cls.body if isinstance(node,ast.FunctionDef)
                  and node.name=="_language_apical_context")
    ns = dict(vars(typing), torch=torch,math=math)
    exec(compile(ast.Module(body=[method],type_ignores=[]),"exact-baseline-method","exec"),ns)
    return ns[method.name]


def configured(seed,mode):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    c,ro,raw,q=fixture()
    if mode=="reject":
        ro.apical_min_resonance=.995
    elif mode=="disabled":
        c.apical_feedback_enabled=False
    return c,raw,q


def arm(c,raw,q):
    # Repeated real cache read, physical token components and actual public
    # free-generation call. No cache changes between the paired arms.
    initial=data_sha256(c.export_runtime_state())
    a=c._language_apical_context(q)
    b=c._language_apical_context(q)
    assert a==b
    ro=c.dendritic_plateau_readout
    _,out,_,_=c._language_token_components(
        raw,[],0,syntax_context=torch.zeros_like(raw),syntax_state={},
        cortical_learning=False,hippocampal_learning=False,
        ablation={"hippo_pool":True,"ba44":True},tdr_context_scores={},
        use_tdr_context=False,include_auxiliary_heads=False,
        output_token_ids=ro.col_to_tok)
    physical_cue=data_sha256(c._last_mesh_context)
    presented=data_sha256(out.presented_input)
    mid=data_sha256(c.export_runtime_state())
    response=c.pure_neural_generate_response("neurons integrate sensory signals",max_tokens=4)
    response={k:v for k,v in response.items() if k!="latency_ms"}
    state=c.export_runtime_state()
    return dict(initial=initial,context=data_sha256(a),cue=physical_cue,
                presented=presented,mid=mid,tick=c.chemistry.tick,
                response=data_sha256(response),final=data_sha256(state)),state


def same_owner():
    old_method=baseline_method()
    rows=[]
    for seed in (73,941):
        for mode in ("admit","reject","disabled"):
            c,raw,q=configured(seed,mode)
            anchor=c.export_runtime_state()
            anchor_sha=data_sha256(anchor)
            with patch.object(type(c),"_language_apical_context",old_method):
                old,old_state=arm(c,raw,q)
            c.load_runtime_state(anchor,remove_missing_attributes=True)
            restored=data_sha256(c.export_runtime_state())
            new,new_state=arm(c,raw,q)
            comparison=compare_runtime_snapshots(old_state,new_state)
            row=dict(seed=seed,mode=mode,anchor=anchor_sha,restored=restored,
                     old=old,new=new,equal=comparison["equal_under_handoff_digest"],
                     differences=comparison["differences"])
            assert anchor_sha==restored,row
            assert old==new and row["equal"],row
            rows.append(row)
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save",type=Path,help="save one disposable local fixture for cross-process audit")
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.save:
        c,raw,q=configured(73,"admit")
        row,state=arm(c,raw,q)
        torch.save(state,args.save)
        print(json.dumps(row,sort_keys=True))
    else:
        print(json.dumps(same_owner(),sort_keys=True))
